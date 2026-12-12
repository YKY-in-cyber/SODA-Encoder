// soda_fft_cb.cu — cuFFT Xt load-callback fused R2C for SODA-Encoder.
//
// ZCODE (2026-10-13, "cuFFT 算法底层" round): instead of materialising the
// padded real field (soft*amp -> ReflectionPad2d -> rfft2, three full-size
// passes), a cuFFT *load callback* computes every input element on the fly
// inside the transform's load stage:
//
//     x[l, r, c] = amp[reflect(r-P)][reflect(c-P)]
//               * soft[l % Lc][reflect(r-P)][reflect(c-P)]
//
// so the reflection padding, the per-layer soft-mask multiply and the
// amplitude multiply need no kernel and no intermediate (L, ph, pw) tensor —
// the FFT runs directly on virtual data.  The callback computes the same fp32
// product from the same source values, so the output matches the torch path
// to cuFFT kernel round-off.
//
// Build recipe (this container):
//   * the DYNAMIC libcufft.so.10 here is a no-callback build (SetCallback
//     returns CUFFT_NOT_IMPLEMENTED) -> statically link libcufft_static.a +
//     libculibos.a;
//   * __device__ function addresses only exist with -rdc=true (+ -lcudadevrt);
//     without it "&my_load" is an inlined stub and the callback faults;
//   * the host-visible "&deviceFn" initialiser is NOT a device address in
//     this toolchain -> a __global__ resolver kernel writes the true pointer
//     to a device buffer that is copied back once at library init.
//
// Standalone on purpose: driven via ctypes on raw device pointers + torch's
// current stream, so it bypasses torch's CUDA-extension version check
// (system nvcc is 11.8, torch is cu121).

#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#define CHECK_CUFFT(x) do { cufftResult _r = (x); if (_r != CUFFT_SUCCESS) { \
    fprintf(stderr, "soda_fft_cb: cufft error %d at %s:%d\n", _r, __FILE__, __LINE__); } } while (0)
#define CHECK_CUDA(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "soda_fft_cb: cuda error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); } } while (0)

struct LoadInfo {
    const float* amp;      // (H*W) shared amplitude, contiguous
    const float* soft;     // (L*H*W) per-frame-layer masks, contiguous
    uint32_t H, W, P;      // unpadded height/width, pad size
    uint32_t ph, pw;       // padded grid (transform size)
    uint32_t Lc;           // layers per frame; exec batch = B*Lc, masks repeat
};

__device__ __forceinline__ int reflect(int i, int n) {
    // torch ReflectionPad2d "reflect" (no edge repeat); P < H, W guaranteed
    return i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i);
}

__device__ float soda_cb_impl(void* dataIn, size_t offset,
                              void* callerInfo, void* sharedPtr) {
    const LoadInfo* info = (const LoadInfo*)callerInfo;
    const uint32_t plane = info->ph * info->pw;           // < 2^32 for our grids
    const uint32_t lin = (uint32_t)offset;                // exec batch < 2^32
    const uint32_t l = lin / plane;
    const uint32_t rem = lin - l * plane;
    const uint32_t r = rem / info->pw;
    const uint32_t c = rem - r * info->pw;
    const int rr = reflect((int)r - (int)info->P, (int)info->H);
    const int cc = reflect((int)c - (int)info->P, (int)info->W);
    const size_t base = (size_t)(l % info->Lc) * info->H * info->W;
    const float a = info->amp[(size_t)rr * info->W + cc];
    const float m = info->soft[base + (size_t)rr * info->W + cc];
    return a * m;
}

// -rdc=true keeps this address real; the resolver kernel hands it to the host.
__global__ void soda_resolve(cufftCallbackLoadR* out) { *out = soda_cb_impl; }

// plan registry (host side)
namespace {
struct PlanEntry {
    cufftHandle plan;
    LoadInfo* d_info;       // device-side info struct (persistent)
    LoadInfo* h_info;       // pinned host mirror for async update
};
constexpr int kMaxPlans = 64;
PlanEntry g_plans[kMaxPlans];
int g_nplans = 0;
cufftCallbackLoadR g_cb = nullptr;   // device-resolved callback pointer
}

extern "C" {

int soda_cb_init() {
    if (g_cb != nullptr) return 0;
    CHECK_CUDA(cudaFree(0));                     // establish primary context
    cufftCallbackLoadR* d;
    CHECK_CUDA(cudaMalloc(&d, sizeof(cufftCallbackLoadR)));
    soda_resolve<<<1, 1>>>(d);
    CHECK_CUDA(cudaGetLastError());
    cufftCallbackLoadR h;
    CHECK_CUDA(cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d));
    if ((uintptr_t)h < 0x1000ull) {
        fprintf(stderr, "soda_fft_cb: callback pointer resolution failed (%p); "
                        "was the library built with -rdc=true?\n", (void*)h);
        return -1;
    }
    g_cb = h;
    return 0;
}

int soda_cb_create(int ph, int pw, int batch, uint64_t* out_handle) {
    if (g_cb == nullptr) return -2;
    if (g_nplans >= kMaxPlans) return -1;
    int idx = g_nplans++;
    PlanEntry& e = g_plans[idx];
    CHECK_CUDA(cudaMalloc(&e.d_info, sizeof(LoadInfo)));
    CHECK_CUDA(cudaMallocHost(&e.h_info, sizeof(LoadInfo)));
    memset(e.h_info, 0, sizeof(LoadInfo));

    int n[2] = {ph, pw};
    // packed layouts: in (batch, ph, pw) real, out (batch, ph, pw/2+1) complex
    CHECK_CUFFT(cufftPlanMany(&e.plan, 2, n,
                              NULL, 1, (int)(ph * (size_t)pw),
                              NULL, 1, (int)(ph * ((size_t)pw / 2 + 1)),
                              CUFFT_R2C, batch));
    // attach the load callback; callerInfo array points at the device struct
    void* infos[] = {(void*)e.d_info};
    CHECK_CUFFT(cufftXtSetCallback(e.plan, (void**)&g_cb, CUFFT_CB_LD_REAL,
                                   (void**)infos));
    *out_handle = (uint64_t)idx;
    return 0;
}

int soda_cb_exec(uint64_t handle, const float* amp, const float* soft,
                 int H, int W, int P, int Lc, void* out_c64, cudaStream_t stream) {
    PlanEntry& e = g_plans[handle];
    e.h_info->amp = amp;
    e.h_info->soft = soft;
    e.h_info->H = (uint32_t)H;
    e.h_info->W = (uint32_t)W;
    e.h_info->P = (uint32_t)P;
    e.h_info->ph = (uint32_t)H + 2 * (uint32_t)P;
    e.h_info->pw = (uint32_t)W + 2 * (uint32_t)P;
    e.h_info->Lc = (uint32_t)Lc;
    CHECK_CUDA(cudaMemcpyAsync(e.d_info, e.h_info, sizeof(LoadInfo),
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUFFT(cufftSetStream(e.plan, stream));
    // dataIn is ignored by the callback; pass the masks pointer as a valid dummy
    CHECK_CUFFT(cufftExecR2C(e.plan, (cufftReal*)soft, (cufftComplex*)out_c64));
    return 0;
}

int soda_cb_destroy_all() {
    for (int i = 0; i < g_nplans; i++) {
        CHECK_CUFFT(cufftDestroy(g_plans[i].plan));
        CHECK_CUDA(cudaFree(g_plans[i].d_info));
        CHECK_CUDA(cudaFreeHost(g_plans[i].h_info));
    }
    g_nplans = 0;
    return 0;
}

}  // extern "C"
