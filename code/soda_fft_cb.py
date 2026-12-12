"""ctypes wrapper for libsoda_fft_cb.so — cuFFT load-callback fused R2C.

Drives the standalone .so (compiled with the system nvcc, no torch extension
machinery) on torch-owned device pointers and torch's current stream, so the
result tensor participates normally in torch's allocator/stream semantics.

STATUS (2026-10-13): bit-exact verified vs the torch path, but 0.80x SLOWER at
the 4k production shape — cuFFT 10.9's callback path stages loads through a
separate loader kernel (3.2 ms/chunk overhead measured with a trivial
callback), so the fusion loses to torch's optimised elementwise kernels.  The
binary was removed from the package; rebuild with:

  /usr/local/cuda/bin/nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_80 -rdc=true \
      -o libsoda_fft_cb.so soda_fft_cb.cu \
      /usr/local/cuda/lib64/libcufft_static.a /usr/local/cuda/lib64/libculibos.a \
      -lcudart -lcudadevrt -ldl -lpthread

(The container's DYNAMIC libcufft.so.10 is a no-callback build — SetCallback
returns CUFFT_NOT_IMPLEMENTED; and -rdc=true is mandatory or the __device__
callback address is an inlined stub.  Worth RETRYING on a cuFFT that fuses
callbacks into the FFT kernels.)
"""
import ctypes
import os
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = None
_LOCK = threading.Lock()
_PLANS = {}


def _lib():
    global _LIB
    with _LOCK:
        if _LIB is None:
            _LIB = ctypes.CDLL(os.path.join(_HERE, "libsoda_fft_cb.so"))
            _LIB.soda_cb_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                            ctypes.POINTER(ctypes.c_uint64)]
            _LIB.soda_cb_exec.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            _LIB.soda_cb_exec.restype = ctypes.c_int
            _LIB.soda_cb_destroy_all.restype = ctypes.c_int
            _LIB.soda_cb_init.restype = ctypes.c_int
            rc = _LIB.soda_cb_init()
            if rc != 0:
                raise RuntimeError(f"soda_cb_init failed rc={rc}")
        return _LIB


def rfft2_fused(amp, soft, H, W, P, Lc, batch, ph, pw, out=None):
    """Fused equivalent of  torch.fft.rfft2(pad(soft*amp))  with shape
    (batch, ph, pw//2+1) complex64.

    amp:  (H,W) or (1,H,W) float32 contiguous, shared across layers/frames.
    soft: (Lc*H*W) or (B*Lc*H*W) float32 contiguous, layer-major per frame.
    batch: total exec batch (B*Lc for per-frame masks, or Lc when shared).
    """
    lib = _lib()
    key = (ph, pw, batch)
    if key not in _PLANS:
        h = ctypes.c_uint64()
        rc = lib.soda_cb_create(ph, pw, batch, ctypes.byref(h))
        if rc != 0:
            raise RuntimeError(f"soda_cb_create failed rc={rc}")
        _PLANS[key] = h.value
    if out is None:
        out = torch_empty_c64((batch, ph, pw // 2 + 1), amp.device)
    amp_c = amp.contiguous()
    soft_c = soft.contiguous()
    stream = torch_current_stream(amp.device)
    rc = lib.soda_cb_exec(_PLANS[key], amp_c.data_ptr(), soft_c.data_ptr(),
                          H, W, P, Lc, out.data_ptr(), stream)
    if rc != 0:
        raise RuntimeError(f"soda_cb_exec failed rc={rc}")
    return out


def torch_empty_c64(shape, device):
    import torch
    return torch.empty(shape, dtype=torch.complex64, device=device)


def torch_current_stream(device):
    import torch
    return torch.cuda.current_stream(device).cuda_stream


def shutdown():
    if _LIB is not None:
        _LIB.soda_cb_destroy_all()
    _PLANS.clear()
