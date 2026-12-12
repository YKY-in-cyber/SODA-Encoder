#!/usr/bin/env python3
"""Micro-benchmark of the fused backward FFT workload at 4K (2x padded grid).

Times each stage of channel_S's inner loop on realistic shapes so we know
where the cuFFT time actually goes:
  - build field_all (soft*u, complex, unpadded)
  - ReflectionPad2d to the 2x grid
  - fftn (ortho) vs fftn (backward) vs rfft2 on real input
  - U*H_all elementwise + sum over layer dim
  - final per-channel ifftn (ortho), single vs batched
"""
import torch
import torch.nn as nn
import time

dev = "cuda"
H, W = 2160, 3840
ph, pw = 2 * H, 2 * W
CHUNK = 35
R = 1

def bench(fn, n=3, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return min(ts)

soft = torch.rand(CHUNK, 1, H, W, device=dev)
u = torch.rand(R, 1, H, W, device=dev)  # stands in for the real amplitude field
H_all = torch.randn(CHUNK, 1, ph, pw, dtype=torch.complex64, device=dev)
pad = nn.ReflectionPad2d((W // 2, W // 2, H // 2, H // 2))

# ---- current pipeline (complex all the way, norm=ortho) ----
def stage_build():
    return soft.unsqueeze(0).to(torch.complex64) * u.to(torch.complex64).unsqueeze(2)

def stage_pad(x):
    R_, Lc = x.shape[0], x.shape[1]
    y = x.reshape(R_ * Lc, 1, *x.shape[-2:])
    y = pad(y)
    return y.reshape(R_, Lc, 1, *y.shape[-2:])

t_build = bench(stage_build)
x = stage_build()
t_pad = bench(lambda: stage_pad(x))
xp = stage_pad(x)
del x
t_fft_ortho = bench(lambda: torch.fft.fftn(xp, dim=(-2, -1), norm="ortho"))
t_fft_back = bench(lambda: torch.fft.fftn(xp, dim=(-2, -1)))
U = torch.fft.fftn(xp, dim=(-2, -1))
del xp
t_mulsum = bench(lambda: (U * H_all.unsqueeze(0)).sum(dim=1))
del U

# ---- real-input pipeline (rfft2), same shapes ----
def stage_build_real():
    return soft.unsqueeze(0) * u.unsqueeze(2)   # (R,Lc,1,H,W) float32

def stage_pad_real(x):
    R_, Lc = x.shape[0], x.shape[1]
    y = x.reshape(R_ * Lc, 1, *x.shape[-2:])
    y = pad(y)
    return y.reshape(R_, Lc, 1, *y.shape[-2:])

t_build_r = bench(stage_build_real)
xr = stage_build_real()
t_pad_r = bench(lambda: stage_pad_real(xr))
xpr = stage_pad_real(xr)
del xr
t_rfft = bench(lambda: torch.fft.rfft2(xpr.reshape(R * CHUNK, 1, ph, pw)[:, 0], dim=(-2, -1)))
F = torch.fft.rfft2(xpr.reshape(R * CHUNK, 1, ph, pw)[:, 0], dim=(-2, -1))
del xpr

# mirror-expand half spectrum -> full spectrum (keeps downstream identical)
def expand_full(F):
    # F: (B, ph, pw//2+1); full fft-ordered spectrum (B, ph, pw)
    neg = torch.conj(F.flip(-1)[..., 1:-1])   # bins pw-1 .. pw//2+1, conj
    return torch.cat([F, neg], dim=-1)

t_expand = bench(lambda: expand_full(F))
Uf = expand_full(F).reshape(1, CHUNK, 1, ph, pw)   # (1,B,1,ph,pw) complex
del F
Hb = H_all.unsqueeze(0)                        # (1,Lc,1,ph,pw)
t_mulsum2 = bench(lambda: (Uf * Hb).sum(dim=1))
del Uf

# ---- final IFFTs ----
S = torch.randn(1, 1, ph, pw, dtype=torch.complex64, device=dev)
t_ifft1 = bench(lambda: torch.fft.ifftn(S, dim=(-2, -1), norm="ortho"))
t_ifft1n = bench(lambda: torch.fft.ifftn(S, dim=(-2, -1)))
S3 = torch.randn(3, 1, ph, pw, dtype=torch.complex64, device=dev)
t_ifft3 = bench(lambda: torch.fft.ifftn(S3, dim=(-2, -1), norm="ortho"))

n_chunk = 2   # 70 layers / 35
print(f"grid={ph}x{pw} chunk={CHUNK} R={R}")
print("[complex pipeline, per chunk]")
print(f"  build(soft*u, complex HxW)   : {t_build*1e3:8.1f} ms")
print(f"  reflection pad -> 2x complex : {t_pad*1e3:8.1f} ms")
print(f"  fftn ortho                   : {t_fft_ortho*1e3:8.1f} ms")
print(f"  fftn backward (no norm pass) : {t_fft_back*1e3:8.1f} ms")
print(f"  U*H + sum(dim=1)             : {t_mulsum*1e3:8.1f} ms")
print("[real pipeline, per chunk]")
print(f"  build(soft*amp, real)        : {t_build_r*1e3:8.1f} ms")
print(f"  reflection pad -> 2x real    : {t_pad_r*1e3:8.1f} ms")
print(f"  rfft2 (half spectrum)        : {t_rfft*1e3:8.1f} ms")
print(f"  mirror-expand half->full     : {t_expand*1e3:8.1f} ms")
print(f"  Uf*H + sum                   : {t_mulsum2*1e3:8.1f} ms")
print("[per-channel tail]")
print(f"  ifftn ortho x1               : {t_ifft1*1e3:8.1f} ms")
print(f"  ifftn backward x1            : {t_ifft1n*1e3:8.1f} ms")
print(f"  ifftn ortho batch3 in 1 call : {t_ifft3*1e3:8.1f} ms")

per_chunk_now = t_build + t_pad + t_fft_ortho + t_mulsum
per_chunk_r = t_build_r + t_pad_r + t_rfft + t_expand + t_mulsum2
print(f"\nper-chunk total: complex={per_chunk_now*1e3:.1f} ms  real+rfft={per_chunk_r*1e3:.1f} ms")
print(f"per-frame backward (3ch x {n_chunk} chunks + tail): "
      f"complex={3*n_chunk*per_chunk_now*1e3+3*t_ifft1*1e3:.1f} ms  "
      f"real={3*n_chunk*per_chunk_r*1e3+t_ifft3*1e3:.1f} ms")
