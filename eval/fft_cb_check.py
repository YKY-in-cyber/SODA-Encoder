#!/usr/bin/env python3
"""Correctness + perf test of the cuFFT load-callback fused R2C vs the torch
path (build -> ReflectionPad2d -> rfft2), at small and production shapes."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import torch
import torch.nn as nn
import soda_fft_cb as cb

torch.manual_seed(0)
dev = "cuda"

def bench(fn, n=5, warm=2):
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

for (H, W, P, L) in [(216, 304, 60, 5), (1080, 1920, 120, 6), (2160, 3840, 240, 30)]:
    ph, pw = H + 2 * P, W + 2 * P
    half = pw // 2 + 1
    amp = torch.rand(1, H, W, device=dev).contiguous()
    soft = torch.rand(L, H, W, device=dev).contiguous()
    pad = nn.ReflectionPad2d((P, P, P, P))

    # torch reference
    F_ref = torch.fft.rfft2(pad(soft * amp), dim=(-2, -1))
    # callback path
    F_cb = cb.rfft2_fused(amp, soft, H, W, P, L, L, ph, pw)
    rel = float((F_cb - F_ref).abs().mean() / F_ref.abs().mean())
    print(f"[{ph}x{pw} L={L}] rel(cb vs torch) = {rel:.3e}")
    assert rel < 1e-5

    t_torch = bench(lambda: torch.fft.rfft2(pad(soft * amp), dim=(-2, -1)))
    t_cb = bench(lambda: cb.rfft2_fused(amp, soft, H, W, P, L, L, ph, pw))
    print(f"   torch build+pad+rfft2: {t_torch*1e3:7.2f} ms   callback fused: {t_cb*1e3:7.2f} ms"
          f"   speedup x{t_torch/t_cb:.2f}")

cb.shutdown()
print("OK")
