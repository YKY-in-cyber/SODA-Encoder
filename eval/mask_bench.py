#!/usr/bin/env python3
"""Micro-bench of batched_shared_masks internals at the 4K production shapes.

Reproduces each stage with the same shapes/dtypes the production path uses, to
find where depth_masks_gpu (122 ms @ 4k70) actually goes, plus same-math
alternatives for the suspicious stages (the H-pass permute forces a contiguous
copy before conv1d; conv2d with (1,K)/(K,1) kernels avoids it natively).
"""
import time
import torch
import torch.nn.functional as F

dev = "cuda"
torch.manual_seed(0)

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
    return min(ts) * 1e3

def sep_blur_fp16(hard_mask, k1d, k_len):   # verbatim from production
    b, c, h, w = hard_mask.shape
    x = hard_mask.to(torch.float16).reshape(b * c * h, 1, w)
    x = F.conv1d(x, k1d, padding=k_len // 2)
    x = x.reshape(b, c, h, w)
    x = x.permute(0, 1, 3, 2).reshape(b * c * w, 1, h)
    x = F.conv1d(x, k1d, padding=k_len // 2)
    x = x.reshape(b, c, w, h).permute(0, 1, 3, 2)
    return x.float().clamp(0.0, 1.0)

def sep_blur_conv2d(hard_mask, kx, ky):     # same math, no permutes
    b, c, h, w = hard_mask.shape
    x = hard_mask.to(torch.float16)
    x = F.conv2d(x, kx, padding=(0, kx.shape[-1] // 2))    # (1,1,1,K)
    x = F.conv2d(x, ky, padding=(ky.shape[-2] // 2, 0))    # (1,1,K,1)
    return x.float().clamp(0.0, 1.0)

for (L, tag) in [(70, "4k70"), (30, "4k30")]:
    H, W = 2160, 3840
    depth = torch.randint(0, L, (1, 1, H, W), device=dev).float() / L
    band = torch.rand(1, 1, H, W, device=dev)
    print(f"===== {tag} (L={L}) =====")

    # A) hard-stack build: L compares + stack
    def hm_build():
        hm = []
        for i in range(L):
            v = (L - i - 1) / L
            hm.append(depth == v)
        return torch.stack(hm).view(L, 1, H, W)
    tA = bench(hm_build)

    # A') scatter alternative (one pass into f16, same values)
    hard16 = torch.zeros(L, 1, H, W, device=dev, dtype=torch.float16)
    def hm_scatter():
        bin_idx = (depth.view(-1) * L).long().clamp_(0, L - 1)   # stand-in quantiser
        out = torch.zeros(L, H * W, device=dev, dtype=torch.float16)
        out.scatter_(0, bin_idx.view(1, -1), 1.0)
        return out.view(L, 1, H, W)
    tA2 = bench(hm_scatter)

    hard_all = hm_build()
    t_conv16 = bench(lambda: hard_all.to(torch.float16))

    k25 = torch.randn(1, 1, 25, device=dev, dtype=torch.float16)
    t_blur_prod = bench(lambda: sep_blur_fp16(hard_all, k25, 25))
    kx = torch.randn(1, 1, 1, 25, device=dev, dtype=torch.float16)
    ky = torch.randn(1, 1, 25, 1, device=dev, dtype=torch.float16)
    t_blur_c2d = bench(lambda: sep_blur_conv2d(hard_all, kx, ky))
    # numerics identical? (same conv, different layout)
    r1 = sep_blur_fp16(hard_all, k25, 25)
    r2 = sep_blur_conv2d(hard_all, kx, ky)
    same = bool(torch.equal(r1, r2))

    # hi half-res chain (fast-mask-hi): avgpool -> sigma/2 blur -> upsample
    khi2 = torch.randn(1, 1, 181, device=dev, dtype=torch.float16)
    def hi_chain():
        h2 = F.avg_pool2d(hard_all.float(), 2).to(torch.float16)
        hi2 = sep_blur_fp16(h2, khi2, 181)
        return F.interpolate(hi2.float(), size=(H, W), mode="bilinear",
                             align_corners=False).to(torch.float16)
    t_hi = bench(hi_chain)

    base = sep_blur_fp16(hard_all, k25, 25)
    hi = hi_chain()
    def blend():
        soft = torch.empty(L, 1, H, W, dtype=torch.float32, device=dev)
        B = max(1, min(L, (1 << 28) // (H * W)))
        for st in range(0, L, B):
            en = min(L, st + B)
            blk = base[st:en].float()
            blk *= (1.0 - band)
            blk += hi[st:en].float() * band
            torch.clamp_(blk, 0.0, 1.0)
            soft[st:en] = blk
        return soft
    t_blend = bench(blend)

    soft = blend()
    def occ():
        d = soft.shape[0]
        hw = H * W
        B = max(1, min(d, (1 << 28) // hw))
        cum = None
        out = torch.empty_like(soft)
        for st in range(0, d, B):
            en = min(d, st + B)
            blk = 1.0 - soft[st:en]
            torch.cumprod(blk, dim=0, out=blk)
            excl = torch.cat([torch.ones_like(blk[:1]), blk[:-1]], dim=0)
            if cum is not None:
                excl = excl * cum[None]
            out[st:en] = soft[st:en] * excl
            cum = blk[-1].clone() if cum is None else cum * blk[-1]
        return out
    t_occ = bench(occ)
    occd = occ()
    def norm():
        denom = occd.sum(dim=0, keepdim=True)
        return occd / (denom + 1e-8)
    t_norm = bench(norm)

    tot = tA + t_conv16 + t_blur_prod + t_hi + t_blend + t_occ + t_norm
    print(f"  hm build (L compares)   : {tA:7.2f} ms   scatter-alt: {tA2:7.2f} ms")
    print(f"  base blur  (conv1d prod): {t_blur_prod:7.2f} ms   conv2d-alt: {t_blur_c2d:7.2f} ms  (bit-eq: {same})")
    print(f"  hi half-res chain       : {t_hi:7.2f} ms")
    print(f"  blend chunked           : {t_blend:7.2f} ms")
    print(f"  occlusion cumprod       : {t_occ:7.2f} ms")
    print(f"  norm                    : {t_norm:7.2f} ms")
    print(f"  sum(prod path)          : {tot:7.2f} ms")
    del hard_all, base, hi, soft, occd
    torch.cuda.empty_cache()
