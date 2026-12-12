#!/usr/bin/env python3
"""Correctness check for the rfft2 half-spectrum reconstruction of channel_S.

2-D conjugate symmetry of a REAL input's spectrum is a point reflection
through DC:  X(-kx, -ky) = conj(X(kx, ky)).  Reconstructing the missing
negative-frequency half therefore mirrors BOTH axes:
    X(r, c) = conj(X((ph-r)%ph, pw-c))   for c > pw/2
The mirrored-conjugate transfer pack must use the same row permutation:
    Hb(r, m) = conj(H((ph-r)%ph, pw-m))  for m in 1..pw/2-1

Candidate pipeline (all norms dropped; round-trip cancels):
    F  = rfft2(pad(x*soft))                      # (L, ph, half)
    Sp = sum_k F_k * lp_k  * Hh_k                # Hh = H[..., :half]
    Sn = sum_k F_k * conj(lp_k) * Hb_k           # Hb as above
    S  = cat[alpha*Sp, alpha*conj(Sn[PR_rows, 1:half-1].flip(-1))]
    u  = ifftshift(ifftn(S))
must match the reference  u = ifftshift(ifftn_ortho((fftn_ortho(fld)*H).sum)).
"""
import torch
import torch.nn as nn

torch.manual_seed(0)
dev = "cuda"

def rel(a, b):
    return float((a - b).abs().mean() / (b.abs().mean() + 1e-30))

for (H, W, padpx, L) in [(96, 128, 24, 5), (216, 304, 60, 7), (540, 960, 30, 4)]:
    ph, pw = H + 2 * padpx, W + 2 * padpx
    half = pw // 2 + 1
    PR = (ph - torch.arange(ph, device=dev)) % ph       # row partner (0 and ph/2 fixed)
    x = torch.rand(L, H, W, device=dev)
    soft = torch.rand(L, H, W, device=dev)
    Hf = torch.randn(L, ph, pw, dtype=torch.complex64, device=dev)
    ky, kx = torch.meshgrid(torch.arange(ph, device=dev),
                            torch.arange(pw, device=dev), indexing="ij")
    sign = torch.where(((kx + ky) % 2) == 0, 1.0, -1.0).to(torch.complex64)
    H_fold = Hf * sign
    alpha = torch.exp(torch.tensor(1j * 0.37, dtype=torch.complex64))
    lp = torch.polar(torch.ones(L, device=dev), torch.rand(L, device=dev) * 6)

    pad = nn.ReflectionPad2d((padpx, padpx, padpx, padpx))

    # ---- reference: current complex path ----
    fld = (x * soft).to(torch.complex64) * (alpha * lp).view(L, 1, 1)
    U = torch.fft.fftn(pad(fld), dim=(-2, -1), norm="ortho")
    S_ref = (U * H_fold).sum(dim=0)
    u_ref = torch.fft.ifftshift(torch.fft.ifftn(S_ref, dim=(-2, -1), norm="ortho"),
                                dim=(-2, -1))

    # ---- candidate r2c path ----
    Hh = H_fold[..., :half].contiguous()
    Hb = torch.zeros_like(Hh)
    Hb[..., :, 1:half - 1] = torch.conj(H_fold[:, PR][..., half:].flip(-1))
    xp = pad(x * soft)
    F = torch.fft.rfft2(xp, dim=(-2, -1))                  # (L, ph, half)
    Fp = F * lp.view(L, 1, 1)
    Fn = F * torch.conj(lp).view(L, 1, 1)
    Sp = torch.zeros(ph, half, dtype=torch.complex64, device=dev)
    Sn = torch.zeros_like(Sp)
    for k in range(L):
        Sp = Sp + Fp[k] * Hh[k]
        Sn = Sn + Fn[k] * Hb[k]
    neg = torch.conj(Sn[PR][..., 1:half - 1].flip(-1))
    S_r2c = torch.cat([Sp * alpha, neg * alpha], dim=-1)
    u_r2c = torch.fft.ifftshift(torch.fft.ifftn(S_r2c, dim=(-2, -1)), dim=(-2, -1))

    r_direct = rel(u_r2c, u_ref)
    print(f"grid {ph}x{pw} L={L}: rel(u)={r_direct:.3e}")
    assert r_direct < 1e-5, "r2c reconstruction does not match reference"

print("OK — r2c half-spectrum path matches the complex reference to round-off")
