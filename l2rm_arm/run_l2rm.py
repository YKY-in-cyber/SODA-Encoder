"""Controlled L2RM reproduction with native self-consistent evaluation.

Encoding uses serial layer replacement, hard masks and a hard band-limit
window. Evaluation reuses the same trainer with ``spatial_aperture_mode='none'``
to construct L2RM's own hard-mask, occlusion and per-pixel-normalised weights.
No complete-SODA reference profile or frozen SODA q_i is created or used.
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import common_eval as CE  # noqa: E402

torch.backends.cudnn.enabled = False


def main():
    ap = CE.parse_std_args("L2RM controlled arm with native self-consistent evaluation")
    ap.add_argument("--warmup", type=int, default=0,
                    help="untimed full synthesis passes before timing")
    ap.add_argument("--timed", type=int, default=1,
                    help="timed passes; reported t is the mean")
    ap.add_argument("--full", action="store_true",
                    help="include image preprocessing in the timed region")
    ap.add_argument("--total-z-mm", type=float, default=None,
                    help="total depth in mm (default: 20 mm)")
    ap.add_argument("--skip-eval", action="store_true",
                    help="timing-only pass; evaluation remains outside timing")
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    device = torch.device("cuda:0")

    layers = args.layers
    H = 2160 if args.four_k else args.height
    W = 3840 if args.four_k else args.width
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    protocol = {
        "evaluation_protocol": "native_self_consistent_v1",
        "method": "l2rm_arm",
        "aperture_mode": "none",
        "encoding_spatial_aperture": "none",
        "evaluation_spatial_aperture": "none",
        "encoding_band_limit": "hard",
        "evaluation_forward_band_limit": "hard",
        "evaluation_reuses_encoding_trainer": True,
        "uses_soda_frozen_q": False,
        "occlusion": True,
        "occlusion_norm": True,
        "recon_mode": "softi",
        "forward_linear_conv": True,
        "pitch_um": args.pitch_um,
        "layers": layers,
        "height": H,
        "width": W,
        "total_z_mm": CE.TOTAL_Z_MM if args.total_z_mm is None else args.total_z_mm,
        "images": args.images,
        "warmup": args.warmup,
        "timed": args.timed,
        "full": args.full,
        "skip_eval": args.skip_eval,
        "l2rm_entry_sha256": CE._sha256(os.path.abspath(__file__)),
        "common_eval_sha256": CE._sha256(os.path.join(_HERE, "common_eval.py")),
        "soda_code_sha256": CE._sha256(
            os.path.join(CE.SODA_CODE, "direct_sum_fused_zcode.py")),
    }
    print(f"[cfg] l2rm_arm: {H}x{W} layers={layers} "
          "(encoding/evaluation: native hard masks, hard window, occlusion and norm)")
    print("[protocol] " + json.dumps(protocol, sort_keys=True))

    ids = [x.strip() for x in args.images.split(",") if x.strip()]
    trainer = CE.build_trainer(layers, H, W, args.pitch_um,
                               total_z_mm=args.total_z_mm)
    # The same aperture-none trainer supplies L2RM's native evaluation weights.
    trainer.spatial_aperture_mode = "none"
    phs_net = CE.load_tpn(device)
    results = []
    for _id in ids:
        img_p = os.path.join(args.data_root, "img", f"{_id}.jpeg")
        dep_p = os.path.join(args.data_root, "depth", f"{_id}_depth.png")
        ch_ps, ch_ss, ch_t = [], [], []
        recon_rgb = []
        for ch in range(3):
            optics = CE.build_channel_optics(
                ch, layers, H, W, args.pitch_um, band_limit_mode="hard",
                total_z_mm=args.total_z_mm)

            img_gray, image_amp_slm, image_depth_slm, u_full, _ = CE.load_input(
                optics, img_p, dep_p)

            def full_pass():
                nonlocal img_gray, image_amp_slm, image_depth_slm, u_full
                img_gray, image_amp_slm, image_depth_slm, u_full, _ = CE.load_input(
                    optics, img_p, dep_p)
                return synth()

            def synth():
                u = u_full.clone()
                for dep in range(layers):
                    if dep != 0:
                        layer_value = (layers - dep - 1) / layers
                        hard_mask = (image_depth_slm == layer_value)
                        u = u.clone()
                        u[hard_mask] = u_full[hard_mask]
                    if dep == layers - 1:
                        u = optics.prop_asm(optics.h_backward_s, ones_g(u), u0=u)
                    else:
                        u = optics.prop_asm(optics.h_backward_delta_s, ones_g(u), u0=u)
                return CE.encode_tpn(phs_net, optics, u)

            with torch.no_grad():
                for _ in range(args.warmup):
                    synth()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(args.timed):
                    phs_slm = full_pass() if args.full else synth()
            torch.cuda.synchronize()
            t_ch = (time.perf_counter() - t0) / max(1, args.timed)

            if args.skip_eval:
                ch_t.append(t_ch)
                print(f"  [{_id}|ch{ch}] t={t_ch:.3f}s (skip-eval)")
                continue
            p, s, gray, rec = CE.evaluate_channel(
                optics, trainer, img_p, dep_p, ch, phs_slm=phs_slm)
            ch_ps.append(p)
            ch_ss.append(s)
            ch_t.append(t_ch)
            recon_rgb.append(rec)
            print(f"  [{_id}|ch{ch}] t={t_ch:.3f}s PSNR={p:.4f} SSIM={s:.6f}")

        t_color = float(np.sum(ch_t))
        if args.skip_eval:
            results.append((_id, float("nan"), float("nan"), t_color))
            print(f"  [{_id}] colour t={t_color:.3f}s FPS={1.0/t_color:.3f} (skip-eval)")
            continue
        avg_p, avg_s = float(np.mean(ch_ps)), float(np.mean(ch_ss))
        results.append((_id, avg_p, avg_s, t_color))
        sub = os.path.join(outdir, _id)
        os.makedirs(sub, exist_ok=True)
        rgb = cv2.merge([recon_rgb[0], recon_rgb[1], recon_rgb[2]])
        cv2.imwrite(os.path.join(sub, "recon_rgb.png"), rgb)
        with open(os.path.join(sub, "summary.txt"), "w", encoding="utf-8") as f:
            f.write("method=l2rm_arm (serial replacement, hard masks/window, TPN)\n")
            f.write("evaluation=native_self_consistent_v1; "
                    "evaluation_reuses_encoding_trainer=True; uses_soda_frozen_q=False; "
                    "aperture_mode=none; band_limit=hard; "
                    "occlusion=True; occlusion_norm=True\n")
            f.write(f"full={args.full} warmup={args.warmup} timed={args.timed}\n")
            f.write(f"{H}x{W} pitch={args.pitch_um}um layers={layers}\n")
            f.write(f"colour t={t_color:.3f}s FPS={1.0/t_color:.3f} "
                    f"avgPSNR={avg_p:.4f} avgSSIM={avg_s:.4f}\n")
        print(f"  [{_id}] colour t={t_color:.3f}s FPS={1.0/t_color:.3f} "
              f"avgPSNR={avg_p:.4f} avgSSIM={avg_s:.4f}")

    summary = {r[0]: {"psnr": r[1], "ssim": r[2], "t": r[3]} for r in results}
    mean_t = float(np.mean([r[3] for r in results]))
    summary["_mean"] = {
        "psnr": float(np.mean([r[1] for r in results])),
        "ssim": float(np.mean([r[2] for r in results])),
        "t": mean_t,
        # Paper convention: reciprocal of mean colour-frame latency, not mean FPS.
        "fps": float(1.0 / mean_t),
    }
    summary["_protocol"] = protocol
    with open(os.path.join(outdir, "summary_l2rm_arm.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(f"[done] mean PSNR={summary['_mean']['psnr']:.4f} "
          f"SSIM={summary['_mean']['ssim']:.5f} FPS={summary['_mean']['fps']:.3f}")


def ones_g(ref):
    return torch.tensor(1.0, dtype=torch.complex64, device=ref.device)


if __name__ == "__main__":
    main()
