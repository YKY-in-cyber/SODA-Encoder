#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SODA-Encoder 单图推理入口：输入 RGB + 深度图，输出纯相位全息图（两种口径）。

产物（写入 --outdir/<图名>/）：
  phase_b/g/r.png      【真实 SLM 载入口径】TPN 网络原始输出（不减光栅），
                       ((phi-mean+pi) mod 2pi)/2pi*255，加载到 SLM 用这组。
  phase_sim_b/g/r.png  【数值仿真口径】网络输出 − phase_grating（隔行 π），
                       论文 PSNR/SSIM 以该相位计算；勿加载到 SLM。
  holo_rgb16.png       三通道 16bit 主档（SLM 口径，mod 2pi 高精度版）。
  recon_mgpu_w1_lc0_rgb.png + summary.txt  数值重建与指标（仿真口径）。
  README_holo_convention.txt  口径说明。

用法（4K 主工作点，bbb 示例）：
  python predict.py --gpu 0
  python predict.py --gpu 0 --preset 1k --image ... --depth ... --outdir pred/myrun
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"

# 工作点参数表（同 scripts/gen_holo_los.py 的 CONFIGS，主工作点 30 层/总深 20 mm）
PRESETS = {  # res: (H, W, pad, sigma_hi@30L, band_thresh, band_dilate, chunk)
    "1k":   dict(H=1080, W=1920, pad=120, sh=30, th=18, di=10, ck=35),
    "4k":   dict(H=2160, W=3840, pad=240, sh=22, th=9,  di=20, ck=30),
    "720p": dict(H=720,  W=1280, pad=60,  sh=34, th=36, di=5,  ck=35),
    "1440p": dict(H=1440, W=2560, pad=180, sh=26, th=12, di=15, ck=35),
}


def sigma_hi_for(res, layers):
    """按补充材料配置表选择轮廓带加宽 sigma_hi。"""
    base = PRESETS[res]["sh"]
    if res == "1k":
        return base
    return 60 if layers >= 70 else base


def chunk_for(res, layers):
    """主表工作点：1K 70 层 chunk=70，4K 70 层 chunk=35。"""
    if layers < 70:
        return PRESETS[res]["ck"]
    return {"1k": 70, "4k": 35}.get(res, 70)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default=str(ROOT / "eval" / "bbb.jpeg"))
    ap.add_argument("--depth", default=str(ROOT / "eval" / "bbb_depth.png"))
    ap.add_argument("--outdir", default=str(ROOT / "pred"))
    ap.add_argument("--preset", choices=sorted(PRESETS), default="4k")
    ap.add_argument("--layers", type=int, default=30, help="深度层数（默认 30）")
    ap.add_argument("--total-z-mm", type=float, default=20.0, help="总深 mm（默认 20）")
    ap.add_argument("--pitch-um", type=float, default=None,
                    help="SLM 像素间隔；默认 1K=8.0、其他分辨率=3.6 μm")
    ap.add_argument("--band-transition", type=float, default=0.10,
                    help="Tukey 过渡参数；主表复现=0.10，部署建议=0.15")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--master-port", type=int, default=30339,
                    help="torch.distributed rendezvous port (默认 30339)；"
                         "在同一台机器上并发跑多个实例时改成不同端口")
    ap.add_argument("--gpu-band", action="store_true",
                    help="把空间带限掩码的膨胀+高斯模糊搬到 GPU（ZC_BAND_GPU=1）；"
                         "默认 CPU band。RTX 主机建议保持 CPU；A100 可开。")
    ap.add_argument("--fft-legacy", action="store_true",
                    help="退回旧的复数全谱 FFT 路径（ZC_FFT_R2C=0）。默认启用 rfft2 实数半谱"
                         "路径：backward 提速约 2.1x（rfft2 半谱 + 归纳器融合 build+pad），PSNR 差异在 1e-3 dB 量级（roundoff）。"
                         "需要与旧产物逐位一致时用本开关。")
    args = ap.parse_args()

    p = PRESETS[args.preset]
    sh = sigma_hi_for(args.preset, args.layers)
    ck = chunk_for(args.preset, args.layers)
    pitch_um = args.pitch_um if args.pitch_um is not None else (8.0 if args.preset == "1k" else 3.6)
    cmd = [sys.executable, "-m", "torch.distributed.run",
           "--nproc_per_node=1", "--master_port", str(args.master_port),
           str(CODE / "direct_sum_fused_zcode.py"),
           "--variant", "fused", "--chunk", str(ck),
           "--height", str(p["H"]), "--width", str(p["W"]),
           "--layers", str(args.layers), "--repeat", "1",
           "--linear-conv", "0", "--pad-extra", str(p["pad"]), "--forward-lc", "1",
           "--pitch-um", str(pitch_um), "--aperture-sigma", "4.0",
           "--recon-mode", "softi", "--band-limit-mode", "tukey",
           "--band-sigma", "1.4", "--band-transition", str(args.band_transition),
           "--aperture-spatial", "--aperture-sigma-hi", str(sh),
           "--aperture-band-thresh", str(p["th"]),
           "--aperture-band-dilate", str(p["di"]),
           "--occlusion", "--occlusion-norm",
           "--tpn-model", str(CODE / "tpn_state_dict.pt"),
           "--fast-pre", "--cache-setup", "--pipeline", "--sigma-workers", "2",
           "--warmup-once", "--fast-mask-hi", "--warmup-frames", "1",
           "--image", args.image, "--depth", args.depth,
           "--outdir", args.outdir]
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=str(args.gpu),
               ZC_DUMP_HOLO="1", ZC_TOTAL_Z_MM=str(args.total_z_mm),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if args.gpu_band:
        env["ZC_BAND_GPU"] = "1"
    if not args.fft_legacy:
        env["ZC_FFT_R2C"] = "1"
    print("[predict] " + " ".join(cmd[:6]) + " ...")
    r = subprocess.run(cmd, env=env, cwd=str(ROOT))
    if r.returncode != 0:
        sys.exit(r.returncode)
    sub = Path(args.outdir) / Path(args.image).stem
    print(f"\n[predict] done -> {sub}")
    print("[predict] SLM 载入用 phase_b/g/r.png（不减光栅）；"
          "数值仿真口径见 phase_sim_b/g/r.png，勿上 SLM。")
    v = subprocess.run([sys.executable, str(ROOT / "verify_holo.py")] +
                       [str(sub / f"phase_{c}.png") for c in "bgr"])
    sys.exit(v.returncode)


if __name__ == "__main__":
    main()
