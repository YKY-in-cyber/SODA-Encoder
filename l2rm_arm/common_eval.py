"""Shared evaluation harness for the controlled L2RM reproduction.

The current L2RM entry uses native self-consistent evaluation: the same
aperture-none trainer supplies hard-mask, occlusion and per-pixel-normalised
weights. An optional independent complete-SODA reference profile is retained
only for legacy frozen-q_i comparisons; it is not used by the current entry.
"""

import argparse
import hashlib
import json
import os
import sys
from types import SimpleNamespace

import torch

# Native convolution avoids the host's intermittent cuDNN initialisation error.
torch.backends.cudnn.enabled = False

_HERE = os.path.dirname(os.path.abspath(__file__))
SODA_CODE = os.path.abspath(os.path.join(_HERE, "..", "code"))
if SODA_CODE not in sys.path:
    sys.path.insert(0, SODA_CODE)

import direct_sum_fused_zcode as dsz  # noqa: E402

load_input = dsz.load_input
forward_reconstruct = dsz.forward_reconstruct
build_depth_weights = dsz.build_depth_weights

TOTAL_Z_MM = 20.0
TPN_CKPT = os.path.join(SODA_CODE, "tpn_state_dict.pt")
EVAL_SIGMA = 4.0
EVAL_PROTOCOL = "soda_frozen_q_v1"


def setup_protocol(layers, height, width, pitch_um=3.6, total_z_mm=None):
    """Set the same module globals as the SODA command-line pipeline."""
    thick = (TOTAL_Z_MM if total_z_mm is None else total_z_mm) / layers
    dsz.THICK_MM = thick
    dsz.FIRST_Z = thick / 1000.0
    dsz.DELTA_Z = thick / 1000.0
    dsz.PITCH = float(pitch_um) * 1e-6
    return thick


def build_channel_optics(channel, layers, height, width, pitch_um=3.6,
                         band_limit_mode="tukey", total_z_mm=None):
    """Forward-evaluation optics: factor-0.75 window and 2x linear grid."""
    setup_protocol(layers, height, width, pitch_um, total_z_mm)
    return dsz.build_optics(
        channel=channel, layers=layers, Hh=height, Ww=width,
        linear_conv=True, band_limit_mode=band_limit_mode,
        band_transition=0.10, band_sigma=0.50, band_order=8,
    )


def build_trainer(layers, height, width, pitch_um=3.6, total_z_mm=None):
    """Build a trainer; the caller selects its aperture mode before evaluation."""
    setup_protocol(layers, height, width, pitch_um, total_z_mm)
    optics = build_channel_optics(0, layers, height, width, pitch_um,
                                  total_z_mm=total_z_mm)
    return dsz._make_trainer(optics, EVAL_SIGMA, use_occlusion=True,
                             aperture_mode="gaussian")


def make_frozen_reference(args):
    """Create an independent profile consumed by build_frozen_eval_weights()."""
    return SimpleNamespace(
        height=int(2160 if args.four_k else args.height),
        width=int(3840 if args.four_k else args.width),
        aperture_kernel=int(args.eval_kernel),
        aperture_sigma_hi=float(args.eval_sigma_hi),
        aperture_band_thresh=float(args.eval_band_thresh),
        aperture_band_dilate=int(args.eval_band_dilate),
    )


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def frozen_protocol(profile):
    """Return metadata written beside every frozen-quality summary."""
    return {
        "evaluation_protocol": EVAL_PROTOCOL,
        "reference_source": "direct_sum_fused_zcode.build_frozen_eval_weights",
        "reference_is_independent_of_encoding_trainer": True,
        "sigma_s": EVAL_SIGMA,
        "aperture_mode": "gaussian",
        "aperture_kernel": profile.aperture_kernel,
        "sigma_hi": profile.aperture_sigma_hi,
        "band_thresh": profile.aperture_band_thresh,
        "band_dilate": profile.aperture_band_dilate,
        "occlusion": True,
        "occlusion_norm": True,
        "recon_mode": "softi",
        "forward_linear_conv": True,
        "forward_band_limit": "hard",
        "height": profile.height,
        "width": profile.width,
        "soda_code": SODA_CODE,
        "soda_code_sha256": _sha256(os.path.join(SODA_CODE, "direct_sum_fused_zcode.py")),
    }


def load_tpn(device):
    from checkpoint_utils import load_phase_model
    return load_phase_model(TPN_CKPT, device=device)


def encode_tpn(phs_net, fwd_optics, u_slm):
    """TPN pure-phase encoding, including simulation-grating subtraction."""
    return dsz.encode_slm_phase(phs_net, fwd_optics, u_slm)


@torch.no_grad()
def evaluate_channel(fwd_optics, trainer, img_path, depth_path, channel,
                     phs_slm=None, u_slm=None, recon_mode="softi",
                     reference_profile=None):
    """Evaluate with native trainer weights by default, or legacy frozen q_i."""
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim

    img_gray, image_amp_slm, image_depth_slm, _u, image_ints_ts = load_input(
        fwd_optics, img_path, depth_path)
    if reference_profile is None:
        # Current controlled L2RM: native self-consistent evaluation weights.
        rec_weights = build_depth_weights(
            trainer, fwd_optics, image_depth_slm,
            occlusion=True, occlusion_norm=True)
    else:
        # Legacy comparisons only; the current L2RM entry does not pass a profile.
        rec_weights = dsz.build_frozen_eval_weights(
            fwd_optics, image_depth_slm, depth_path,
            reference_profile.height, reference_profile.width, reference_profile)
    rec_img = forward_reconstruct(
        fwd_optics, u_slm, image_amp_slm, image_depth_slm, image_ints_ts,
        phs_slm=phs_slm, depth_weights=rec_weights, recon_mode=recon_mode)
    p = psnr(img_gray, rec_img, data_range=255)
    s = ssim(img_gray, rec_img, data_range=255)
    return float(p), float(s), img_gray, rec_img


class Timer:
    """CUDA-synchronised wall timer with symmetric warmup/repeat counts."""

    def __init__(self, warmup=3, repeat=5):
        self.warmup, self.repeat = warmup, repeat

    def run(self, fn, *a, **k):
        for _ in range(self.warmup):
            fn(*a, **k)
        torch.cuda.synchronize()
        import time
        t0 = time.perf_counter()
        for _ in range(self.repeat):
            out = fn(*a, **k)
        torch.cuda.synchronize()
        return out, (time.perf_counter() - t0) / self.repeat


def parse_std_args(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--layers", type=int, default=30)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--4k", action="store_true", dest="four_k")
    ap.add_argument("--pitch-um", type=float, default=3.6)
    ap.add_argument("--images", type=str,
                    default="0001,0002,0003,0004,0005,0006,0007,0008")
    ap.add_argument("--data-root", type=str, required=True,
                    help="root containing img/<id>.jpeg and depth/<id>_depth.png")
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--gpu", type=str, default="0")
    ap.add_argument("--method-tag", type=str, default="")
    ap.add_argument("--eval-sigma-hi", type=float, default=None,
                    help="legacy frozen SODA reference sigma_hi; unused natively")
    ap.add_argument("--eval-band-thresh", type=float, default=None,
                    help="legacy frozen SODA reference threshold; unused natively")
    ap.add_argument("--eval-band-dilate", type=int, default=None,
                    help="legacy frozen SODA reference dilation; unused natively")
    ap.add_argument("--eval-kernel", type=int, default=5,
                    help="legacy frozen SODA reference kernel; unused natively")
    return ap
