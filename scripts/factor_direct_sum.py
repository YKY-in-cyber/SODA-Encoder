#!/usr/bin/env python3
"""Isolated frozen-forward entry for the 2x2 SODA factor ablation.

The production pipeline remains untouched.  Only the encoding optics follow the
CLI window and ZC_ENC_BAND_SCALE.  Linear forward-evaluation optics always use
ZC_EVAL_BAND_* (production Tukey, scale 1.0 in the factor campaign).
"""
import json
import os
import sys

PKG = os.environ.get("PKG", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PKG, "code"))
import direct_sum_fused_zcode as dsz  # noqa: E402

_BaseOptics = dsz.Optics


class BandScaledOptics(_BaseOptics):
    """Add the historically used radial cutoff scale without changing defaults."""

    def __init__(self, *args, band_scale=1.0, **kwargs):
        self.band_scale = float(band_scale)
        if not (self.band_scale > 0.0):
            raise ValueError("band_scale must be positive")
        super().__init__(*args, **kwargs)

    def _band_limit_window(self, FX, FY, fx_max, fy_max):
        return super()._band_limit_window(
            FX, FY, fx_max * self.band_scale, fy_max * self.band_scale)


def _float_env(name, default):
    value = float(os.environ.get(name, default))
    if not (value > 0.0):
        raise ValueError(f"{name} must be positive")
    return value


def build_optics(channel, layers, Hh, Ww, linear_conv=True,
                 band_limit_mode="hard", band_transition=0.10,
                 band_sigma=0.50, band_order=8):
    # In this campaign encoding is --linear-conv 0 and evaluation is
    # --forward-lc 1.  The wrapper is intentionally not a general entry point.
    is_eval = bool(linear_conv)
    if is_eval:
        band_limit_mode = os.environ.get("ZC_EVAL_BAND_MODE", "tukey")
        band_transition = _float_env("ZC_EVAL_BAND_TRANSITION", "0.10")
        band_sigma = _float_env("ZC_EVAL_BAND_SIGMA", "1.4")
        band_scale = _float_env("ZC_EVAL_BAND_SCALE", "1.0")
    else:
        band_scale = _float_env("ZC_ENC_BAND_SCALE", "1.0")
    return BandScaledOptics(
        channel=channel, first_z=dsz.FIRST_Z, delta_z=dsz.DELTA_Z,
        layer_num=layers, LCoS_res_h=Hh, LCoS_res_w=Ww,
        LCoS_pitch=dsz.PITCH, linear_conv=linear_conv,
        band_limit=True, band_limit_mode=band_limit_mode,
        soft_aperture_transition=band_transition,
        soft_aperture_gaussian_sigma=band_sigma,
        soft_aperture_order=band_order, band_scale=band_scale,
    )


def main():
    if os.environ.get("ZC_FACTOR_PROTOCOL") != "frozen_forward_q_v1":
        raise SystemExit("Set ZC_FACTOR_PROTOCOL=frozen_forward_q_v1")
    if "--linear-conv" not in sys.argv or sys.argv[sys.argv.index("--linear-conv") + 1] != "0":
        raise SystemExit("Factor wrapper requires encoding --linear-conv 0")
    if "--forward-lc" not in sys.argv or sys.argv[sys.argv.index("--forward-lc") + 1] != "1":
        raise SystemExit("Factor wrapper requires evaluation --forward-lc 1")
    dsz.Optics = BandScaledOptics
    dsz.build_optics = build_optics
    protocol = {
        "factor_protocol": "frozen_forward_q_v1",
        "encoding_band_scale": _float_env("ZC_ENC_BAND_SCALE", "1.0"),
        "evaluation_band_mode": os.environ.get("ZC_EVAL_BAND_MODE", "tukey"),
        "evaluation_band_scale": _float_env("ZC_EVAL_BAND_SCALE", "1.0"),
        "evaluation_band_transition": _float_env("ZC_EVAL_BAND_TRANSITION", "0.10"),
        "evaluation_band_sigma": _float_env("ZC_EVAL_BAND_SIGMA", "1.4"),
        "evaluation_forward_lc": 1,
        "frozen_q": "soda_frozen_q_v1",
    }
    print("[factor-protocol] " + json.dumps(protocol, sort_keys=True), flush=True)
    dsz.main()


if __name__ == "__main__":
    main()
