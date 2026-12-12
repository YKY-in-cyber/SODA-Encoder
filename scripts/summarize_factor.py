#!/usr/bin/env python3
"""Summarize the frozen-forward, frozen-q 2x2 factor matrix."""
import json
import math
import sys
from pathlib import Path

import numpy as np

CONFIGS = ("1k30", "1k70", "4k30", "4k70")
ARMS = ("s0_b075", "s0_full", "s1_b075", "s1_full")
IDS = tuple(f"{i:04d}" for i in range(1, 9))


def load(root, cfg, arm):
    result = {}
    for image in IDS:
        path = root / f"{cfg}_{arm}" / image / "quality.json"
        q = json.loads(path.read_text(encoding="utf-8"))
        assert q["image"] == image and q["frozen_eval"] == "soda_frozen_q_v1"
        assert q["sigma_s"] == 4.0
        result[image] = {m: float(q[m]) for m in ("psnr", "ssim")}
    return result


def describe(values):
    a = np.asarray(values, dtype=np.float64)
    se = float(a.std(ddof=1) / math.sqrt(len(a)))
    mean = float(a.mean())
    return {
        "n": len(a), "mean": mean, "se": se,
        "ci95_normal": [mean - 1.96 * se, mean + 1.96 * se],
        "positive": int((a > 0).sum()), "negative": int((a < 0).sum()),
        "min": float(a.min()), "max": float(a.max()),
        "per_image": [float(x) for x in a],
    }


def main():
    if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
        print("usage: python scripts/summarize_factor.py <root> <new-out-dir>")
        sys.exit(0 if len(sys.argv) > 1 else 2)
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    if out.exists():
        raise SystemExit(f"Output exists: {out}")
    out.mkdir(parents=True)
    data = {cfg: {arm: load(root, cfg, arm) for arm in ARMS} for cfg in CONFIGS}
    summary = {
        "protocol": "frozen_forward_q_v1 + soda_frozen_q_v1",
        "images": list(IDS), "pitch_um": 3.6,
        "delta_definition": "second named arm minus first named arm",
        "configs": {},
    }
    for cfg in CONFIGS:
        row = {"means": {}, "contrasts": {}}
        for arm in ARMS:
            row["means"][arm] = {
                m: float(np.mean([data[cfg][arm][i][m] for i in IDS]))
                for m in ("psnr", "ssim")
            }
        for name, a, b in (
            ("spatial_at_b075", "s0_b075", "s1_b075"),
            ("spatial_at_full", "s0_full", "s1_full"),
            ("band_without_spatial", "s0_b075", "s0_full"),
            ("band_with_spatial", "s1_b075", "s1_full"),
        ):
            row["contrasts"][name] = {
                m: describe([data[cfg][b][i][m] - data[cfg][a][i][m] for i in IDS])
                for m in ("psnr", "ssim")
            }
        summary["configs"][cfg] = row
    path = out / "factor_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for cfg, row in summary["configs"].items():
        means = " ".join(f"{arm}={row['means'][arm]['psnr']:.6f}/{row['means'][arm]['ssim']:.6f}" for arm in ARMS)
        contrasts = " ".join(f"{name}:dPSNR={values['psnr']['mean']:+.6f}" for name, values in row["contrasts"].items())
        print(f"{cfg}: {means}\n  {contrasts}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
