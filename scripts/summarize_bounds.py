#!/usr/bin/env python3
"""Pair complex SLM fields and full-precision quality for the two FFT bounds."""

import argparse
import csv
import hashlib
import json
import os

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def quality(root, arm, image):
    path = os.path.join(root, arm, image, "quality.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def field_error(root, reference, test, image):
    ref_path = os.path.join(root, reference, image, "field_complex.npz")
    test_path = os.path.join(root, test, image, "field_complex.npz")
    out = {}
    num_all = 0.0
    den_all = 0.0
    with np.load(ref_path) as ref_npz, np.load(test_path) as test_npz:
        for channel in ("b", "g", "r"):
            ref = ref_npz[channel]
            test = test_npz[channel]
            if ref.shape != test.shape:
                raise ValueError(f"shape mismatch for {image}/{channel}: {ref.shape} vs {test.shape}")
            num = float(np.sum(np.abs(test.astype(np.complex128) - ref.astype(np.complex128)) ** 2,
                               dtype=np.float64))
            den = float(np.sum(np.abs(ref.astype(np.complex128)) ** 2, dtype=np.float64))
            out[channel] = float(np.sqrt(num / max(den, 1e-300)))
            num_all += num
            den_all += den
    out["all"] = float(np.sqrt(num_all / max(den_all, 1e-300)))
    return out


def compare(root, comparison, reference, test):
    ref_dir = os.path.join(root, reference)
    images = sorted(name for name in os.listdir(ref_dir)
                    if os.path.isdir(os.path.join(ref_dir, name)) and name.isdigit())
    if not images:
        raise ValueError(f"No image records in {ref_dir}")
    rows = []
    for image in images:
        qr = quality(root, reference, image)
        qt = quality(root, test, image)
        for key in ("sigma_s", "sigma_hi", "band_thresh", "band_dilate",
                    "aperture_kernel", "frozen_eval"):
            if qr[key] != qt[key]:
                raise ValueError(f"Frozen protocol mismatch: {image}/{key}")
        errors = field_error(root, reference, test, image)
        dp = float(qt["psnr"] - qr["psnr"])
        ds = float(qt["ssim"] - qr["ssim"])
        rows.append({
            "comparison": comparison,
            "image": image,
            "reference_arm": reference,
            "test_arm": test,
            "psnr_reference": qr["psnr"],
            "psnr_test": qt["psnr"],
            "delta_psnr": dp,
            "abs_delta_psnr": abs(dp),
            "ssim_reference": qr["ssim"],
            "ssim_test": qt["ssim"],
            "delta_ssim": ds,
            "abs_delta_ssim": abs(ds),
            "field_rel_b": errors["b"],
            "field_rel_g": errors["g"],
            "field_rel_r": errors["r"],
            "field_rel_all": errors["all"],
        })
    summary = {
        "comparison": comparison,
        "reference_arm": reference,
        "test_arm": test,
        "n": len(rows),
        "mean_delta_psnr": float(np.mean([r["delta_psnr"] for r in rows])),
        "mean_abs_delta_psnr": float(np.mean([r["abs_delta_psnr"] for r in rows])),
        "max_abs_delta_psnr": float(max(r["abs_delta_psnr"] for r in rows)),
        "mean_delta_ssim": float(np.mean([r["delta_ssim"] for r in rows])),
        "mean_abs_delta_ssim": float(np.mean([r["abs_delta_ssim"] for r in rows])),
        "max_abs_delta_ssim": float(max(r["abs_delta_ssim"] for r in rows)),
        "mean_field_rel_all": float(np.mean([r["field_rel_all"] for r in rows])),
        "max_field_rel_all": float(max(r["field_rel_all"] for r in rows)),
        "worst_psnr_image": max(rows, key=lambda r: r["abs_delta_psnr"])["image"],
        "worst_field_image": max(rows, key=lambda r: r["field_rel_all"])["image"],
    }
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--code", required=True)
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    all_rows = []
    summaries = []
    for spec in (
        ("layer_fft_batching", "layer_reference", "complex_batched"),
        ("real_half_spectrum", "complex_batched", "half_spectrum"),
    ):
        rows, summary = compare(root, *spec)
        all_rows.extend(rows)
        summaries.append(summary)
    csv_path = os.path.join(root, "bounds_per_image.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    result = {
        "protocol": "soda_fft_pipeline_bounds_v1",
        "field_relative_error": "||u_test-u_ref||_2 / ||u_ref||_2",
        "quality_delta": "test minus reference; full-precision per-image RGB-channel means",
        "code": args.code,
        "code_sha256": sha256(args.code),
        "summaries": summaries,
    }
    with open(os.path.join(root, "bounds_summary.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
