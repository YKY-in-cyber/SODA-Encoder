#!/usr/bin/env python3
"""Paired PSNR/SSIM differences, normal 95% CIs and per-image win rates."""

import argparse
import csv
import glob
import json
import math
import os
import re

import numpy as np


def load_quality(root):
    l2rm = os.path.join(root, "summary_l2rm_arm.json")
    if os.path.isfile(l2rm):
        with open(l2rm, encoding="utf-8") as f:
            raw = json.load(f)
        rows = {k: {"psnr": float(v["psnr"]), "ssim": float(v["ssim"])}
                for k, v in raw.items() if not k.startswith("_")}
        return rows, "summary_l2rm_arm.json"
    rows = {}
    for path in glob.glob(os.path.join(root, "0*", "quality.json")):
        with open(path, encoding="utf-8") as f:
            q = json.load(f)
        rows[q["image"]] = {"psnr": float(q["psnr"]), "ssim": float(q["ssim"])}
    if rows:
        return rows, "quality.json"
    average = os.path.join(root, "average_summary.txt")
    if os.path.isfile(average):
        pattern = re.compile(r"^\s*(\w+):.*PSNR=([0-9.eE+-]+)\s+SSIM=([0-9.eE+-]+)")
        with open(average, encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = pattern.match(line)
                if m:
                    rows[m.group(1)] = {"psnr": float(m.group(2)), "ssim": float(m.group(3))}
        if rows:
            return rows, "average_summary.txt (printed precision)"
    raise ValueError(f"No supported per-image quality records under {root}")


def paired_stats(ref, test):
    dp = np.asarray([test[k]["psnr"] - ref[k]["psnr"] for k in sorted(ref)], dtype=np.float64)
    ds = np.asarray([test[k]["ssim"] - ref[k]["ssim"] for k in sorted(ref)], dtype=np.float64)

    def metric(diff):
        se = float(np.std(diff, ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else float("nan")
        mean = float(np.mean(diff))
        return {
            "reference_mean": None,
            "test_mean": None,
            "delta_mean": mean,
            "se": se,
            "ci95_normal": [mean - 1.96 * se, mean + 1.96 * se],
            "win_rate": float(np.mean(diff > 0)),
            "wins": int(np.sum(diff > 0)),
            "n": int(len(diff)),
            "min_delta": float(np.min(diff)),
            "max_delta": float(np.max(diff)),
        }

    p = metric(dp)
    s = metric(ds)
    p["reference_mean"] = float(np.mean([v["psnr"] for v in ref.values()]))
    p["test_mean"] = float(np.mean([v["psnr"] for v in test.values()]))
    s["reference_mean"] = float(np.mean([v["ssim"] for v in ref.values()]))
    s["test_mean"] = float(np.mean([v["ssim"] for v in test.values()]))
    return dp, ds, {"psnr": p, "ssim": s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="baseline root")
    ap.add_argument("--test", required=True, help="method root; delta=test-reference")
    ap.add_argument("--out", required=True, help="new output directory")
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"Output already exists: {args.out}")
    os.makedirs(args.out)
    ref, ref_kind = load_quality(args.reference)
    test, test_kind = load_quality(args.test)
    if set(ref) != set(test):
        missing = sorted(set(ref) ^ set(test))
        raise ValueError(f"Image IDs differ; symmetric difference: {missing[:20]}")
    dp, ds, summary = paired_stats(ref, test)
    ids = sorted(ref)
    with open(os.path.join(args.out, "paired_per_image.csv"), "w", newline="", encoding="utf-8") as f:
        fields = ["image", "psnr_reference", "psnr_test", "delta_psnr",
                  "ssim_reference", "ssim_test", "delta_ssim"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for k, p, s in zip(ids, dp, ds):
            writer.writerow({
                "image": k, "psnr_reference": ref[k]["psnr"],
                "psnr_test": test[k]["psnr"], "delta_psnr": float(p),
                "ssim_reference": ref[k]["ssim"], "ssim_test": test[k]["ssim"],
                "delta_ssim": float(s),
            })
    summary.update({
        "reference_root": os.path.abspath(args.reference),
        "test_root": os.path.abspath(args.test),
        "reference_format": ref_kind,
        "test_format": test_kind,
        "delta_definition": "test minus reference",
        "ci_method": "normal approximation: paired mean +/- 1.96 * sample SE",
    })
    with open(os.path.join(args.out, "paired_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
