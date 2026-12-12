#!/usr/bin/env python3
"""Build manuscript-ready quality and paired-statistics tables.

All deltas are SODA minus L2RM. SODA sources are explicitly listed in a JSON map.
SODA and its ablations retain the frozen SODA reference q_i protocol; the L2RM
side uses the native_self_consistent_v1 quality campaign.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path


def load_soda_source(root, paired_loader):
    """Load full-precision new records or strict 0001-0900 archived records."""
    root = Path(root)
    if list(root.glob('0*/quality.json')):
        return paired_loader(str(root))
    pattern = re.compile(r'avgPSNR=([0-9.eE+-]+)\s+avgSSIM=([0-9.eE+-]+)')
    rows = {}
    for path in root.glob('0*/summary.txt'):
        image_id = path.parent.name
        if not re.fullmatch(r'0[0-9]{3}', image_id):
            continue
        match = pattern.search(path.read_text(encoding='utf-8', errors='replace'))
        if not match:
            raise ValueError(f'Missing archived quality metrics: {path}')
        rows[image_id] = {'psnr': float(match.group(1)), 'ssim': float(match.group(2))}
    if not rows:
        raise ValueError(f'No supported SODA quality records under {root}')
    return rows, 'per_image_summary_txt (strict numeric IDs)'

CONFIGS = [
    '1k30', '1k50', '1k70', '1k100', '1k140',
    '1k30z10', '1k30z30', '1k30z40',
    '1k30p36', '1k70p36', 'r720', 'r1440', '4k30', '4k70',
]
EXTERNAL8_SODA_FULL = {'1k30', '1k70', '4k30', '4k70'}


def subset(values, ids):
    missing = set(ids) - set(values)
    if missing:
        raise ValueError(f'Missing image IDs: {sorted(missing)[:20]}')
    return {k: values[k] for k in ids}


def stats_with_means(ref, test, paired_stats):
    _, _, stats = paired_stats(ref, test)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quality-root', required=True)
    ap.add_argument('--ablation-root', required=True)
    ap.add_argument('--sources', required=True,
                    help='JSON object: config -> SODA record directory')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    quality_root = Path(args.quality_root)
    ablation_root = Path(args.ablation_root)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'Output already exists: {out}')
    out.mkdir(parents=True)
    source_map = json.loads(Path(args.sources).read_text(encoding='utf-8'))
    if set(source_map) != set(CONFIGS):
        raise ValueError(f'Source map mismatch: {sorted(set(source_map) ^ set(CONFIGS))}')
    sys.path.insert(0, str(quality_root.parents[2] / 'scripts'))
    # The campaign root is <pkg>/retests/20261203/<name>.
    from paired_quality import load_quality, paired_stats

    expected = {f'{i:04d}' for i in range(1, 901)}
    ids8 = [f'{i:04d}' for i in range(1, 9)]
    result = {
        'protocol': 'method_specific_self_consistent_v1',
        'protocols': {
            'soda_quality_and_ablation': 'soda_frozen_q_v1',
            'l2rm_quality': 'native_self_consistent_v1',
        },
        'delta_definition': 'SODA minus L2RM',
        'ci_method': 'normal approximation: paired mean +/- 1.96 * sample SE',
        'quality_root': str(quality_root),
        'ablation_root': str(ablation_root),
        'paired_900': {},
        'paired_external8': {},
    }
    table_rows = []
    external_rows = []
    for cfg in CONFIGS:
        l2rm_root = quality_root / cfg
        l2rm, l2rm_kind = load_quality(str(l2rm_root))
        if set(l2rm) != expected or l2rm_kind != 'summary_l2rm_arm.json':
            raise ValueError(f'{cfg}: invalid new L2RM records: n={len(l2rm)}, format={l2rm_kind}')
        soda_root = Path(source_map[cfg])
        soda, soda_kind = load_soda_source(soda_root, load_quality)
        if set(soda) != expected:
            raise ValueError(f'{cfg}: SODA records do not cover all 900 images: n={len(soda)}')
        paired = stats_with_means(l2rm, soda, paired_stats)
        result['paired_900'][cfg] = {
            'soda_root': str(soda_root), 'soda_format': soda_kind,
            'l2rm_root': str(l2rm_root), 'l2rm_format': l2rm_kind,
            'stats': paired,
        }
        table_rows.append({
            'config': cfg, 'n': 900,
            'soda_psnr': paired['psnr']['test_mean'],
            'l2rm_psnr': paired['psnr']['reference_mean'],
            'delta_psnr': paired['psnr']['delta_mean'],
            'delta_psnr_se': paired['psnr']['se'],
            'delta_psnr_ci95_low': paired['psnr']['ci95_normal'][0],
            'delta_psnr_ci95_high': paired['psnr']['ci95_normal'][1],
            'psnr_win_rate': paired['psnr']['win_rate'],
            'soda_ssim': paired['ssim']['test_mean'],
            'l2rm_ssim': paired['ssim']['reference_mean'],
            'delta_ssim': paired['ssim']['delta_mean'],
            'delta_ssim_se': paired['ssim']['se'],
            'delta_ssim_ci95_low': paired['ssim']['ci95_normal'][0],
            'delta_ssim_ci95_high': paired['ssim']['ci95_normal'][1],
            'ssim_win_rate': paired['ssim']['win_rate'],
        })
        if cfg in EXTERNAL8_SODA_FULL:
            soda8_root = ablation_root / f'{cfg}_full'
            soda8, soda8_kind = load_quality(str(soda8_root))
            if set(soda8) != set(ids8) or soda8_kind != 'quality.json':
                raise ValueError(f'{cfg}: invalid eight-image full arm')
        else:
            soda8_root = soda_root
            soda8 = subset(soda, ids8)
            soda8_kind = soda_kind + ' (first eight IDs)'
        l2rm8 = subset(l2rm, ids8)
        paired8 = stats_with_means(l2rm8, soda8, paired_stats)
        result['paired_external8'][cfg] = {
            'soda_root': str(soda8_root), 'soda_format': soda8_kind,
            'l2rm_root': str(l2rm_root), 'l2rm_ids': ids8,
            'stats': paired8,
        }
        external_rows.append({
            'config': cfg, 'n': 8,
            'soda_psnr': paired8['psnr']['test_mean'],
            'l2rm_psnr': paired8['psnr']['reference_mean'],
            'delta_psnr': paired8['psnr']['delta_mean'],
            'soda_ssim': paired8['ssim']['test_mean'],
            'l2rm_ssim': paired8['ssim']['reference_mean'],
            'delta_ssim': paired8['ssim']['delta_mean'],
        })
    for name, rows in [('paired_900.csv', table_rows), ('paired_external8.csv', external_rows)]:
        with (out / name).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / 'stage2_quality_summary.json').write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'paired_900': table_rows, 'paired_external8': external_rows},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
