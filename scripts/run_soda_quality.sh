#!/usr/bin/env bash
# Full SODA quality with the frozen complete-reference evaluation profile.
set -euo pipefail
PKG=${PKG:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
CFG=${CFG:?Set CFG}
GPU=${GPU:?Set GPU}
OUT=${OUT:?Set OUT to a new output directory}
NFRAMES=${NFRAMES:-1}
IMG_DIR=${IMG_DIR:?Set IMG_DIR to the directory containing 0001.jpeg, ...}
DEPTH_DIR=${DEPTH_DIR:?Set DEPTH_DIR to the directory containing 0001_depth.png, ...}
R2C=${R2C:-1}
MASK_FAST=${MASK_FAST:-1}
SAVE_RECON=${SAVE_RECON:-0}
CODE="$PKG/code/direct_sum_fused_zcode.py"
TPN="$PKG/code/tpn_state_dict.pt"
[ ! -e "$OUT" ] || { echo "Output already exists: $OUT"; exit 2; }
mkdir -p "$OUT"
case "$CFG" in
  1k30) H=1080; W=1920; L=30; P=8.0; Z=20; PAD=120; SH=30; TH=18; DI=10; CHUNK=35 ;;
  1k50) H=1080; W=1920; L=50; P=8.0; Z=20; PAD=120; SH=30; TH=18; DI=10; CHUNK=35 ;;
  1k70) H=1080; W=1920; L=70; P=8.0; Z=20; PAD=120; SH=30; TH=18; DI=10; CHUNK=35 ;;
  1k100) H=1080; W=1920; L=100; P=8.0; Z=20; PAD=120; SH=30; TH=18; DI=10; CHUNK=35 ;;
  1k140) H=1080; W=1920; L=140; P=8.0; Z=20; PAD=120; SH=30; TH=18; DI=10; CHUNK=35 ;;
  1k30z10) H=1080; W=1920; L=30; P=8.0; Z=10; PAD=120; SH=30; TH=18; DI=10; CHUNK=35 ;;
  1k30z30) H=1080; W=1920; L=30; P=3.6; Z=30; PAD=120; SH=30; TH=18; DI=10; CHUNK=35 ;;
  1k30z40) H=1080; W=1920; L=30; P=3.6; Z=40; PAD=120; SH=30; TH=18; DI=10; CHUNK=35 ;;
  1k30p36) H=1080; W=1920; L=30; P=3.6; Z=20; PAD=120; SH=30; TH=18; DI=10; CHUNK=35 ;;
  1k70p36) H=1080; W=1920; L=70; P=3.6; Z=20; PAD=120; SH=30; TH=18; DI=10; CHUNK=35 ;;
  r720) H=720; W=1280; L=30; P=3.6; Z=20; PAD=60; SH=34; TH=36; DI=5; CHUNK=35 ;;
  r1440) H=1440; W=2560; L=30; P=3.6; Z=20; PAD=180; SH=26; TH=12; DI=15; CHUNK=35 ;;
  4k30) H=2160; W=3840; L=30; P=3.6; Z=20; PAD=240; SH=22; TH=9; DI=20; CHUNK=30 ;;
  4k70) H=2160; W=3840; L=70; P=3.6; Z=20; PAD=240; SH=60; TH=9; DI=20; CHUNK=35 ;;
  *) echo "Unknown config: $CFG"; exit 2 ;;
esac
IMGS=""; DEPS=""
for i in $(seq 1 "$NFRAMES"); do
  id=$(printf "%04d" "$i")
  IMGS="$IMGS,$IMG_DIR/${id}.jpeg"
  DEPS="$DEPS,$DEPTH_DIR/${id}_depth.png"
done
IMGS=${IMGS#,}; DEPS=${DEPS#,}
NO_RECON=1; [ "$SAVE_RECON" = 1 ] && NO_RECON=0
printf '%s\n' "{\"config\":\"$CFG\",\"gpu\":$GPU,\"frames\":$NFRAMES,\"height\":$H,\"width\":$W,\"layers\":$L,\"pitch_um\":$P,\"total_z_mm\":$Z,\"pad_extra\":$PAD,\"sigma_s\":4.0,\"sigma_hi\":$SH,\"band_thresh\":$TH,\"band_dilate\":$DI,\"band_limit\":\"tukey\",\"band_sigma\":1.4,\"band_transition\":0.10,\"frozen_eval\":\"soda_frozen_q_v1\",\"fft_r2c\":$R2C,\"mask_fast\":$MASK_FAST}" > "$OUT/run_protocol.json"
CUDA_VISIBLE_DEVICES="$GPU" ZC_FFT_R2C="$R2C" ZC_FFT_COMPILE="$R2C" \
  ZC_MASK_FAST="$MASK_FAST" ZC_NO_FOLD=0 ZC_TPN_PERCH=0 ZC_RAWPAD=0 \
  ZC_TOTAL_Z_MM="$Z" ZC_QUALITY_JSON=1 ZC_NO_RECON="$NO_RECON" \
  OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4} PYTHONUNBUFFERED=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m torch.distributed.run --nproc_per_node=1 \
    --master_addr=127.0.0.1 --master_port=$((32500 + GPU)) "$CODE" \
    --variant fused --height "$H" --width "$W" --layers "$L" --repeat 1 --chunk "$CHUNK" \
    --linear-conv 0 --pad-extra "$PAD" --forward-lc 1 --pitch-um "$P" \
    --aperture-sigma 4.0 --aperture-kernel 5 --aperture-spatial \
    --aperture-sigma-hi "$SH" --aperture-band-thresh "$TH" --aperture-band-dilate "$DI" \
    --occlusion --occlusion-norm --recon-mode softi \
    --band-limit-mode tukey --band-sigma 1.4 --band-transition 0.10 \
    --tpn-model "$TPN" --fast-pre --cache-setup --pipeline --sigma-workers 2 \
    --warmup-once --fast-mask-hi --warmup-frames 2 \
    --image "$IMGS" --depth "$DEPS" --outdir "$OUT" > "$OUT/run.log" 2>&1
python - "$OUT" "$NFRAMES" "$SH" "$TH" "$DI" <<'PY'
import json, math, sys
from pathlib import Path
out, n = sys.argv[1], int(sys.argv[2])
sh, th, di = float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
paths = sorted(Path(out).glob("0*/quality.json"))
assert len(paths) == n, (len(paths), n)
for path in paths:
    q = json.loads(path.read_text(encoding="utf-8"))
    assert q["frozen_eval"] == "soda_frozen_q_v1"
    assert q["sigma_s"] == 4.0 and q["aperture_kernel"] == 5
    assert q["sigma_hi"] == sh and q["band_thresh"] == th and q["band_dilate"] == di
    assert math.isfinite(q["psnr"]) and math.isfinite(q["ssim"])
print(f"validated {len(paths)} frozen SODA quality records")
PY
sha256sum "$CODE" "$TPN" "$PKG/scripts/run_soda_quality.sh" > "$OUT/.done"
echo "SODA_DONE $CFG $OUT"
