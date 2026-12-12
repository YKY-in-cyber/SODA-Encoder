#!/bin/bash
# 4K70, paired-image quality bounds for layer batching and real half-spectrum FFT.
# The layer-reference arm contains an extra concatenation and is NOT for timing.
set -euo pipefail
PKG=${PKG:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
IMG_DIR=${IMG_DIR:?Set IMG_DIR to the directory containing 0001.jpeg, ...}
DEPTH_DIR=${DEPTH_DIR:?Set DEPTH_DIR to the directory containing 0001_depth.png, ...}
OUT_ROOT=${OUT_ROOT:?Set OUT_ROOT to a new output directory}
GPU=${GPU:-0}
NFRAMES=${NFRAMES:-8}
CODE="$PKG/code/direct_sum_fused_zcode.py"
TPN="$PKG/code/tpn_state_dict.pt"
[ ! -e "$OUT_ROOT" ] || { echo "OUT_ROOT already exists: $OUT_ROOT"; exit 2; }
mkdir -p "$OUT_ROOT"

IMGS=""; DEPS=""
for i in $(seq 1 "$NFRAMES"); do
  id=$(printf "%04d" "$i")
  IMGS="$IMGS,$IMG_DIR/${id}.jpeg"
  DEPS="$DEPS,$DEPTH_DIR/${id}_depth.png"
done
IMGS=${IMGS#,}; DEPS=${DEPS#,}

run_arm() {
  local arm=$1 r2c=$2 layer_ref=$3 out="$OUT_ROOT/$1"
  mkdir -p "$out"
  echo "[start] $arm GPU=$GPU R2C=$r2c layer_ref=$layer_ref"
  CUDA_VISIBLE_DEVICES="$GPU" ZC_FFT_R2C="$r2c" ZC_LAYER_FFT_REF="$layer_ref" \
    ZC_FFT_COMPILE=0 ZC_MASK_FAST=1 ZC_NO_FOLD=0 ZC_TPN_PERCH=0 ZC_RAWPAD=0 \
    ZC_TOTAL_Z_MM=20 ZC_DUMP_COMPLEX_NPZ=1 ZC_QUALITY_JSON=1 \
    OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4} PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    MASTER_ADDR=127.0.0.1 MASTER_PORT=$((32300 + GPU)) \
    python -m torch.distributed.run --nproc_per_node=1 --master_port=$((32300 + GPU)) "$CODE" \
    --variant fused --4k --layers 70 --repeat 1 --chunk 35 \
    --linear-conv 0 --pad-extra 240 --forward-lc 1 --pitch-um 3.6 \
    --aperture-sigma 4.0 --aperture-kernel 5 --aperture-spatial \
    --aperture-sigma-hi 60 --aperture-band-thresh 9 --aperture-band-dilate 20 \
    --occlusion --occlusion-norm --recon-mode softi \
    --band-limit-mode tukey --band-sigma 1.4 --band-transition 0.10 --tpn-model "$TPN" \
    --fast-pre --cache-setup --pipeline --sigma-workers 2 --warmup-once \
    --fast-mask-hi --warmup-frames 2 --image "$IMGS" --depth "$DEPS" \
    --outdir "$out" > "$out/run.log" 2>&1
  sha256sum "$CODE" > "$out/code.sha256"
}

run_arm layer_reference 0 1
run_arm complex_batched 0 0
run_arm half_spectrum 1 0
python "$PKG/scripts/summarize_bounds.py" "$OUT_ROOT" --code "$CODE" \
  > "$OUT_ROOT/summary.log"
sha256sum "$CODE" "$PKG/scripts/summarize_bounds.py" > "$OUT_ROOT/.done"
echo "[done] $OUT_ROOT/bounds_summary.json"
