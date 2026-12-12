#!/bin/bash
# Frozen-evaluation SODA quality ablation.  No existing result is overwritten.
# Example (after plan approval):
#   OUT_ROOT=/path/to/new/ablation NFRAMES=8 GPULIST=0,1,2,3 bash scripts/run_ablation.sh
set -uo pipefail
PKG=${PKG:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
IMG_DIR=${IMG_DIR:?Set IMG_DIR to the directory containing 0001.jpeg, ...}
DEPTH_DIR=${DEPTH_DIR:?Set DEPTH_DIR to the directory containing 0001_depth.png, ...}
OUT_ROOT=${OUT_ROOT:?Set OUT_ROOT to a new output directory}
NFRAMES=${NFRAMES:-8}
GPULIST=${GPULIST:-0,1,2,3}
CONFIGS=${CONFIGS:-"1k30 1k70 4k30 4k70"}
ARMS=${ARMS:-"full no_spatial no_occlusion"}
CODE="$PKG/code/direct_sum_fused_zcode.py"
TPN="$PKG/code/tpn_state_dict.pt"
mkdir -p "$OUT_ROOT"
[ -f "$CODE" ] && [ -f "$TPN" ] || { echo "Missing SODA code or TPN checkpoint"; exit 2; }

IMGS=""; DEPTHS=""
for i in $(seq 1 "$NFRAMES"); do
  id=$(printf "%04d" "$i")
  IMGS="$IMGS,$IMG_DIR/${id}.jpeg"
  DEPTHS="$DEPTHS,$DEPTH_DIR/${id}_depth.png"
done
IMGS=${IMGS#,}; DEPTHS=${DEPTHS#,}

cfg_params() {
  case "$1" in
    1k30) LAYERS=30; CHUNK=35; H=1080; W=1920; PITCH=8.0; PAD=120; SH=30; TH=18; DI=10 ;;
    1k70) LAYERS=70; CHUNK=70; H=1080; W=1920; PITCH=8.0; PAD=120; SH=30; TH=18; DI=10 ;;
    4k30) LAYERS=30; CHUNK=30; H=2160; W=3840; PITCH=3.6; PAD=240; SH=22; TH=9; DI=20 ;;
    4k70) LAYERS=70; CHUNK=35; H=2160; W=3840; PITCH=3.6; PAD=240; SH=60; TH=9; DI=20 ;;
    *) echo "Unknown config: $1"; return 2 ;;
  esac
}

run_cfg() {
  local gpu=$1 cfg=$2 arm out sp oc
  cfg_params "$cfg" || return 2
  for arm in $ARMS; do
    out="$OUT_ROOT/${cfg}_${arm}"
    if [ -e "$out" ]; then
      if [ -f "$out/.done" ]; then
        echo "[skip] $cfg/$arm already complete"
        continue
      fi
      echo "[error] incomplete output exists: $out; choose a new OUT_ROOT"
      return 3
    fi
    mkdir -p "$out"
    sp="--aperture-mode gaussian --aperture-spatial"
    oc="--occlusion --occlusion-norm"
    [ "$arm" = no_spatial ] && sp="--aperture-mode none"
    [ "$arm" = no_occlusion ] && oc=""
    echo "[start] $cfg/$arm GPU=$gpu"
    if ! CUDA_VISIBLE_DEVICES="$gpu" ZC_FFT_R2C=1 ZC_FFT_COMPILE=1 ZC_MASK_FAST=1 \
      ZC_NO_FOLD=0 ZC_TPN_PERCH=0 ZC_RAWPAD=0 ZC_TOTAL_Z_MM=20 ZC_QUALITY_JSON=1 \
      OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      PYTHONPATH="$PKG/code" MASTER_ADDR=127.0.0.1 MASTER_PORT=$((32200 + gpu)) \
      python -m torch.distributed.run --nproc_per_node=1 --master_port=$((32200 + gpu)) \
      "$CODE" --variant fused --height "$H" --width "$W" --layers "$LAYERS" \
      --repeat 1 --chunk "$CHUNK" --linear-conv 0 --pad-extra "$PAD" --forward-lc 1 \
      --pitch-um "$PITCH" --aperture-sigma 4.0 --aperture-kernel 5 \
      --aperture-sigma-hi "$SH" --aperture-band-thresh "$TH" --aperture-band-dilate "$DI" \
      $sp $oc --recon-mode softi --band-limit-mode tukey --band-sigma 1.4 --band-transition 0.10 \
      --tpn-model "$TPN" --fast-pre --cache-setup --pipeline --sigma-workers 2 \
      --warmup-once --fast-mask-hi --warmup-frames 2 \
      --image "$IMGS" --depth "$DEPTHS" --outdir "$out" > "$out/run.log" 2>&1; then
      echo "[failed] $cfg/$arm; see $out/run.log"
      return 4
    fi
    if ! python - "$out" "$NFRAMES" "$SH" "$TH" "$DI" <<'PY'
import glob, json, math, os, sys
out, expected = sys.argv[1], int(sys.argv[2])
sh, th, di = float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
paths = sorted(glob.glob(os.path.join(out, "0*", "quality.json")))
if len(paths) != expected:
    raise SystemExit(f"expected {expected} quality records, found {len(paths)}")
for path in paths:
    with open(path, encoding="utf-8") as f:
        q = json.load(f)
    assert q["frozen_eval"] == "soda_frozen_q_v1"
    assert q["sigma_s"] == 4.0 and q["aperture_kernel"] == 5
    assert q["sigma_hi"] == sh and q["band_thresh"] == th and q["band_dilate"] == di
    assert math.isfinite(q["psnr"]) and math.isfinite(q["ssim"])
PY
    then
      return 5
    fi
    sha256sum "$CODE" > "$out/.done"
    echo "[done] $cfg/$arm"
  done
}

status=0
i=0
pids=()
for cfg in $CONFIGS; do
  gpu=$(echo "$GPULIST" | cut -d, -f$((i + 1)))
  if [ -z "$gpu" ]; then
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    pids=(); i=0
    gpu=$(echo "$GPULIST" | cut -d, -f1)
  fi
  run_cfg "$gpu" "$cfg" & pids+=("$!")
  i=$((i + 1))
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
