#!/bin/bash
# L2RM quality with native self-consistent hard-mask evaluation.
# Example:
#   DATA_ROOT=/path/to/data OUT_ROOT=/path/to/new/l2rm CONFIGS="1k30 1k70 4k30 4k70" \
#     NFRAMES=900 GPULIST=0,1,2,3 bash scripts/run_l2rm_quality.sh
set -uo pipefail
PKG=${PKG:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
DATA_ROOT=${DATA_ROOT:?Set DATA_ROOT containing img/ and depth/}
OUT_ROOT=${OUT_ROOT:?Set OUT_ROOT to a new output directory}
NFRAMES=${NFRAMES:-900}
GPULIST=${GPULIST:-0,1,2,3}
THREADS=${THREADS:-4}
CONFIGS=${CONFIGS:-"1k30 1k70 4k30 4k70"}
IDS=${IDS:-}
mkdir -p "$OUT_ROOT"
if [ -z "$IDS" ]; then
  IDS=$(for i in $(seq 1 "$NFRAMES"); do printf "%04d," "$i"; done | sed 's/,$//')
fi

cfg_params() {
  case "$1" in
    1k30) H=1080; W=1920; L=30; P=8.0; Z=20 ;;
    1k50) H=1080; W=1920; L=50; P=8.0; Z=20 ;;
    1k70) H=1080; W=1920; L=70; P=8.0; Z=20 ;;
    1k100) H=1080; W=1920; L=100; P=8.0; Z=20 ;;
    1k140) H=1080; W=1920; L=140; P=8.0; Z=20 ;;
    1k30z10) H=1080; W=1920; L=30; P=8.0; Z=10 ;;
    1k30z30) H=1080; W=1920; L=30; P=3.6; Z=30 ;;
    1k30z40) H=1080; W=1920; L=30; P=3.6; Z=40 ;;
    1k30p36) H=1080; W=1920; L=30; P=3.6; Z=20 ;;
    1k70p36) H=1080; W=1920; L=70; P=3.6; Z=20 ;;
    r720) H=720; W=1280; L=30; P=3.6; Z=20 ;;
    r1440) H=1440; W=2560; L=30; P=3.6; Z=20 ;;
    4k30) H=2160; W=3840; L=30; P=3.6; Z=20 ;;
    4k70) H=2160; W=3840; L=70; P=3.6; Z=20 ;;
    *) echo "Unknown config: $1"; return 2 ;;
  esac
}

run_cfg() {
  local gpu=$1 cfg=$2 out fourk
  cfg_params "$cfg" || return 2
  out="$OUT_ROOT/$cfg"
  if [ -e "$out" ]; then
    if [ -f "$out/.done" ]; then echo "[skip] $cfg"; return 0; fi
    echo "[error] incomplete output exists: $out; choose a new OUT_ROOT"
    return 3
  fi
  mkdir -p "$out"
  fourk=""; [ "$H" = 2160 ] && fourk="--4k"
  echo "[start] $cfg GPU=$gpu n=$(awk -F, '{print NF}' <<< "$IDS")"
  # CUDA_VISIBLE_DEVICES performs physical-device selection; inside the process
  # the sole visible device is always cuda:0.
  if ! CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python -u "$PKG/l2rm_arm/run_l2rm.py" $fourk --height "$H" --width "$W" \
    --layers "$L" --pitch-um "$P" --total-z-mm "$Z" --images "$IDS" \
    --data-root "$DATA_ROOT" --outdir "$out" --gpu 0 --warmup 2 --timed 3 \
    > "$out/run.log" 2>&1; then
    echo "[failed] $cfg; see $out/run.log"
    return 4
  fi
  if ! python - "$out" <<'PY'
import json, os, sys
out = sys.argv[1]
with open(os.path.join(out, "summary_l2rm_arm.json"), encoding="utf-8") as f:
    d = json.load(f)
p = d.get("_protocol", {})
assert p.get("evaluation_protocol") == "native_self_consistent_v1"
assert p.get("evaluation_reuses_encoding_trainer") is True
assert p.get("uses_soda_frozen_q") is False
assert p.get("aperture_mode") == "none"
assert p.get("encoding_band_limit") == "hard"
assert p.get("occlusion") and p.get("occlusion_norm")
ids = [k for k in d if not k.startswith("_")]
assert ids and all(k in d["_protocol"]["images"].split(",") for k in ids)
print(f"validated {len(ids)} native-self-consistent records")
PY
  then
    return 5
  fi
  sha256sum "$PKG/l2rm_arm/run_l2rm.py" "$PKG/l2rm_arm/common_eval.py" \
    "$PKG/code/direct_sum_fused_zcode.py" > "$out/.done"
  echo "[done] $cfg"
}

status=0
i=0
pids=()
for cfg in $CONFIGS; do
  gpu=$(echo "$GPULIST" | cut -s -d, -f$((i + 1)))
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
