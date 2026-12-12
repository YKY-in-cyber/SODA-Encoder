#!/usr/bin/env bash
# Stage 4: isolated single-A100 full-encoding timing, eight explicit DIV2K frames.
# SODA: repeat=3, warmup-frames=2; L2RM: full pass, warmup=2, timed=3, skip-eval.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=${1:?Pass a new stage4 speed output directory}
GPU=${GPU:-0}
DATA=${DATA_ROOT:?Set DATA_ROOT to the directory containing img/ and depth/}
CODE="$ROOT/code/direct_sum_fused_zcode.py"
TPN="$ROOT/code/tpn_state_dict.pt"
IDS=0001,0002,0003,0004,0005,0006,0007,0008
IMGS="$DATA/img/0001.jpeg,$DATA/img/0002.jpeg,$DATA/img/0003.jpeg,$DATA/img/0004.jpeg,$DATA/img/0005.jpeg,$DATA/img/0006.jpeg,$DATA/img/0007.jpeg,$DATA/img/0008.jpeg"
DEPS="$DATA/depth/0001_depth.png,$DATA/depth/0002_depth.png,$DATA/depth/0003_depth.png,$DATA/depth/0004_depth.png,$DATA/depth/0005_depth.png,$DATA/depth/0006_depth.png,$DATA/depth/0007_depth.png,$DATA/depth/0008_depth.png"
CONFIGS=${CONFIGS:-"1k30 1k70 4k30 4k70 1k30p36 1k70p36 1k30z30 1k30z40 r720"}
[ ! -e "$OUT" ] || { echo "Output already exists: $OUT"; exit 2; }
python - <<'PY'
import subprocess
rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
used={int(r.split(',')[0]):int(r.split(',')[1]) for r in rows if r.strip()}
assert all(v<100 for v in used.values()),used
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
assert not apps,apps
print('All GPUs idle; stage4 will use only one visible GPU and CPUs 8-23')
PY
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN="nice -n 5 taskset -c 8-23"

cfg_params() {
  case "$1" in
    1k30) H=1080; W=1920; L=30; P=8.0; Z=20; PAD=120; SH=30; TH=18; DI=10 ;;
    1k70) H=1080; W=1920; L=70; P=8.0; Z=20; PAD=120; SH=30; TH=18; DI=10 ;;
    4k30) H=2160; W=3840; L=30; P=3.6; Z=20; PAD=240; SH=22; TH=9; DI=20 ;;
    4k70) H=2160; W=3840; L=70; P=3.6; Z=20; PAD=240; SH=60; TH=9; DI=20 ;;
    1k30p36) H=1080; W=1920; L=30; P=3.6; Z=20; PAD=120; SH=30; TH=18; DI=10 ;;
    1k70p36) H=1080; W=1920; L=70; P=3.6; Z=20; PAD=120; SH=30; TH=18; DI=10 ;;
    1k30z30) H=1080; W=1920; L=30; P=3.6; Z=30; PAD=120; SH=30; TH=18; DI=10 ;;
    1k30z40) H=1080; W=1920; L=30; P=3.6; Z=40; PAD=120; SH=30; TH=18; DI=10 ;;
    r720) H=720; W=1280; L=30; P=3.6; Z=20; PAD=60; SH=34; TH=36; DI=5 ;;
    *) echo "Unknown config: $1"; return 2 ;;
  esac
}

for CFG in $CONFIGS; do
  cfg_params "$CFG"
  O="$OUT/soda_$CFG"
  mkdir -p "$O"
  echo "[$(date '+%F %T')] SODA $CFG start"
  ( export ZC_FFT_R2C=1 ZC_FFT_COMPILE=1 ZC_MASK_FAST=1 ZC_NO_FOLD=0 \
      ZC_TPN_PERCH=0 ZC_RAWPAD=0 ZC_TOTAL_Z_MM="$Z"
    $RUN python -u -m torch.distributed.run --nproc_per_node=1 --master_port=29901 \
      "$CODE" --variant fused --height "$H" --width "$W" \
      --layers "$L" --repeat 3 --linear-conv 0 --pad-extra "$PAD" --forward-lc 1 \
      --pitch-um "$P" --aperture-sigma 4.0 --aperture-kernel 5 --recon-mode softi \
      --band-limit-mode tukey --band-sigma 1.4 --band-transition 0.10 \
      --aperture-spatial --aperture-sigma-hi "$SH" --aperture-band-thresh "$TH" \
      --aperture-band-dilate "$DI" --occlusion --occlusion-norm \
      --tpn-model "$TPN" --fast-pre --cache-setup --pipeline --sigma-workers 2 \
      --warmup-once --fast-mask-hi --warmup-frames 2 \
      --image "$IMGS" --depth "$DEPS" --outdir "$O" ) > "$O/run.log" 2>&1
  echo "[$(date '+%F %T')] SODA $CFG done"
done

for CFG in $CONFIGS; do
  cfg_params "$CFG"
  O="$OUT/l2rm_$CFG"
  mkdir -p "$O"
  FOURK=""; [ "$H" = 2160 ] && FOURK="--4k"
  echo "[$(date '+%F %T')] L2RM $CFG start"
  $RUN python -u "$ROOT/l2rm_arm/run_l2rm.py" $FOURK --height "$H" --width "$W" \
    --layers "$L" --pitch-um "$P" --total-z-mm "$Z" --images "$IDS" \
    --data-root "$DATA" --outdir "$O" --gpu "$GPU" --warmup 2 --timed 3 \
    --full --skip-eval --eval-sigma-hi "$SH" --eval-band-thresh "$TH" \
    --eval-band-dilate "$DI" --eval-kernel 5 > "$O/run.log" 2>&1
  echo "[$(date '+%F %T')] L2RM $CFG done"
done

python - "$OUT" $CONFIGS <<'PY'
import csv,json,math,re,sys
from pathlib import Path
out=Path(sys.argv[1]); configs=sys.argv[2:]
summary={'protocol':'single A100; CPUs 8-23; full encoding; evaluation excluded from timed region',
         'images':[f'{i:04d}' for i in range(1,9)],
         'soda':'repeat=3, warmup-once, warmup-frames=2',
         'l2rm':'full=True, warmup=2, timed=3, skip_eval=True',
         'fps_definition':'reciprocal of arithmetic mean colour-frame latency',
         'speedup_definition':'mean L2RM latency / mean SODA latency','configs':{}}
rows=[]
for cfg in configs:
 s=out/f'soda_{cfg}'/'average_summary.txt'
 text=s.read_text(encoding='utf-8',errors='replace')
 first=text.splitlines()[0]
 m=re.search(r'images=(\d+)',first)
 assert m and int(m.group(1))==8,(cfg,first)
 m=re.search(r'AVERAGE: FPS_enc\(sigma\+pre\+back\+tpn\)=([0-9.]+)',text)
 assert m,(cfg,'missing SODA average')
 sfps=float(m.group(1)); sms=1000/sfps
 l=out/f'l2rm_{cfg}'/'summary_l2rm_arm.json'
 d=json.loads(l.read_text(encoding='utf-8'))
 ids=[k for k in d if not k.startswith('_')]
 assert len(ids)==8,(cfg,len(ids))
 p=d['_protocol']
 assert p['full'] is True and p['warmup']==2 and p['timed']==3 and p['skip_eval'] is True,(cfg,p)
 times=[float(d[k]['t']) for k in ids]
 assert all(math.isfinite(t) and t>0 for t in times),(cfg,times)
 lms=1000*sum(times)/len(times); lfps=1000/lms
 item={'n':8,'soda_ms':sms,'soda_fps':sfps,'l2rm_ms':lms,'l2rm_fps':lfps,'speedup':lms/sms}
 summary['configs'][cfg]=item
 rows.append({'config':cfg,**item})
(out/'speed_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
with (out/'speed_summary.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(summary,ensure_ascii=False,indent=2))
PY
sha256sum "$CODE" "$ROOT/l2rm_arm/run_l2rm.py" "$ROOT/l2rm_arm/common_eval.py" \
  "$ROOT/scripts/run_stage4_speed.sh" > "$OUT/.done"
echo "STAGE4_SPEED_DONE $OUT/speed_summary.json"
