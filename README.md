# SODA-Encoder

SODA-Encoder implements soft-aperture and occlusion-aware direct-sum encoding for multi-layer phase-only holography. The package includes the SODA inference pipeline, a controlled L2RM baseline, an RGB-D example, and the scripts used for the quality, ablation, equivalence, and timing experiments.

## Main components

- Frequency-domain direct summation: N real-input forward FFTs and one full-frame inverse transform.
- Half-spectrum synthesis with mirror-conjugate transfer packs.
- Spatial soft-aperture apodization and occlusion-aware normalized weighting.
- Computational-grid padding and batched depth-layer processing.
- Phase-only encoding with the bundled third-party TPN checkpoint.
- Native self-consistent L2RM encoding and evaluation.

## Repository layout

```text
SODA-Encoder/
├── predict.py                    Single-image SODA inference (documented quick start)
├── verify_holo.py                Hologram-convention checker (SLM vs simulation)
├── requirements.txt
├── MANIFEST.sha256               SHA256 of every shipped file
├── .gitattributes                Pins byte-fidelity so the manifest survives a clone
├── THIRD_PARTY_NOTICES.md
├── code/                         SODA pipeline + bundled TPN checkpoint
├── l2rm_arm/                     Controlled L2RM baseline (native self-consistent eval)
├── eval/                         RGB-D example, FFT correctness checks, micro-benchmarks
├── scripts/                      Quality, ablation, equivalence, and timing entry points
└── docs/                         Evaluation protocol and output conventions
```

## Environment

A CUDA-capable GPU is required; there is no CPU fallback for the pipeline. The reference environment used for the reported A100 experiments, and for the verification record in this document, is:

| Component | Version |
|---|---|
| Python | 3.10.15 |
| PyTorch | 2.5.1+cu121 |
| numpy | 2.2.6 |
| opencv-python | 4.13.0 |
| scikit-image | 0.25.2 |
| scipy | 1.15.3 |
| matplotlib | 3.10.9 |
| tqdm | 4.68.1 |

Other compatible PyTorch/CUDA environments may be used, but timing results depend on the hardware and software stack. `nvcc` is **not** required for the main pipeline; it is only needed to rebuild the optional CUDA load-callback extension described under *Correctness checks and micro-benchmarks*.

Install the Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install a PyTorch build compatible with the local CUDA driver first, e.g.:
#   pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The shell reproduction scripts require Bash. `scripts/run_stage4_speed.sh` additionally uses Linux `taskset` and `nvidia-smi`.

## Integrity check

`MANIFEST.sha256` lists all 38 shipped files (it does not list itself). Verify the package on Linux or macOS with:

```bash
sha256sum -c MANIFEST.sha256
```

Every line should report `OK`. All text files use Unix (LF) line endings, and `.gitattributes` pins `* -text`, so a git clone on any platform yields byte-identical files and the manifest keeps verifying. Re-normalise the manifest if it is edited with a Windows editor.

## Quick start

Run the bundled 4K RGB-D example at the lower-cost 720p, 30-layer working point:

```bash
python predict.py --preset 720p --layers 30 --gpu 0 --outdir outputs/example
```

The default preset is 4K and requires substantially more GPU memory:

```bash
python predict.py --preset 4k --layers 30 --gpu 0 --outdir outputs/example_4k
```

Other examples:

```bash
python predict.py --preset 1k --layers 70 --total-z-mm 20 --gpu 0
python predict.py --image /path/to/image.png --depth /path/to/depth.png \
  --preset 4k --layers 70 --gpu 0 --outdir outputs/custom
```

Outputs are written under `OUTDIR/<image-stem>/`.

If several `predict.py` instances run at the same time on one machine, give each a distinct rendezvous port, otherwise the second instance aborts with `EADDRINUSE`:

```bash
python predict.py --preset 720p --layers 30 --gpu 0 --master-port 30340
```

### Output convention

| Files | Meaning |
|---|---|
| `phase_b.png`, `phase_g.png`, `phase_r.png` | Phase-only holograms for SLM loading (raw encoder output, carrier grating **not** removed) |
| `phase_sim_b.png`, `phase_sim_g.png`, `phase_sim_r.png` | Phase holograms for numerical evaluation only (carrier grating removed) |
| `holo_rgb16.png` | 16-bit three-channel SLM-phase archive |
| `phase_senior_*.png` | Auxiliary debug view: min-max stretched raw encoder output (no 2π wrap, no mean removal); **not** an SLM or evaluation file |
| `recon_mgpu_w1_lc0_rgb.png` | Numerical reconstruction of the simulation-convention phase |
| `summary.txt` | Numerical metrics and runtime summary |
| `README_holo_convention.txt` | Copy of the output-convention note for this run |

The two phase conventions must not be interchanged: `phase_*.png` is what an SLM can load, while all reported PSNR/SSIM values are computed from the `phase_sim_*.png` convention. Check a produced set with:

```bash
python verify_holo.py outputs/example/bbb/phase_b.png \
  outputs/example/bbb/phase_g.png outputs/example/bbb/phase_r.png
```

`verify_holo.py` prints `SLM-OK`, `SIM-ONLY`, or `UNKNOWN` per file and exits non-zero unless every input is `SLM-OK`. `predict.py` runs it automatically on every invocation.

## External RGB-D data

The bundled example is sufficient for single-image inference. The complete DIV2K images and generated depth maps are not duplicated in this repository. The batch scripts expect file names built from a zero-padded four-digit id:

```text
IMG_DIR/0001.jpeg
IMG_DIR/0002.jpeg
...
DEPTH_DIR/0001_depth.png
DEPTH_DIR/0002_depth.png
...
```

or a common data root for the L2RM baseline and the timing script:

```text
DATA_ROOT/img/0001.jpeg
DATA_ROOT/depth/0001_depth.png
```

`scripts/run_ablation.sh`, `scripts/run_bounds_quality.sh`, and `scripts/run_soda_quality.sh` take `IMG_DIR` + `DEPTH_DIR` and select the first `NFRAMES` ids. `scripts/run_l2rm_quality.sh` takes `DATA_ROOT` and selects ids through `NFRAMES` (or an explicit `IDS` list). `scripts/run_stage4_speed.sh` is the exception: it hard-codes the eight ids `0001`–`0008`, so a `DATA_ROOT` containing at least those eight frames is required.

To reproduce the single-image checks in this document with only the bundled example, copy `eval/bbb.jpeg` to `IMG_DIR/0001.jpeg` and `eval/bbb_depth.png` to `DEPTH_DIR/0001_depth.png`.

## Reproduction entry points

Frozen SODA quality (complete-reference evaluation profile):

```bash
CFG=1k30 GPU=0 OUT=/path/to/new/sodaq NFRAMES=8 \
IMG_DIR=/path/to/img DEPTH_DIR=/path/to/depth \
bash scripts/run_soda_quality.sh
```

SODA single-factor quality ablation:

```bash
IMG_DIR=/path/to/img DEPTH_DIR=/path/to/depth \
OUT_ROOT=/path/to/new/ablation NFRAMES=8 GPULIST=0 \
bash scripts/run_ablation.sh
```

Native self-consistent L2RM quality evaluation:

```bash
DATA_ROOT=/path/to/data OUT_ROOT=/path/to/new/l2rm \
NFRAMES=8 GPULIST=0 CONFIGS="1k30 4k30" \
bash scripts/run_l2rm_quality.sh
```

Paired equivalence bounds for layer batching and half-spectrum synthesis:

```bash
IMG_DIR=/path/to/img DEPTH_DIR=/path/to/depth \
OUT_ROOT=/path/to/new/bounds NFRAMES=8 GPU=0 \
bash scripts/run_bounds_quality.sh
```

The equivalence script writes complex field archives and therefore requires substantial disk space. The isolated timing script should be run only on an otherwise idle GPU:

```bash
DATA_ROOT=/path/to/data GPU=0 bash scripts/run_stage4_speed.sh /path/to/new/timing
```

Do not compare timing results obtained while unrelated jobs share the GPU or CPU workers. `run_stage4_speed.sh` asserts that every GPU is idle before it starts.

Helper scripts that read the output roots produced above:

```bash
# frozen SODA quality table; merges the quality and ablation roots
python scripts/summarize_stage2_quality.py \
  --quality-root /path/to/sodaq --ablation-root /path/to/ablation \
  --sources label=/path/to/root [--sources ...] --out /path/to/new/summary.json

# paired per-image comparison between two method roots (delta = test - reference)
python scripts/paired_quality.py --reference /path/to/rootA --test /path/to/rootB \
  --out /path/to/new/paired.json

# paired layer-batching / half-spectrum bounds; run through run_bounds_quality.sh,
# or directly against its OUT_ROOT
python scripts/summarize_bounds.py /path/to/bounds --code code/direct_sum_fused_zcode.py
```

Two further scripts belong to the 2×2 factor campaign and assume its fixed layout rather than the roots above:

- `scripts/summarize_factor.py <root> <new-out-dir>` expects `<CONFIG>_<ARM>/<id>/quality.json` for configs `1k30 1k70 4k30 4k70`, arms `s0_b075 s0_full s1_b075 s1_full`, and ids `0001`–`0008`.
- `scripts/factor_direct_sum.py` is a thin wrapper that re-points the encoding optics band scale and then forwards all arguments to `code/direct_sum_fused_zcode.py`. It refuses to run unless `ZC_FACTOR_PROTOCOL=frozen_forward_q_v1`, `--linear-conv 0`, and `--forward-lc 1` are all supplied.

## Correctness checks and micro-benchmarks

`eval/` contains standalone GPU programs. They need no external data and can be run before any batch job.

```bash
python eval/fft_r2c_check.py     # half-spectrum (rfft2) path vs complex reference
python eval/fft_bench.py         # 4K per-stage backward-FFT timing
python eval/mask_bench.py        # 4K depth-mask / occlusion / norm timing
```

- `fft_r2c_check.py` asserts that the half-spectrum reconstruction matches the complex reference at three grid sizes; the relative difference is expected to be at round-off level (≈4e-7 on the reference machine).
- `fft_bench.py` and `mask_bench.py` are timing studies, not pass/fail tests. They allocate multi-GB tensors at the 4K shapes and are meant for a single idle GPU.
- `fft_cb_check.py` exercises a cuFFT load-callback variant. **The prebuilt `libsoda_fft_cb.so` is intentionally not bundled** (it was 0.80× slower than the torch path at the production shape, so it is a negative result, not part of the method). Without the shared object the check stops with `OSError: .../libsoda_fft_cb.so: cannot open shared object file`, which is expected. It can be rebuilt with the command recorded in the `code/soda_fft_cb.py` module docstring.

## Evaluation protocols

The evaluation protocols are intentionally different between the controlled methods:

- SODA and its mechanism ablations use the frozen complete-SODA reference evaluation.
- L2RM uses its own native hard-mask, occlusion, and normalization coefficients for both encoding and evaluation. It does not use the frozen SODA coefficients.

Results are tagged accordingly: `quality.json` records `frozen_eval: soda_frozen_q_v1`, while the L2RM summary records `evaluation_protocol: native_self_consistent_v1` and `uses_soda_frozen_q: false`. See `docs/EVALUATION_PROTOCOL.md` for details.

## Verification record

The package was unpacked from the distributed archive and exercised end to end on a single NVIDIA A100 80GB PCIe card in the reference software environment above. These are small-sample smoke checks that confirm the entry points run and produce self-consistent output; they are not the paper's full experiment grid.

| Command | Result |
|---|---|
| `sha256sum -c MANIFEST.sha256` | 37/37 OK |
| `python -m py_compile` on all `.py` files; `bash -n` on all `.sh` files | clean |
| `predict.py --preset 720p --layers 30` | OK, avg PSNR 24.47 / SSIM 0.801, `verify_holo.py` reports SLM-OK for all three channels |
| `predict.py --preset 1k --layers 70` | OK, avg PSNR 31.30 / SSIM 0.934, SLM-OK |
| `predict.py --preset 4k --layers 30` (default preset) | OK, avg PSNR 30.50 / SSIM 0.914, SLM-OK, all documented output files written |
| `eval/fft_r2c_check.py` | OK, relative error 3.5e-7 … 4.4e-7 across the three grids |
| `eval/fft_bench.py` | OK, per-frame backward 760 ms (complex) vs 589 ms (half-spectrum) at 4K |
| `eval/mask_bench.py` | OK, full mask+occlusion+norm chain 118 ms at 4K/70 layers |
| `eval/fft_cb_check.py` | Expected stop: `libsoda_fft_cb.so` not bundled (documented above) |
| `scripts/run_soda_quality.sh` (CFG=1k30, NFRAMES=1) | OK, PSNR 31.2135 / SSIM 0.93338, frozen-eval record validated |
| `scripts/run_ablation.sh` (1k30, `full`) | OK, identical PSNR/SSIM to `run_soda_quality.sh`, as expected for the reference arm |
| `scripts/run_l2rm_quality.sh` (CFG=1k30, NFRAMES=1) | OK, PSNR 30.85 / SSIM 0.920, `native_self_consistent_v1` record validated |
| `scripts/run_bounds_quality.sh` (NFRAMES=1, 4K/70 layers) | OK: layer-batching arm is bit-exact against the layer reference (ΔPSNR = 0.0, field relative error 0.0); half-spectrum arm differs by mean abs ΔPSNR 5.7e-7 and field relative error 3.7e-7, i.e. round-off |
| `scripts/run_stage4_speed.sh` (CONFIGS=r720, 8 frames) | OK: `speed_summary.json` and `.csv` produced; 15.6 ms/frame SODA vs 532.1 ms/frame L2RM at 720p on this card |

Absolute metric values depend on the input image and on the working point, so the PSNR/SSIM numbers above are only meaningful as a self-consistency check of this machine against itself.

## Third-party components

The TPN architecture and checkpoint are third-party components identified in `THIRD_PARTY_NOTICES.md`. No new license is asserted for those components. The example depth map can be regenerated with Depth Anything V2, but that model is not included.

## Scope and limitations

This is an anonymous peer-review source package. Historical backups, large reconstruction sets, internal experiment logs, cached complex fields, and unrelated development files are excluded. No internal server paths or credentials are required.

Known limitations:

- A CUDA GPU is mandatory; `predict.py` and all batch scripts abort without one.
- `run_stage4_speed.sh` requires exactly the eight ids `0001`–`0008` and an otherwise idle machine (it asserts idle GPUs and pins CPU cores 8–23 with `taskset`).
- Peak memory grows with resolution and layer count; the 4K presets need a large-memory card.
- Code comments and some log strings are in Chinese; the CLI, documentation, and output field names are in English.
- The per-image adaptive-aperture options of `code/direct_sum_fused_zcode.py` (`--aperture-sigma auto` / `cnn`, which need `adaptive_sigma_selector`, `cnn_sigma_predictor`, or `sigma_coarse` plus checkpoints under `checkpoints/`) are **not usable in this package**: those predictors and checkpoints are not bundled. The code detects the missing checkpoint, prints a warning, and falls back to the fixed default sigma, so no run crashes. All documented entry points use a fixed sigma.
