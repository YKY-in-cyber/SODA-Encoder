# Evaluation protocols

## SODA

SODA encoding uses the complete soft-mask, occlusion-aware, and per-pixel normalized weights. The forward numerical evaluation uses the complete SODA reference configuration on a computational grid twice the original height and width.

For a single-factor quality ablation, only the selected encoding mechanism is disabled. The remaining pipeline and the complete SODA reference evaluation are kept frozen so that the comparison isolates the effect of that mechanism.

## Controlled L2RM baseline

The L2RM baseline preserves native layer-by-layer replacement, binary masks, a hard band-limiting window, and full linear convolution on a doubled computational grid. Encoding and evaluation reuse the same native trainer and its own hard-mask, occlusion, and normalization coefficients.

L2RM does not use the frozen SODA coefficients. Its evaluation protocol is recorded as `native_self_consistent_v1` in the output metadata.

## Timing

Timing comparisons use matched warm-up and measurement regions. Evaluation-only operations are excluded from the encoding-timed region. For reliable wall-clock measurements, use an otherwise idle GPU and avoid CPU contention from concurrent jobs.

## Phase conventions

`phase_{b,g,r}.png` files are for SLM loading. `phase_sim_{b,g,r}.png` files are for numerical evaluation only. Numerical metrics reported by the pipeline use the simulation convention.
