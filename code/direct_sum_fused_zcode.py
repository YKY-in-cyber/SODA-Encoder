#!/usr/bin/env python3
"""Multi-GPU direct_sum_fused (paper §3.5).

Round-robin assign the N depth layers across M GPUs; each rank computes a
LOCAL frequency-domain partial sum with a BATCHED FFT over its layers; one
all_reduce(SUM) merges the partial sums; every rank then runs a single IFFT.

  u_slm = IFFT( all_reduce( Σ_{i in my_layers} H_i · FFT(soft_i ⊙ U) ) )

Launch (4xA100 80GB):
  CUDA_VISIBLE_DEVICES=0,1,2,3 \
  python -m torch.distributed.run --nproc_per_node=4 --master_port=29555 \
    code/direct_sum_fused_zcode.py --layers 70 --4k --repeat 3 \
    --image eval/bbb.jpeg --depth eval/bbb_depth.png \
    --outdir outputs/multi_gpu

CPU single-process verification (no CUDA):
  MASTER_ADDR=127.0.0.1 MASTER_PORT=29556 python code/direct_sum_fused_zcode.py \
    --backend gloo --layers 4 --4k --repeat 1 --verify \
    --outdir outputs/cpu_smoke
"""

import argparse
import concurrent.futures
import math
import os
import sys
import time

NO_RECON = os.environ.get("ZC_NO_RECON", "0") == "1"
# fold900_check A/B toggle: default = production checkerboard fold in H;
# ZC_NO_FOLD=1 = pre-fold reference arm (runtime ifftshift before each FFT).
_ZC_FOLD = os.environ.get("ZC_NO_FOLD", "0") != "1"
# fusion-A/B toggle: ZC_RAW_PACKS=1 makes the `raw` variant run its per-layer
# FFT->H->IFFT chain on the SAME padded grid, masks and prebuilt transfer packs
# as the fused path, isolating the synthesis structure alone.  Default off keeps
# the legacy raw behaviour (unpadded prop_asm grid) untouched.
_ZC_RAW_PACKS = os.environ.get("ZC_RAW_PACKS", "0") == "1"
# ZC_FFT_R2C=1: real-input half-spectrum FFT path (2026-10-13 cuFFT optimisation).
# The synthesis input field is REAL (image amplitude; the constant init phase is
# a global scalar and per-layer random phases are per-layer scalars, both folded
# onto the SPECTRUM), so its FFT is conjugate-symmetric under the point
# reflection X(-kx,-ky) = conj(X(kx,ky)).  rfft2 then costs ~40% of the complex
# fftn, and the missing negative-frequency half of the layer sum
#   S(r, c>pw/2) = sum_k lp_k * H_k(r, c) * conj(X_k(PR(r), pw-c)),
#   PR(r) = (ph-r) % ph,
# is accumulated on the SAME half grid with a precomputed mirrored-conjugate
# pack Hb(r, m) = conj(H(PR(r), pw-m)) and read out as conj(Sn[PR]).flip().
# All FFT norms are dropped: backward/backward round-trips to the identity
# exactly like ortho/ortho, so u_slm keeps its scale.  Verified rel(u) ~4e-7 vs
# the complex path (eval/fft_r2c_check.py); default off keeps the archive's
# bit-exact complex path.
_ZC_R2C = os.environ.get("ZC_FFT_R2C", "0") == "1"
# Acceptance-only A/B: execute each layer's forward FFT separately, then use the
# same frequency-domain multiplication/reduction and one final IFFT.  Unlike
# --variant raw / ZC_RAWPAD, this isolates layer batching without removing fusion.
_ZC_LAYER_FFT_REF = os.environ.get("ZC_LAYER_FFT_REF", "0") == "1"
# ZC_BAND_GPU=1: compute the spatial sigma band (depth gradient + cross
# dilation + gaussian smear) entirely on GPU from the already-uploaded
# depth uint8, keeping the band tensor on GPU (skips CPU cv2 tail + H2D).
_ZC_BAND_GPU = os.environ.get("ZC_BAND_GPU", "0") == "1"
_ZC_TPN_PERCH = os.environ.get("ZC_TPN_PERCH", "0") == "1"  # timing-only: per-channel TPN calls, identical math
_PR_ROW_CACHE = {}


def _pr_rows(ph, device):
    """Row permutation PR(r) = (ph-r) % ph of the point-reflection conjugate
    symmetry of a real 2-D spectrum (rows 0 and ph/2 are self-conjugate)."""
    key = (ph, str(device))
    if key not in _PR_ROW_CACHE:
        _PR_ROW_CACHE[key] = (ph - torch.arange(ph, device=device)) % ph
    return _PR_ROW_CACHE[key]

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# Import the bundled modules from this directory first. SSA_HOME can
# optionally point to a compatible external module directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_REPO_SSA = os.environ.get("SSA_HOME", _HERE)
if _REPO_SSA not in sys.path and os.path.isdir(_REPO_SSA):
    sys.path.insert(1, _REPO_SSA)

from Optics import Optics
from Trainer import Trainer
from hyperparams import Hyperparams
from checkpoint_utils import load_phase_model
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# Optional adaptive soft-aperture selector (per-image sigma). Imported lazily
# because it pulls in OpenCV-heavy feature extraction that is only needed when
# --aperture-sigma auto is used.
_sigma_selector_fn = None
_sigma_selector_fail = False


def _load_sigma_selector():
    """Load the adaptive sigma selector ONCE (CPU). Returns predict_fn or None."""
    global _sigma_selector_fn, _sigma_selector_fail
    if _sigma_selector_fn is not None or _sigma_selector_fail:
        return _sigma_selector_fn
    try:
        from adaptive_sigma_selector import predict_resaware as _as_predict
        _sigma_selector_fn = _as_predict
    except Exception as exc:  # pragma: no cover - prevented by cmdline guard
        print(f"[WARN] adaptive sigma selector unavailable: {exc}", file=sys.stderr)
        _sigma_selector_fail = True
    return _sigma_selector_fn


def _resolve_sigma(img_p, dep_p, args, override, Hh, Ww, layers):
    """σ 决策结果：优先用流水线预取(override)；否则退回首图内同步决策。
    分辨率感知选择器需要 H/W/层数 作为额外特征。"""
    if override is not None:
        return float(override)
    if args.aperture_sigma in ("auto", "cnn"):
        try:
            if args.aperture_sigma == "cnn":
                _zc = os.path.dirname(os.path.abspath(__file__))
                if _zc in sys.path:
                    sys.path.remove(_zc)
                sys.path.insert(0, _zc)
                if getattr(args, "sigma_coarse", False):
                    # ZCODE: coarse 3-class spectral classifier (~ms); the
                    # class representatives were fitted to maximise label-table
                    # PSNR over all 900 DIV2K images.
                    from sigma_coarse import predict as _cp
                    return float(_cp(img_p, dep_p)["sigma"])
                # ZCODE: optimised CNN copy from this directory (bit-identical,
                # vectorised depth quantisation + single decode per frame).
                from cnn_sigma_predictor import predict as _p
                return float(_p(img_p, dep_p, ckpt=args.cnn_sigma_ckpt,
                                freq_size=int(args.cnn_freq_size))["sigma"])
            if getattr(args, "sigma_fast", False):
                _zc = os.path.dirname(os.path.abspath(__file__))
                if _zc in sys.path:
                    sys.path.remove(_zc)
                sys.path.insert(0, _zc)
                from adaptive_sigma_selector import predict_resaware_threads as _pft
                return float(_pft(img_p, dep_p, args.sigma_selector, Hh, Ww, layers)["sigma"])
            fn = _load_sigma_selector()
            if fn is not None:
                return float(fn(img_p, dep_p, args.sigma_selector, Hh, Ww, layers)["sigma"])
        except Exception as exc:
            print(f"[WARN] sigma prediction failed for {img_p}: {exc} -> fallback "
                  f"{args.aperture_sigma_default}", file=sys.stderr)
        return float(args.aperture_sigma_default)
    return float(args.aperture_sigma)


# auto 模式下 σ 决策的预取窗口大小（张）。GPU 重建远慢于 CPU 决策，
# 提前 4 张足够隐藏全部决策延迟，又不至于让后台进程积压太多。
SIGMA_PREFETCH = 4


def _sigma_predict_proc(img_p, dep_p, model_path, default_sigma, kind,
                        Hh, Ww, layers, fast=False, cnn_freq_size=256,
                        coarse=False):
    """独立进程内做一张图的 σ 决策。fork 继承主进程已 import 的 cv2/numpy，
    只在 CPU 上工作（不触碰 CUDA）；失败回退默认 σ。
    kind: 'ridge'(自适应分辨率感知选择器) 或 'cnn'(cnn_sigma_v2_full.pt)。"""
    _t0 = time.perf_counter()
    try:
        if kind == "cnn":
            _zc = os.path.dirname(os.path.abspath(__file__))
            if _zc in sys.path:
                sys.path.remove(_zc)
            sys.path.insert(0, _zc)
            if coarse:
                from sigma_coarse import predict as _cp
                sig = float(_cp(img_p, dep_p)["sigma"])
            else:
                from cnn_sigma_predictor import predict as _cnn_predict
                sig = float(_cnn_predict(img_p, dep_p, ckpt=model_path,
                                         freq_size=int(cnn_freq_size))["sigma"])
        elif fast:
            # ZCODE: shared-decode + thread-parallel selector.  Import the
            # Zcode copies explicitly — sys.path[0] is the SSA repo, which must
            # keep winning for every other module.
            _zc = os.path.dirname(os.path.abspath(__file__))
            if _zc in sys.path:
                sys.path.remove(_zc)
            sys.path.insert(0, _zc)
            from adaptive_sigma_selector import predict_resaware_threads
            sig = float(predict_resaware_threads(img_p, dep_p, model_path, Hh, Ww, layers)["sigma"])
        else:
            from adaptive_sigma_selector import predict_resaware
            sig = float(predict_resaware(img_p, dep_p, model_path, Hh, Ww, layers)["sigma"])
        return sig, time.perf_counter() - _t0
    except Exception as exc:
        print(f"[WARN] sigma worker failed for {img_p}: {exc} -> fallback "
              f"{default_sigma}", file=sys.stderr, flush=True)
        return float(default_sigma), time.perf_counter() - _t0

# Spatial-adaptive aperture sigma band: keep flat regions on the base sigma and
# only widen the gaussian soft-aperture inside the depth-silhouette band, so the
# big sigma that suppresses the bright depth-edge ring does NOT over-blur (and
# drop PSNR on) texture-rich / flat regions elsewhere.
_BAND_CACHE = {}

# ZCODE: cross-image caches for frame-invariant setup (--cache-setup).
_CHCFG_CACHE = {}
_CHCFG_GRP = {}        # ZCODE: sigma-group registry for the single-group LRU
_PHS_NET_CACHE = {}
_WARMED_UP = False
# ZCODE: per-frame sigma accounting in seconds (prefetch residual wait, true
# compute time, whether it was decided synchronously in the timed path).
_LAST_SIGMA = {"wait": 0.0, "compute": 0.0, "serial": False}
# ZCODE: preprocess profiling (ZCODE_PROF=1) — last per-frame breakdown in s.
_PROF = os.environ.get("ZCODE_PROF", "0") == "1"
_LAST_PRE_PROF = {}

# ── ZCODE: fast preprocess helpers (--fast-pre / --pipeline) ────────────────
# Goal: identical outputs (bit-exact IEEE elementwise ops, same cv2 calls), but
# (a) decode depth/image ONCE and share, (b) replace the scipy binary dilation
# with the bit-identical cv2.dilate cross kernel (verified np.array_equal),
# (c) move /255, sqrt, square, depth quantisation to IEEE-exact GPU elementwise
# ops fed from ONE pinned uint8 upload, (d) overlap the CPU stage of frame N+1
# with the GPU chain of frame N (--pipeline).
_PINNED_POOL = {}      # shape -> list of pinned uint8 buffers (round-robin)
_PINNED_IDX = {}
_PINNED_F32 = {}       # shape -> list of pinned float32 buffers (band upload)
_PINNED_F32_IDX = {}
# ZCODE (--gpu-pipe): side-stream next-frame GPU preprocess (masks/uploads).
_GPUPIPE = {"pending": None}   # {"event", "data", "key"}
# ZCODE (--production --save-holo): async SLM-phase writer (never blocks the
# encoding loop; drops frames with a warning if the disk falls behind).
_HOLO_Q = None
_HOLO_DROP = [0]
_PROD_TS = {"first": None, "last": None, "frames": 0}


def _holo_worker():
    import cv2 as _cv2
    import math as _math
    while True:
        item = _HOLO_Q.get()
        try:
            if item is None:
                break
            path, ph = item
            try:
                u16 = ((torch.angle(ph) / (2 * _math.pi)) + 0.5
                       ).clamp_(0.0, 1.0).mul_(65535.0).to(torch.uint16
                       ).permute(1, 2, 0).contiguous().cpu().numpy()  # (H,W,3) RGB, 16-bit
                if not _cv2.imwrite(path, u16):
                    _HOLO_DROP[0] += 1
            except Exception:
                _HOLO_DROP[0] += 1
        finally:
            # ZCODE: queue.join() (production exit) deadlocks without task_done
            # for every item that passed through get(), sentinel included.
            _HOLO_Q.task_done()


def _enqueue_holo_save(path, phs3):
    global _HOLO_Q
    if _HOLO_Q is None:
        import queue, threading
        _HOLO_Q = queue.Queue(maxsize=64)
        t = threading.Thread(target=_holo_worker, daemon=True)
        t.start()
    try:
        _HOLO_Q.put_nowait((path, phs3.squeeze(1).detach().float().cpu()))
    except Exception:
        _HOLO_DROP[0] += 1
_SIDE = None


def _side_stream():
    global _SIDE
    if _SIDE is None:
        _SIDE = torch.cuda.Stream()
    return _SIDE


def _launch_gpu_pipe(key, pre, ch_cfg, device, my_layers, args, layers):
    """Launch the NEXT frame's GPU preprocess on the side stream.

    Bit-identical ops on a different stream: while the current frame's
    backward+TPN run on the default stream, the side stream already builds the
    next frame's masks/uploads.  The next frame then only pays the event wait
    as its t_pre."""
    st = _side_stream()
    with torch.cuda.stream(st):
        data = _gpu_stage(pre["band"], pre["img_full"], pre["dep_u8"], ch_cfg,
                          device, my_layers, args, layers, True)
        event = torch.cuda.Event()
        event.record(st)
    _GPUPIPE["pending"] = {"event": event, "data": data, "key": key}
_PIPE_EXEC = None      # ThreadPoolExecutor(2) for the CPU stage
_PRELOAD = {}          # image index -> Future[dict(img_full, dep_u8, band)]
_CROSS_K = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


def _to_gpu_u8(arr, device):
    """Upload a contiguous uint8 (H,W) array through a rotating pinned buffer.

    IEEE-exact: the bytes are copied verbatim; conversion happens on GPU."""
    key = tuple(arr.shape)
    pool = _PINNED_POOL.get(key)
    if pool is None:
        pool = [torch.empty(key, dtype=torch.uint8, pin_memory=True) for _ in range(4)]
        _PINNED_POOL[key] = pool
        _PINNED_IDX[key] = 0
    i = _PINNED_IDX[key]
    _PINNED_IDX[key] = (i + 1) % len(pool)
    buf = pool[i]
    buf.copy_(torch.from_numpy(arr))
    return buf.to(device, non_blocking=True)


def _quant_depth_gpu(du8, layers, device):
    """GPU depth quantisation, bit-identical to _load_depth_shared.

    Same op order on float32: /255 -> (1-x if INVERSION) -> *layers ->
    floor -> subtract equality -> clamp -> /layers.  All IEEE elementwise.
    NOTE: divisions use a float32 TENSOR divisor — CUDA torch scalar division
    compiles to a reciprocal multiply and is NOT correctly rounded, which flips
    depth-bin boundary pixels vs the numpy reference."""
    f255 = torch.full((), 255.0, dtype=torch.float32, device=device)
    flayers = torch.full((), float(layers), dtype=torch.float32, device=device)
    d = torch.div(du8.to(torch.float32), f255)
    if Hyperparams.DEPTH_INVERSION:
        d = 1.0 - d
    d = d * layers
    fl = torch.floor(d)
    fl = fl - (d == fl).to(torch.float32)
    fl = torch.clamp(fl, 0.0, float(layers - 1))
    out = torch.div(fl, flayers)
    return out.unsqueeze(0).unsqueeze(0)


def _load_depth_u8(dep_p, Hh, Ww):
    """Decode + resize depth ONCE to a (Hh,Ww) uint8 array (shared by the
    sigma-band build and the quantiser).  Same cv2 calls as the originals."""
    dep = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
    if dep is None:
        raise RuntimeError(f"cannot read depth: {dep_p}")
    if dep.ndim > 2 and dep.shape[2] > 1:
        dep = cv2.cvtColor(dep, cv2.COLOR_BGR2GRAY)
    if dep.shape[0] != Hh or dep.shape[1] != Ww:
        dep = cv2.resize(dep, (Ww, Hh))
    return dep


def _band_thresh_gpu(dep_u8, args, device):
    """Depth-gradient threshold on the GPU — bit-identical to the numpy part of
    build_sigma_band_np.  Verified on real depths: torch's sliced interior/
    edge gradient formula and torch.hypot(float32) match np.gradient / np.hypot
    bit-for-bit, and the /2.0 and comparison are exact IEEE ops.
    Returns the 0/1 uint8 band BEFORE dilation/blur (those stay on CPU because
    cv2's filter border handling is part of the bit-exact contract)."""
    f = torch.from_numpy(np.ascontiguousarray(dep_u8)).to(device).to(torch.float32)
    gyt = torch.empty_like(f); gxt = torch.empty_like(f)
    gyt[1:-1] = (f[2:] - f[:-2]) / 2.0
    gyt[0] = f[1] - f[0]
    gyt[-1] = f[-1] - f[-2]
    gxt[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / 2.0
    gxt[:, 0] = f[:, 1] - f[:, 0]
    gxt[:, -1] = f[:, -1] - f[:, -2]
    g = torch.hypot(gyt, gxt)
    band = (g > float(args.aperture_band_thresh)).to(torch.uint8)
    return band.cpu().numpy()


def _band_finish(band_u8, dil):
    """Dilation + gaussian smear (CPU, identical cv2 calls)."""
    if dil > 0:
        band = cv2.dilate(band_u8, _CROSS_K, iterations=dil).astype(np.float32)
    else:
        band = band_u8.astype(np.float32)
    if dil > 1:
        band = cv2.GaussianBlur(band, (0, 0), sigmaX=float(dil) * 0.5)
    return band


def _band_from_u8(dep_u8, args):
    """Sigma band from the already-resized uint8 depth — bit-identical to
    build_sigma_band_np (which decodes + resizes to the same array first).
    scipy binary_dilation(cross, iterations=N) == cv2.dilate(cross3x3, it=N)
    exactly for 0/1 masks (verified); gaussian smear is the same cv2 call."""
    if not getattr(args, "aperture_spatial", False):
        return None
    f = dep_u8.astype(np.float32)
    g = np.hypot(np.gradient(f, axis=0), np.gradient(f, axis=1))
    band = (g > float(args.aperture_band_thresh)).astype(np.uint8)
    return _band_finish(band, int(args.aperture_band_dilate))


# ---- ZC_BAND_GPU: GPU implementation of the spatial sigma band tail ----------
_GPU_GAUSS_CACHE = {}


def _gpu_gaussian_kernel(sigma, device):
    key = (float(sigma), str(device))
    k = _GPU_GAUSS_CACHE.get(key)
    if k is None:
        ks = int(round(float(sigma) * 6 + 1)) | 1   # same ksize rule as cv2
        half = ks // 2
        xs = torch.arange(-half, half + 1, dtype=torch.float32, device=device)
        k = torch.exp(-(xs * xs) / (2.0 * float(sigma) * float(sigma)))
        k = k / k.sum()
        _GPU_GAUSS_CACHE[key] = k
    return k


def _gpu_dilate_cross(x, iters):
    """Cross (3x3 plus) dilation, `iters` iterations — same as cv2.dilate with
    the cross kernel.  Border is treated as -inf (dilation neutral)."""
    for _ in range(int(iters)):
        up = torch.full_like(x, -1e9); up[:, :, 1:, :] = x[:, :, :-1, :]
        dn = torch.full_like(x, -1e9); dn[:, :, :-1, :] = x[:, :, 1:, :]
        lf = torch.full_like(x, -1e9); lf[:, :, :, 1:] = x[:, :, :, :-1]
        rt = torch.full_like(x, -1e9); rt[:, :, :, :-1] = x[:, :, :, 1:]
        x = torch.maximum(
            torch.maximum(torch.maximum(torch.maximum(x, up), dn), lf), rt)
    return x


def _gpu_gaussian_blur(x, sigma):
    """Separable gaussian blur with reflect(101) padding, matching cv2's
    GaussianBlur(ksize=0, sigmaX=sigma) kernel and border convention."""
    ker = _gpu_gaussian_kernel(sigma, x.device)
    k = int(ker.numel()); half = k // 2
    if half == 0:
        return x
    x = F.pad(x, (half, half, 0, 0), mode="reflect")
    x = F.conv2d(x, ker.view(1, 1, 1, k), padding=0)
    x = F.pad(x, (0, 0, half, half), mode="reflect")
    x = F.conv2d(x, ker.view(1, 1, k, 1), padding=0)
    return x


def _band_from_u8_gpu(du8, args, device):
    """GPU version of _band_from_u8 + _band_thresh_gpu: depth uint8 (H,W) on
    GPU -> gradient/threshold -> cross dilation -> gaussian smear, all on GPU.
    Returns a (1,1,H,W) float32 tensor kept on the GPU."""
    f = du8.to(torch.float32)
    gyt = torch.empty_like(f); gxt = torch.empty_like(f)
    gyt[1:-1] = (f[2:] - f[:-2]) / 2.0
    gyt[0] = f[1] - f[0]
    gyt[-1] = f[-1] - f[-2]
    gxt[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / 2.0
    gxt[:, 0] = f[:, 1] - f[:, 0]
    gxt[:, -1] = f[:, -1] - f[:, -2]
    g = torch.hypot(gyt, gxt)
    band = (g > float(args.aperture_band_thresh)).to(torch.float32
                                                    ).unsqueeze(0).unsqueeze(0)
    dil = int(args.aperture_band_dilate)
    if dil > 0:
        band = _gpu_dilate_cross(band, dil)
    if dil > 1:
        band = _gpu_gaussian_blur(band, float(dil) * 0.5)
    return band


def _load_img_full(img_p, Hh, Ww):
    """Decode the RGB frame ONCE and resize ONCE (cv2 resizes channels
    independently, so this is bit-identical to the per-channel resizes)."""
    img_full = cv2.imread(img_p)
    if img_full is None:
        raise RuntimeError(f"cannot read image: {img_p}")
    if img_full.shape[0] != Hh or img_full.shape[1] != Ww:
        img_full = cv2.resize(img_full, (Ww, Hh))
    return img_full


def _cpu_stage(img_p, dep_p, Hh, Ww, args, device=None):
    """The whole per-frame CPU preprocessing stage (pipeline unit).

    Two-way overlapped: the jpeg decode runs on an executor worker while this
    thread decodes the depth and runs the GPU band threshold; the CPU dilation
    + blur tail runs on the second worker.  Critical path ≈ depth + band ≈
    55ms instead of the ~135ms serial sum."""
    f_img = _PIPE_EXEC.submit(_load_img_full, img_p, Hh, Ww) if _PIPE_EXEC is not None else None
    dep_u8 = _load_depth_u8(dep_p, Hh, Ww)
    band = None
    f_band = None
    _gpu_band = (_ZC_BAND_GPU and device is not None
                 and getattr(device, "type", "") == "cuda")
    if getattr(args, "aperture_spatial", False) and not _gpu_band:
        if device is not None:
            band_u8 = _band_thresh_gpu(dep_u8, args, device)
        else:
            f = dep_u8.astype(np.float32)
            g = np.hypot(np.gradient(f, axis=0), np.gradient(f, axis=1))
            band_u8 = (g > float(args.aperture_band_thresh)).astype(np.uint8)
        dil = int(args.aperture_band_dilate)
        if _PIPE_EXEC is not None:
            f_band = _PIPE_EXEC.submit(_band_finish, band_u8, dil)
        else:
            band = _band_finish(band_u8, dil)
    img_full = f_img.result() if f_img is not None else _load_img_full(img_p, Hh, Ww)
    if f_band is not None:
        band = f_band.result()
    return dict(img_full=img_full, dep_u8=dep_u8, band=band)


def _preprocess_fast(pre, ch_cfg, device, my_layers, args, layers,
                     img_p, dep_p, Hh, Ww, use_cuda):
    """Fast per-frame preprocess: same outputs as preprocess(), restructured.

    CPU stage (imread/resize/band) may arrive via `pre` (pipeline prefetch);
    uploads go through pinned uint8 staging; /255, sqrt, square and depth
    quantisation run on the GPU with the same IEEE elementwise ops, so every
    downstream tensor is bit-identical to the reference path."""
    prof = _LAST_PRE_PROF
    prof.clear()
    t_all = time.perf_counter()

    t0 = time.perf_counter()
    if pre is not None:
        img_full = pre["img_full"]
        dep_u8 = pre["dep_u8"]
        band = pre["band"]
    else:
        st = _cpu_stage(img_p, dep_p, Hh, Ww, args, device)
        img_full, dep_u8, band = st["img_full"], st["dep_u8"], st["band"]
    prof["cpu_stage"] = time.perf_counter() - t0
    shared_soft, ch_input = _gpu_stage(band, img_full, dep_u8, ch_cfg, device,
                                       my_layers, args, layers, use_cuda)
    prof["pre_fast_total"] = time.perf_counter() - t_all
    return shared_soft, ch_input


def _gpu_stage(band, img_full, dep_u8, ch_cfg, device, my_layers, args, layers,
               use_cuda):
    """GPU half of the fast preprocess (uploads, depth quantisation, masks,
    amplitude tensors).  Callable on a side CUDA stream for next-frame
    pipelining -- identical ops, identical numerics, only the stream differs."""
    prof = _LAST_PRE_PROF

    # Depth uint8 is needed by both the band and the soft masks: upload once.
    t0 = time.perf_counter()
    du8 = _to_gpu_u8(dep_u8, device)

    # Attach the band map (H2D upload by default; ZC_BAND_GPU computes it on GPU
    # from du8 and keeps it there, avoiding the cv2 CPU tail + band H2D).
    band_t = None
    if band is not None:
        # pinned-staged H2D (float32); same bytes as as_tensor(..., device=cuda).
        key = tuple(band.shape)
        pool = _PINNED_F32.get(key)
        if pool is None:
            pool = [torch.empty(key, dtype=torch.float32, pin_memory=True) for _ in range(4)]
            _PINNED_F32[key] = pool
            _PINNED_F32_IDX[key] = 0
        buf = pool[_PINNED_F32_IDX[key]]
        _PINNED_F32_IDX[key] = (_PINNED_F32_IDX[key] + 1) % len(pool)
        buf.copy_(torch.from_numpy(band))
        band_t = buf.to(device, non_blocking=True).unsqueeze(0).unsqueeze(0)
    elif _ZC_BAND_GPU and getattr(args, "aperture_spatial", False):
        band_t = _band_from_u8_gpu(du8, args, device)
    for cfg in ch_cfg:
        cfg["trainer"]._spatial_sigma_band = band_t
        if band_t is not None:
            cfg["trainer"].spatial_aperture_sigma_hi = float(args.aperture_sigma_hi)
    prof["band_h2d"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    image_depth_slm = _quant_depth_gpu(du8, layers, device)
    shared_soft = batched_shared_masks(ch_cfg[0]["trainer"], ch_cfg[0]["optics"],
                                       image_depth_slm, my_layers,
                                       occlusion=args.occlusion,
                                       occlusion_norm=args.occlusion_norm,
                                       hi_halfres=getattr(args, "fast_mask_hi", False))
    if _PROF and use_cuda:
        torch.cuda.synchronize()
    prof["depth_masks_gpu"] = time.perf_counter() - t0

    # Image: one uint8 upload per channel -> GPU amplitude / complex field.
    t0 = time.perf_counter()
    # ZC_MASK_FAST: in PRODUCTION+r2c mode the complex field u and the
    # intensity tensor are consumed by NOTHING on this path (r2c synthesis
    # reads the real amplitude; no recon/PSNR runs) -- skip building them and
    # the per-channel uint8 CPU copy instead of computing dead tensors.
    _slim = (_ZC_MASK_FAST and _ZC_R2C and getattr(args, "production", False)
             and not getattr(args, "verify", False))
    ch_input = []
    for cfg in ch_cfg:
        optics = cfg["optics"]
        img = np.ascontiguousarray(img_full[:, :, optics.channel])
        if not _slim:
            img_gray = img.astype(np.uint8)
        u8 = _to_gpu_u8(img, device)
        # /255 (tensor divisor: CUDA scalar div is not correctly rounded) ->
        # sqrt on GPU: identical IEEE ops to the CPU path (float32).
        f255 = torch.full((), 255.0, dtype=torch.float32, device=device)
        image_amp_slm = torch.div(u8.to(torch.float32), f255).sqrt_().unsqueeze(0).unsqueeze(0)
        if _slim:
            _u = None
            image_ints_ts = None
        else:
            _u = torch.polar(image_amp_slm,
                             torch.ones_like(image_amp_slm) * torch.pi * Hyperparams.init_phs)
            image_ints_ts = image_amp_slm * image_amp_slm
        ch_input.append(dict(img_gray=None if _slim else img_gray,
                             image_amp_slm=image_amp_slm,
                             image_depth_slm=image_depth_slm, image_ints_ts=image_ints_ts,
                             u=_u))
    if _PROF and use_cuda:
        torch.cuda.synchronize()
    prof["img_gpu"] = time.perf_counter() - t0
    return shared_soft, ch_input


def build_sigma_band_np(depth_path, Hh, Ww, thresh, dilate):
    """Dilated depth-silhouette band map as a float32 (H,W) numpy array in [0,1].

    band = 1 inside the depth-gradient (silhouette) band -> use sigma_hi,
    band = 0 in flat regions -> keep the base sigma. The band is then Gaussian-
    smeared so the sigma blend between the two regions is gradual, not a hard seam.
    """
    import scipy.ndimage as ndi
    key = (depth_path, int(Hh), int(Ww), float(thresh), int(dilate))
    if key in _BAND_CACHE:
        return _BAND_CACHE[key]
    dep = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if dep.ndim > 2 and dep.shape[2] > 1:
        dep = cv2.cvtColor(dep, cv2.COLOR_BGR2GRAY)
    if dep.shape[0] != int(Hh) or dep.shape[1] != int(Ww):
        dep = cv2.resize(dep, (int(Ww), int(Hh)))
    dep = dep.astype(np.float32)  # keep 8-bit [0,255] scale so a 1-bin depth step ~ 255/layers
    g = np.hypot(np.gradient(dep, axis=0), np.gradient(dep, axis=1))
    band = (g > float(thresh)).astype(np.float32)
    if int(dilate) > 0:
        band = ndi.binary_dilation(band, iterations=int(dilate)).astype(np.float32)
    if int(dilate) > 1:
        band = cv2.GaussianBlur(band, (0, 0), sigmaX=float(dilate) * 0.5)
    _BAND_CACHE[key] = band
    return band


def attach_spatial_band(trainer, dep_p, Hh, Ww, args):
    """Attach a spatially-adaptive gaussian-sigma band to a freshly-built trainer."""
    if not getattr(args, "aperture_spatial", False):
        return trainer
    band = build_sigma_band_np(dep_p, Hh, Ww, args.aperture_band_thresh, args.aperture_band_dilate)
    trainer.set_spatial_sigma_band(band, sigma_hi=args.aperture_sigma_hi)
    return trainer


# ZCODE: checkpoints/defaults root.  On AutoDL set SSA_HOME=<package root>
# (the run scripts do this); defaults to this file's directory.
REPO = os.environ.get("SSA_HOME", os.path.dirname(os.path.abspath(__file__)))
IMAGE = os.path.join(REPO, "eval", "0052.png")
DEPTH = os.path.join(REPO, "eval", "0052_depth.png")

H, W = 2160, 3840
PITCH = 3.6e-6
CHANNEL_NAMES = ["B", "G", "R"]

TOTAL_Z_MM = float(__import__('os').environ.get('ZC_TOTAL_Z_MM', '20.0'))
N_LAYER = 70
THICK_MM = TOTAL_Z_MM / N_LAYER
FIRST_Z = THICK_MM / 1000.0
DELTA_Z = THICK_MM / 1000.0

# Optimal spatial soft aperture (gaussian separable).
APERTURE_MODE = "gaussian"
APERTURE_SIGMA = 2.0
KERNEL_MODE = "separable"
USE_STRUCTURAL = True
CHUNK = 35  # layers per batched-FFT chunk (memory guard, safe on 80GB A100)

# Transfer-function cache for custom (sized-padding) grids.
_CUSTOM_TF_CACHE = {}


def build_custom_transfer(optics, prop_z, ph, pw, Hf, Wf):
    """Transfer function on an ARBITRARY (ph,pw) FFT grid.

    This reproduces precal_h() but with a user-chosen grid size, so we can pad
    just enough to cover the propagation-kernel support instead of always
    doubling the grid.  Matsushima band-limit is evaluated on the FULL physical
    extent (Hf,Wf) -- same rule as the ROI experiments -- so the band-limit does
    NOT get looser when we enlarge the grid.
    """
    key = (float(optics.wavelength), round(prop_z, 12), ph, pw)
    if key in _CUSTOM_TF_CACHE:
        return _CUSTOM_TF_CACHE[key]

    y, x = optics.LCoS_pitch * float(ph), optics.LCoS_pitch * float(pw)
    fy = np.linspace(-1 / (2 * optics.LCoS_pitch) + 0.5 / (2 * y),
                     1 / (2 * optics.LCoS_pitch) - 0.5 / (2 * y), ph).astype(optics.dtype_n)
    fx = np.linspace(-1 / (2 * optics.LCoS_pitch) + 0.5 / (2 * x),
                     1 / (2 * optics.LCoS_pitch) - 0.5 / (2 * x), pw).astype(optics.dtype_n)
    FX, FY = np.meshgrid(fx, fy)

    k = 2 * np.pi / optics.wavelength
    h_g = torch.exp(torch.tensor(1j * k * prop_z, dtype=torch.complex64)).to(optics.device)
    term = 1.0 - (optics.wavelength * FX) ** 2 - (optics.wavelength * FY) ** 2
    phase_spatial = k * prop_z * (np.sqrt(np.maximum(0, term)) - 1.0)
    h_s = torch.tensor(phase_spatial, dtype=optics.dtype_t).unsqueeze(0).unsqueeze(0).to(optics.device)

    if optics.band_limit:
        theta = np.arcsin(optics.wavelength / optics.LCoS_pitch)
        # Band-limit evaluated on the COMPUTATION grid extent (ph,pw), exactly
        # like precal_h() does with its num_y/num_x. This keeps build_custom_transfer
        # bit-consistent with precal_h whenever the grid sizes match.
        zmaxx = max(optics.LCoS_pitch * pw / np.tan(theta), abs(prop_z))
        zmaxy = max(optics.LCoS_pitch * ph / np.tan(theta), abs(prop_z))
        fx_max = 1 / np.sqrt((2 * zmaxx * (1 / (optics.LCoS_pitch * pw))) ** 2 + 1) / optics.wavelength
        fy_max = 1 / np.sqrt((2 * zmaxy * (1 / (optics.LCoS_pitch * ph))) ** 2 + 1) / optics.wavelength
        H_filter = torch.tensor(optics._band_limit_window(FX, FY, fx_max, fy_max),
                                dtype=optics.dtype_t).to(optics.device)
    else:
        H_filter = torch.tensor(1, dtype=optics.dtype_t).to(optics.device)

    h_s = torch.fft.ifftshift(torch.polar(H_filter, h_s))
    _CUSTOM_TF_CACHE[key] = (h_s, h_g)
    return h_s, h_g


def load_input(optics, img_path, depth_path):
    depth_num = optics.layer_num
    img = cv2.imread(img_path)[:, :, optics.channel]
    if img.shape[0] != optics.LCoS_res_h or img.shape[1] != optics.LCoS_res_w:
        img = cv2.resize(img, (optics.LCoS_res_w, optics.LCoS_res_h))
    image = img.astype(np.float32) / 255.0
    image_amp = np.sqrt(image)

    image_depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if image_depth.ndim > 2 and image_depth.shape[2] > 1:
        image_depth = cv2.cvtColor(image_depth, cv2.COLOR_BGR2GRAY)
    if image_depth.shape[0] != optics.LCoS_res_h or image_depth.shape[1] != optics.LCoS_res_w:
        image_depth = cv2.resize(image_depth, (optics.LCoS_res_w, optics.LCoS_res_h))
    image_depth = image_depth.astype(np.float32) / 255.0
    if Hyperparams.DEPTH_INVERSION:
        image_depth = 1.0 - image_depth
    for dep in range(depth_num):
        image_depth[(image_depth >= dep / depth_num) & (image_depth <= (dep + 1) / depth_num)] = dep / depth_num

    img_gray = img.astype(np.uint8)
    image_amp_slm = torch.Tensor(image_amp).unsqueeze(0).unsqueeze(0).to(optics.device)
    image_depth_slm = torch.Tensor(image_depth).unsqueeze(0).unsqueeze(0).to(optics.device)
    _u = torch.polar(image_amp_slm, torch.ones_like(image_amp_slm) * torch.pi * Hyperparams.init_phs)
    image_ints_ts = torch.Tensor(np.ascontiguousarray(image_amp ** 2)).unsqueeze(0).unsqueeze(0).to(optics.device)
    return img_gray, image_amp_slm, image_depth_slm, _u, image_ints_ts


def encode_slm_phase(phs_net, fwd_optics, u_slm):
    """Encode a complex SLM field into a pure-phase hologram via TPN.

    Mirrors Trainer.predict: TPN_R maps the complex field to a phase map, then we
    subtract the phase grating (the physical carrier would otherwise shift the
    low-frequency image spectrum towards Nyquist and be cut by the band-limit
    window).  Returns None when phs_net is absent (no-TPN, raw complex-amplitude
    reconstruction) since the SLM can only modulate phase.
    """
    if phs_net is None:
        return None
    phs_slm = phs_net(u_slm)
    phs_slm = phs_slm - fwd_optics.phase_grating
    return phs_slm


@torch.no_grad()
def build_depth_weights(trainer, optics, image_depth_slm, occlusion=False, occlusion_norm=False):
    """Full-stack per-depth soft weights w_i (i=0 nearest .. layer_num-1 farthest),
    matching the masks used to synthesize the SLM field (soft_i * occ_i, optionally
    renormalised so sum_i w_i == 1).  Wavelength-independent, so it can be built
    once for all colour channels and reused for the RECONSTRUCTION compositing."""
    depth_num = optics.layer_num
    soft_all = []
    for i in range(depth_num):
        v = (depth_num - i - 1) / depth_num
        hard = (image_depth_slm == v)
        soft_all.append(trainer._generate_soft_depth_mask(hard))
    soft_all = torch.stack(soft_all).view(depth_num, 1, *image_depth_slm.shape[-2:])
    if occlusion:
        cum = torch.ones(1, *image_depth_slm.shape[-2:], dtype=soft_all.dtype, device=soft_all.device)
        occ = []
        for i in range(depth_num):
            occ.append(cum)
            cum = cum * (1.0 - soft_all[i])
        soft_all = soft_all * torch.stack(occ)
    if occlusion_norm:
        denom = soft_all.sum(dim=0, keepdim=True) + 1e-8
        soft_all = soft_all / denom
    return soft_all


@torch.no_grad()
def build_frozen_eval_weights(optics, image_depth_slm, dep_p, Hh, Ww, args):
    """Build the frozen SODA reference weights used by every ablation evaluation.

    Encoding ablations may disable the soft aperture or occlusion, but the
    measurement compositor always uses sigma_s=4, the production spatial band,
    occlusion and per-pixel normalisation.  Evaluation is outside the timed path.
    """
    eval_trainer = _make_trainer(
        optics, 4.0, args.aperture_kernel, use_occlusion=True,
        aperture_mode="gaussian")
    band = build_sigma_band_np(
        dep_p, Hh, Ww, args.aperture_band_thresh, args.aperture_band_dilate)
    eval_trainer.set_spatial_sigma_band(band, sigma_hi=args.aperture_sigma_hi)
    return build_depth_weights(
        eval_trainer, optics, image_depth_slm,
        occlusion=True, occlusion_norm=True)


@torch.no_grad()
def forward_reconstruct(optics, u_slm, image_amp_slm, image_depth_slm, image_ints_ts, phs_slm=None,
                        depth_weights=None, recon_mode="hard"):
    depth_num = optics.layer_num
    if USE_STRUCTURAL:
        h_g = torch.tensor(1.0, dtype=torch.complex64).to(optics.device)
        h_delta_g = torch.tensor(1.0, dtype=torch.complex64).to(optics.device)
    else:
        h_g = optics.h_forward_g
        h_delta_g = optics.h_forward_delta_g
    rec_amp_slm = torch.zeros_like(image_amp_slm)
    # incoherent (softi/edgei) blends per-depth INTENSITIES (w_i * |u_i|^2) so the
    # composite has NO inter-plane cross terms.  The coherent modes (soft/edge)
    # blend per-depth AMPLITUDES (w_i * |u_i|) then square, which keeps the
    # 2*w_i*w_j*|u_i||u_j| cross terms -> those are exactly the coherent
    # interference fringes seen around depth-silhouette edges.
    incoherent = recon_mode in ("softi", "edgei")
    # do_soft also needs the hard single-plane resample (rec_amp_slm) so the
    # "edge" modes can blend them; only the extra soft composite is accumulated.
    do_soft = (depth_weights is not None) and (recon_mode != "hard")
    soft_amp = torch.zeros_like(image_amp_slm) if (do_soft and not incoherent) else None
    soft_int = torch.zeros_like(image_amp_slm) if (do_soft and incoherent) else None
    max_w = torch.zeros_like(image_amp_slm) if (do_soft and recon_mode in ("edge", "edgei")) else None
    rec_u = torch.polar(image_amp_slm, torch.zeros_like(image_amp_slm))
    for dep in range(depth_num):
        if dep == 0:
            if phs_slm is not None:
                # Pure-phase path: SLM hologram is phase-only, amplitude = 1.
                rec_u = optics.prop_asm(optics.h_forward_s, h_g, phs_in=phs_slm)
            else:
                rec_u = optics.prop_asm(optics.h_forward_s, h_g, u0=u_slm)
        else:
            rec_u = optics.prop_asm(optics.h_forward_delta_s, h_delta_g, u0=rec_u)
        if os.environ.get("ZC_DUMP_PLANES"):
            _d = os.environ["ZC_DUMP_PLANES"]
            os.makedirs(_d, exist_ok=True)
            _tg = os.environ.get("ZC_DUMP_PLANES_TAG", "ch")
            _it = rec_u.abs().float()
            _it = (_it / (_it.max() + 1e-12) * 255.0).round().to(torch.uint8).cpu().numpy()
            cv2.imwrite(os.path.join(_d, f"{_tg}_{dep:02d}.png"), _it)
        amp = torch.abs(rec_u)
        # Hard single-plane re-sample (the depth-bin the pixel falls in).  On a
        # depth-discontinuity silhouette this single-plane pick is what paints a
        # thin overshoot/ringing band, because the neighbouring depth plane's
        # field is physically present there but is ignored by the pick.
        m = (image_depth_slm == (depth_num - dep - 1) / depth_num)
        rec_amp_slm[m] = amp[m]
        if do_soft:
            w = depth_weights[dep].to(rec_amp_slm.dtype)
            if incoherent:
                soft_int += w * (amp ** 2)
            else:
                # Soft all-plane composite: weighted blend of the band-limited field
                # at EVERY depth plane with the supplied compositing coefficients
                # (frozen reference weights during ablation evaluation).
                soft_amp += w * amp
            if recon_mode in ("edge", "edgei"):
                max_w = torch.maximum(max_w, w)
    if incoherent:
        # Intensity domain: rec_ints is already an intensity, no squaring needed.
        if recon_mode == "softi":
            rec_ints = soft_int
        else:  # edgei
            # Transition confidence T = 1 - max_i(w_i): 0 where a single depth plane
            # dominates (flat region -> keep the exact hard resample, no detail loss),
            # tending to 1 where the soft/occlusion weight is split across planes
            # (silhouette band -> blend in the de-ringing all-plane composite).
            T = (1.0 - max_w).clamp(0.0, 1.0)
            rec_ints = (rec_amp_slm ** 2) * (1.0 - T) + soft_int * T
    elif recon_mode == "edge" and do_soft:
        # Transition confidence T = 1 - max_i(w_i): 0 where a single depth plane
        # dominates (flat region -> keep the exact hard resample, no detail loss),
        # tending to 1 where the soft/occlusion weight is split across planes
        # (silhouette band -> blend in the de-ringing all-plane composite).  This
        # is a depth-edge-targeted fix: it only touches depth discontinuities,
        # leaving smooth-depth scenes (e.g. aerial city views) pixel-identical.
        T = (1.0 - max_w).clamp(0.0, 1.0)
        rec_amp_slm = rec_amp_slm * (1.0 - T) + soft_amp * T
        rec_ints = rec_amp_slm ** 2
    elif recon_mode == "soft" and do_soft:
        rec_amp_slm = soft_amp
        rec_ints = rec_amp_slm ** 2
    else:
        rec_ints = rec_amp_slm ** 2
    coeff = torch.sum(image_ints_ts) / torch.sum(rec_ints)
    rec_img = ((rec_ints * coeff * 255).round().detach()).squeeze(0).squeeze(0).cpu().numpy().clip(0, 255).astype(np.uint8)
    return rec_img


def build_optics(channel, layers, Hh, Ww, linear_conv=True, band_limit_mode="hard",
                 band_transition=0.10, band_sigma=0.50, band_order=8):
    optics = Optics(
        channel=channel, first_z=FIRST_Z, delta_z=DELTA_Z, layer_num=layers,
        LCoS_res_h=Hh, LCoS_res_w=Ww, LCoS_pitch=PITCH,
        linear_conv=linear_conv, band_limit=True, band_limit_mode=band_limit_mode,
        soft_aperture_transition=band_transition,
        soft_aperture_gaussian_sigma=band_sigma,
        soft_aperture_order=band_order,
    )
    # NOTE: do NOT pre-warm all layers here; each rank only touches its own
    # round-robin layers, so only those transfer functions get cached.
    return optics


def build_shared_masks(trainer, optics, image_depth_slm, my_layers, occlusion=False,
                       occlusion_norm=False):
    """Build the (soft * occlusion) depth masks for our round-robin layers ONCE.

    The spatial soft aperture mask depends only on the depth map, NOT on the
    wavelength, so all three colour channels can share the same masks.  With
    `occlusion=True` each layer's mask is additionally attenuated by the
    cumulative transmittance of all nearer layers (occ_i = prod_{j<i}(1-soft_j)),
    i.e. the depth-order occlusion that l2rm captures sequentially.  Since occ_i
    depends only on the depth map it can be baked into the shared mask, keeping
    the parallel fused path (batched FFT + all_reduce) unchanged.

    With `occlusion_norm=True` the weights are renormalised per pixel so that
    sum_i(soft_i*occ_i) == 1, i.e. w_i = soft_i*occ_i / sum_j(soft_j*occ_j).  This
    recovers the energy-preserving convex-combination of l2rm's per-layer
    replacement (soft*field + (1-soft)*propagated) instead of the darkening raw
    occlusion, which drops total energy because sum_i(soft_i*occ_i) < 1.  The
    depth-order (near layers win) is preserved and the mask still depends only on
    the depth map, so the parallel fused path is unchanged.

    Returns (N,1,H,W) float masks (N = len(my_layers)), in my_layers order.
    """
    layer_num = optics.layer_num
    if not occlusion:
        # Fast path: only our round-robin layers are needed.
        hm = []
        for i in my_layers:
            v = (layer_num - i - 1) / layer_num
            hm.append(image_depth_slm == v)
        hard_all = torch.stack(hm).view(len(my_layers), 1, *image_depth_slm.shape[-2:])
        return trainer._generate_soft_depth_mask(hard_all)
    # Occlusion path: build all soft masks in ascending layer-index order (i=0
    # nearest, i=layer_num-1 farthest), so the cumulative-transmittance product is
    # well defined, then restrict to our round-robin layers.
    soft_all = []
    for i in range(layer_num):
        v = (layer_num - i - 1) / layer_num
        hard = (image_depth_slm == v)
        soft_all.append(trainer._generate_soft_depth_mask(hard))
    soft_all = torch.stack(soft_all).view(layer_num, 1, *image_depth_slm.shape[-2:])
    cum = torch.ones(1, *image_depth_slm.shape[-2:], dtype=soft_all.dtype, device=soft_all.device)
    occ = []
    for i in range(layer_num):
        occ.append(cum)
        cum = cum * (1.0 - soft_all[i])
    soft_all = soft_all * torch.stack(occ)
    if occlusion_norm:
        # Renormalise per pixel over the layer dim so sum_i(w_i) == 1 (energy
        # preserving convex combination, mimicking l2rm's replacement).
        denom = soft_all.sum(dim=0, keepdim=True)   # (1,1,H,W)
        soft_all = soft_all / (denom + 1e-8)
    idx = torch.tensor(my_layers, device=soft_all.device)
    return soft_all[idx]


def _load_depth_shared(dep_p, Hh, Ww, layers):
    """Depth is wavelength-independent: read + resize + quantise ONCE (not 3x).

    Vectorised 70-bin quantisation, bit-identical to load_input's inclusive-upper-
    boundary loop: a pixel landing EXACTLY on a boundary k/d matches bin k-1 first
    (ascending order), i.e. floor(x*d) - 1 == floor(x*d) - (x*d is an exact integer).
    """
    depth_num = layers
    image_depth = cv2.imread(dep_p, cv2.IMREAD_UNCHANGED)
    if image_depth.ndim > 2 and image_depth.shape[2] > 1:
        image_depth = cv2.cvtColor(image_depth, cv2.COLOR_BGR2GRAY)
    if image_depth.shape[0] != Hh or image_depth.shape[1] != Ww:
        image_depth = cv2.resize(image_depth, (Ww, Hh))
    # In-place element-wise pipeline: reuses a single fp32 buffer instead of the
    # ~7 temporaries the chained-arithmetic version allocated (each a full 8.3M
    # float32 copy), ~30% faster.  Every op is IEEE element-wise and in the same
    # order, so the result is bit-identical to the original (verified).
    image_depth = image_depth.astype(np.float32)
    image_depth /= 255.0
    if Hyperparams.DEPTH_INVERSION:
        image_depth = 1.0 - image_depth
    image_depth *= depth_num
    # bin = clip(floor(x*d) - (x*d is exactly an integer), 0, d-1), ascending-order
    # boundary rule (a pixel ON a boundary matches the lower bin first).
    fl = np.floor(image_depth)
    np.subtract(fl, image_depth == fl, out=fl)
    np.clip(fl, 0, depth_num - 1, out=fl)
    return fl / depth_num


def _sep_blur_fp16(hard_mask, k1d, k_len):
    """Separable 1-D blur (W then H) in fp16.

    _blur_gaussian's fp32 conv1d is memory-bound on the ~2.3 GB (N,1,2160,3840)
    stack; running the kernels in fp16 halves the traffic and measured ~1.6x
    faster with masks differing by <9e-4 abs.  The clamped output is promoted back
    to fp32 so the downstream band blend / occlusion / normalisation keep full
    precision and everything that consumes soft_all stays fp32.
    """
    b, c, h, w = hard_mask.shape
    x = hard_mask.to(torch.float16).reshape(b * c * h, 1, w)
    x = F.conv1d(x, k1d, padding=k_len // 2)
    x = x.reshape(b, c, h, w)
    x = x.permute(0, 1, 3, 2).reshape(b * c * w, 1, h)
    x = F.conv1d(x, k1d, padding=k_len // 2)
    x = x.reshape(b, c, w, h).permute(0, 1, 3, 2)
    return x.float().clamp(0.0, 1.0)


def _fft_same_1d(x, kern):
    """same-mode (zero-pad, centre-crop) 1-D linear correlation via FFT.

    x: (..., N); kern: (K,) 1-D symmetric kernel.  Matches
    F.conv1d(x, kern, padding=K//2) for symmetric kernels (Gaussian), where
    correlation == convolution.  Output length == N (centre-crop the full
    linear-conv length (N+2p)+K-1), exact up to fp32 FFT round-off.
    """
    K = kern.shape[-1]
    p = K // 2
    N = x.shape[-1]
    xp = torch.zeros(x.shape[:-1] + (N + 2 * p,), dtype=x.dtype, device=x.device)
    xp[..., p:p + N] = x
    nfft = 1
    while nfft < (N + 2 * p) + K - 1:
        nfft *= 2
    kern_pad = torch.zeros(nfft, dtype=x.dtype, device=x.device)
    kern_pad[:K] = kern
    y = torch.fft.irfft(
        torch.fft.rfft(xp, n=nfft, dim=-1) * torch.fft.rfft(kern_pad, n=nfft, dim=-1),
        n=nfft, dim=-1)
    full = (N + 2 * p) + K - 1
    start = (full - N) // 2
    return y[..., start:start + N]


def _sep_blur_fft(hard_mask, k1d, k_len):
    """Separable 1-D Gaussian blur via FFT (same-mode), for wide kernels.

    The fp16 conv1d over a (N,1,H,W) mask stack is compute/memory bound at
    O(N·H·W·K); a zero-pad/centre-crop FFT correlation is O(N·H·W·log N) and
    measured ~3.7x faster for k=361 (338ms -> 92ms) with mask diff <4e-4 (fp16
    round-off level, in fact more precise than the fp16 conv).  Runs in fp32.
    """
    k = k1d.reshape(-1).to(torch.float32)
    x = hard_mask.to(torch.float32)
    x = _fft_same_1d(x, k)              # W pass
    x = x.permute(0, 1, 3, 2)          # (b,c,w,h)
    x = _fft_same_1d(x, k)              # H pass
    x = x.permute(0, 1, 3, 2)          # (b,c,h,w)
    return x.clamp(0.0, 1.0)


_FFT_BLUR_MIN_K = 256

# ZC_MASK_FAST (2026-10-14, mask-build round): same-math restructures of the
# soft-mask chain, each verified against the reference at 1-ulp level:
#   * compiled whole-stack blend (reads f16 base/hi directly, clamp inside) --
#     replaces the chunked eager version whose float() temporaries cost ~5x the
#     traffic (24.7 -> 4.1 ms at 4k70);
#   * depthwise-grouped conv1d for narrow kernels (rows packed as 32 channels,
#     SAME kernel replicated; bit-equal, 6.0 -> 4.9 ms/pass) -- only for
#     k_len <= 64, at K=181 it measured slower;
#   * base blur returns f16 (skip the .float().clamp materialisation; the clamp
#     moves into the blend unchanged, 24.8 -> 19.2 ms);
#   * f16 avg_pool for the hi half-res chain (0/1 pooling is exact in f16);
#   * full-stack occlusion cumprod instead of the chunked carry loop
#     (13.3 vs 18.9 ms; diff 5.7e-14 = chunk-boundary associativity).
_ZC_MASK_FAST = os.environ.get("ZC_MASK_FAST", "1") == "1"
_MASK_BLEND_FN = {}


def _sep_blur_fp16_fast(hard_mask, k1d, k_len):
    """_sep_blur_fp16 with the ZC_MASK_FAST restructures: depthwise-grouped
    conv1d passes (bit-equal; small kernels only) and f16 output (the caller
    owns the clamp).  Returns f16 (N,1,H,W)."""
    b, c, h, w = hard_mask.shape
    x = hard_mask.to(torch.float16)
    use_dw = _ZC_MASK_FAST and k_len <= 64
    if use_dw:
        kg = k1d.expand(32, 1, k_len).contiguous()
        n, n_g = b * c * h, (b * c * h) // 32 * 32
        xr = x.reshape(n, 1, w)
        y = F.conv1d(xr[:n_g].reshape(n_g // 32, 32, w), kg,
                     padding=k_len // 2, groups=32).reshape(n_g, w)
        if n_g < n:
            y = torch.cat([y, F.conv1d(xr[n_g:], k1d, padding=k_len // 2
                                       ).reshape(n - n_g, w)], 0)
        x = y.reshape(b, c, h, w)
    else:
        x = F.conv1d(x.reshape(b * c * h, 1, w), k1d, padding=k_len // 2)
        x = x.reshape(b, c, h, w)
    x = x.permute(0, 1, 3, 2)
    n2 = b * c * w
    xr = x.reshape(n2, 1, h)
    if use_dw:
        n2_g = n2 // 32 * 32
        y = F.conv1d(xr[:n2_g].reshape(n2_g // 32, 32, h), kg,
                     padding=k_len // 2, groups=32).reshape(n2_g, h)
        if n2_g < n2:
            y = torch.cat([y, F.conv1d(xr[n2_g:], k1d, padding=k_len // 2
                                       ).reshape(n2 - n2_g, h)], 0)
        x = y.reshape(b, c, w, h)
    else:
        x = F.conv1d(xr, k1d, padding=k_len // 2).reshape(b, c, w, h)
    # Materialise the standard (N,C,H,W) layout: the permuted view would leak a
    # transposed-stride tensor into the blend/occlusion/backward consumers and
    # cost them 2-3x (measured).  The f16 copy is half the old .float() one.
    return x.permute(0, 1, 3, 2).contiguous()


def _mask_blend(base, hi, band):
    """Whole-stack band blend with the reference semantics:
    clamp(base) * (1-band) + hi * band, then clamp.  Inductor-fused into ONE
    kernel over the f16 inputs (no float temporaries); eager fallback = the
    same expression."""
    key = (str(base.device),)
    fn = _MASK_BLEND_FN.get(key)
    if fn is None:
        def _f(b_, h_, bd):
            return (b_.float().clamp(0.0, 1.0) * (1.0 - bd)
                    + h_.float() * bd).clamp(0.0, 1.0)
        try:
            fn = torch.compile(_f)
        except Exception:
            fn = _f
        _MASK_BLEND_FN[key] = fn
    return fn(base, hi, band)



def _sep_blur(hard_mask, k1d, k_len):
    """Route a separable blur to FFT for wide kernels.  Measured crossover:
    fp16 conv1d wins for K <= ~241 and costs O(N·H·W·K); FFT correlation wins for
    K >= ~271 (the fp16 path blows up once the tap count is large) and costs
    O(N·H·W·log). 256 sits in the gap so the production kernels (base K=25;
    hi K=133/181 -> fp16, hi K=361 -> FFT at 4K) each take their faster path.
    Both routes agree to <4e-4 mask diff."""
    if k_len >= _FFT_BLUR_MIN_K:
        return _sep_blur_fft(hard_mask, k1d, k_len)
    return _sep_blur_fp16(hard_mask, k1d, k_len)


def _adaptive_soft_stack(trainer, hard_all, adaptive, hi_halfres=False):
    """base + (hi-band blend) soft masks for the whole depth stack in ONE pass, fp16 blur.

    ZCODE: hi_halfres computes the WIDE gaussian at half resolution (avg-pool 2
    -> blur with sigma/2 kernel -> bilinear upsample).  The wide sigma (22-60px)
    is band-limited far below Nyquist/2, so the approximation error is tiny;
    reconstruction delta is measured in the bench.  Enabled with --fast-mask-hi."""
    if trainer.spatial_aperture_mode == "none":
        # No-spatial ablation means hard binary masks, not a Gaussian kernel
        # lookup with a disabled aperture.  Keep device/shape; later occlusion
        # and frozen evaluation remain unchanged.
        return hard_all.to(dtype=torch.float32)
    kh, _, kbase = trainer._get_spatial_kernel(None)
    khi, _, klen_hi = trainer._get_spatial_kernel(trainer.spatial_aperture_sigma_hi)
    kernel_1d_base = kh.reshape(1, 1, kbase).to(torch.float16)
    if not adaptive:
        if _ZC_MASK_FAST:
            return _sep_blur_fp16_fast(hard_all, kernel_1d_base, kbase
                                       ).float().clamp(0.0, 1.0)
        return _sep_blur_fp16(hard_all, kernel_1d_base, kbase)
    band = trainer._spatial_sigma_band.to(hard_all.device)
    if hi_halfres:
        # ZCODE low-peak variant: everything stays fp16 except the final blend
        # output.  avg_pool/blur/interpolate run per-layer-block (each layer is
        # independent -> identical numerics); peak extra memory ~6GB at 4k70
        # instead of ~10GB, which fits a 31GB vGPU alongside the 16.4GB packs.
        _dbg = os.environ.get("ZC_MASK_DBG") == "1"
        if _dbg:
            import time as _t
            torch.cuda.synchronize(); _tk0 = _t.perf_counter()
        d = hard_all.shape[0]
        H2, W2 = hard_all.shape[-2] // 2, hard_all.shape[-1] // 2
        khi2, _, klen2 = trainer._get_spatial_kernel(
            trainer.spatial_aperture_sigma_hi / 2.0)
        khi2 = khi2.reshape(1, 1, klen2).to(torch.float16)
        h2 = torch.empty(d, 1, H2, W2, dtype=torch.float16, device=hard_all.device)
        B = max(1, min(d, (1 << 27) // (H2 * W2)))
        for st in range(0, d, B):
            en = min(d, st + B)
            if _ZC_MASK_FAST:
                # 0/1 pooling is exact in fp16 -> skip the fp32 materialisation
                h2[st:en] = F.avg_pool2d(hard_all[st:en].to(torch.float16), 2)
            else:
                h2[st:en] = F.avg_pool2d(hard_all[st:en].float(), 2).to(torch.float16)
        if _dbg:
            torch.cuda.synchronize(); print(f"[maskdbg] h2 pool: {(_t.perf_counter()-_tk0)*1e3:.1f} ms", flush=True)
            _tk0 = _t.perf_counter()
        hi2 = _sep_blur(h2, khi2, klen2)
        del h2
        if _dbg:
            torch.cuda.synchronize(); print(f"[maskdbg] hi2 blur(K={klen2}): {(_t.perf_counter()-_tk0)*1e3:.1f} ms", flush=True)
            _tk0 = _t.perf_counter()
        hi = F.interpolate(hi2.float(), size=hard_all.shape[-2:], mode="bilinear",
                           align_corners=False).to(torch.float16)
        del hi2
        if _dbg:
            torch.cuda.synchronize(); print(f"[maskdbg] interpolate: {(_t.perf_counter()-_tk0)*1e3:.1f} ms", flush=True)
        if _ZC_MASK_FAST:
            import time as _t
            _dbg = os.environ.get("ZC_MASK_DBG") == "1"
            if _dbg: torch.cuda.synchronize(); _t0 = _t.perf_counter()
            base = _sep_blur_fp16_fast(hard_all, kernel_1d_base, kbase)  # f16
            if _dbg:
                torch.cuda.synchronize(); print(f"[maskdbg] base blur: {(_t.perf_counter()-_t0)*1e3:.1f} ms", flush=True)
                _t0 = _t.perf_counter()
            out = _mask_blend(base, hi, band)
            if _dbg:
                torch.cuda.synchronize()
                print(f"[maskdbg] blend: {(_t.perf_counter()-_t0)*1e3:.1f} ms | "
                      f"contig={out.is_contiguous()} stride={out.stride()} align16={out.data_ptr()%16} "
                      f"align512={out.data_ptr()%512} dtype={out.dtype}", flush=True)
            return out
        base = _sep_blur_fp16(hard_all, kernel_1d_base, kbase)
        soft = torch.empty(d, 1, hard_all.shape[-2], hard_all.shape[-1],
                           dtype=torch.float32, device=hard_all.device)
        B = max(1, min(d, (1 << 27) // (hard_all.shape[-2] * hard_all.shape[-1])))
        for st in range(0, d, B):
            en = min(d, st + B)
            blk = base[st:en].float()
            blk *= (1.0 - band)
            blk += hi[st:en].float() * band
            torch.clamp_(blk, 0.0, 1.0)
            soft[st:en] = blk
        del base, hi
        return soft
    if _ZC_MASK_FAST:
        base = _sep_blur_fp16_fast(hard_all, kernel_1d_base, kbase)      # f16
        hi = _sep_blur(hard_all, khi.reshape(1, 1, klen_hi).to(torch.float16), klen_hi)
        return _mask_blend(base, hi, band)
    base = _sep_blur_fp16(hard_all, kernel_1d_base, kbase).float()
    hi = _sep_blur(hard_all, khi.reshape(1, 1, klen_hi).to(torch.float16), klen_hi)
    # ZCODE: in-place chunked blend -- same two multiplies + add per element as
    # the whole-stack expression, so numerics are identical; peak extra memory
    # is one chunk instead of two full fp32 stacks (~4.6GB at 4k70).
    d, hw = base.shape[0], base.shape[-2] * base.shape[-1]
    B = max(1, min(d, (1 << 28) // hw))  # ~2**28 elements per chunk
    for st in range(0, d, B):
        en = min(d, st + B)
        blk = base[st:en]
        blk *= (1.0 - band)
        blk += hi[st:en] * band
        torch.clamp_(blk, 0.0, 1.0)
    del hi
    return base


def batched_shared_masks(trainer, optics, image_depth_slm, my_layers, occlusion=False,
                         occlusion_norm=False, hi_halfres=False):
    """Batched equivalent of build_shared_masks' occlusion path.

    Blurs the whole depth stack in ONE call instead of a 70-iter python loop; the
    separable conv1d processes the leading (batch) dim independently so the result
    matches the reference far faster.  The blur runs in fp16 (memory-bound on the
    ~2.3 GB stack) which measured ~1.6x faster with <9e-4 abs mask error; the
    band blend / occlusion / normalisation stay in fp32.  Returns (N,1,H,W) float
    masks in my_layers order.
    """
    d = optics.layer_num
    adaptive = (trainer.spatial_aperture_mode == "gaussian"
                and getattr(trainer, "_spatial_sigma_band", None) is not None
                and getattr(trainer, "spatial_aperture_sigma_hi", None) is not None
                and trainer.spatial_aperture_sigma_hi > trainer.spatial_aperture_sigma)
    if not occlusion:
        # ZCODE: no-occlusion path routed through the SAME fast fp16/FFT blur
        # stack as the occlusion path (the legacy trainer._generate_soft_depth_mask
        # is the slow fp32 full-frame conv).  Per-layer independent (the whole
        # point of the ablation) -> only my_layers are built.
        hm = []
        for i in my_layers:
            v = (d - i - 1) / d
            hm.append(image_depth_slm == v)
        hard_all = torch.stack(hm).view(len(my_layers), 1, *image_depth_slm.shape[-2:])
        return _adaptive_soft_stack(trainer, hard_all, adaptive, hi_halfres)
    _dbg = os.environ.get("ZC_MASK_DBG") == "1"
    if _dbg:
        import time as _t
        torch.cuda.synchronize(); _tm0 = _t.perf_counter()
        _na0 = torch.cuda.memory_stats()["num_device_alloc"]
    hm = []
    for i in range(d):
        v = (d - i - 1) / d
        hm.append(image_depth_slm == v)
    hard_all = torch.stack(hm).view(d, 1, *image_depth_slm.shape[-2:])
    if _dbg:
        torch.cuda.synchronize(); print(f"[maskdbg] hm build: {(_t.perf_counter()-_tm0)*1e3:.1f} ms", flush=True)
    soft_all = _adaptive_soft_stack(trainer, hard_all, adaptive, hi_halfres)
    if _dbg:
        torch.cuda.synchronize(); print(f"[maskdbg] soft stack total: {(_t.perf_counter()-_tm0)*1e3:.1f} ms", flush=True)
        _tm0 = _t.perf_counter()
    if occlusion:
        if _ZC_MASK_FAST and os.environ.get("ZC_MASK_OCC_FULL", "1") == "1":
            # (the earlier chunked-by-default was a misdiagnosis: the slowdown
            # came from a transposed-layout blend output, fixed in
            # _sep_blur_fp16_fast's contiguous materialisation)
            _use_full = True
        else:
            _use_full = False
        if _use_full:
            # whole-stack exclusive prefix product: one cumprod kernel instead
            # of the chunked carry loop (13.3 vs 18.9 ms at 4k70; the only diff
            # is chunk-boundary reassociation at the 5.7e-14 level)
            blk = 1.0 - soft_all
            torch.cumprod(blk, dim=0, out=blk)
            excl = torch.cat([torch.ones_like(blk[:1]), blk[:-1]], dim=0)
            soft_all = soft_all * excl
        else:
            # ZCODE: exclusive prefix product, chunked in-place.  Same fp32 multiply
            # order as the whole-stack cumprod / the original python loop ->
            # bit-identical; peak extra memory is one chunk, not four full stacks.
            d = soft_all.shape[0]
            hw = soft_all.shape[-2] * soft_all.shape[-1]
            B = max(1, min(d, (1 << 28) // hw))
            cum = None
            for st in range(0, d, B):
                en = min(d, st + B)
                blk = 1.0 - soft_all[st:en]
                torch.cumprod(blk, dim=0, out=blk)
                excl = torch.cat([torch.ones_like(blk[:1]), blk[:-1]], dim=0)
                if cum is not None:
                    excl = excl * cum[None]   # carry the prefix product across blocks
                soft_all[st:en] = soft_all[st:en] * excl
                cum = blk[-1].clone() if cum is None else cum * blk[-1]
    if _dbg:
        torch.cuda.synchronize(); print(f"[maskdbg] occlusion: {(_t.perf_counter()-_tm0)*1e3:.1f} ms", flush=True)
        _tm0 = _t.perf_counter()
    if occlusion_norm:
        denom = soft_all.sum(dim=0, keepdim=True)
        soft_all = soft_all / (denom + 1e-8)
    idx = torch.tensor(my_layers, device=soft_all.device)
    if _dbg:
        torch.cuda.synchronize()
        _na1 = torch.cuda.memory_stats()["num_device_alloc"]
        print(f"[maskdbg] norm+idx: {(_t.perf_counter()-_tm0)*1e3:.1f} ms  cudaMallocs this masks call: {_na1-_na0}", flush=True)
    return soft_all[idx]


def _grid_params(optics, hh, ww, pad_extra):
    """Return (ph, pw, pad, crop) for the chosen convolution convention.

    linear_conv  -> 2h x 2w grid, ReflectionPad2d, center crop.
    pad_extra>0  -> (h+2p) x (w+2p) "sized" (partial linear) grid.
    else         -> h x w pure cyclic grid (pad/crop = None).
    """
    if optics.linear_conv:
        ph, pw = 2 * hh, 2 * ww
        pad = nn.ReflectionPad2d((ww // 2, ww // 2, hh // 2, hh // 2))
        crop = (hh // 2, hh // 2 + hh, ww // 2, ww // 2 + ww)
    elif pad_extra > 0:
        ph, pw = hh + 2 * pad_extra, ww + 2 * pad_extra
        pad = nn.ReflectionPad2d((pad_extra, pad_extra, pad_extra, pad_extra))
        crop = (pad_extra, pad_extra + hh, pad_extra, pad_extra + ww)
    else:
        ph, pw, pad, crop = hh, ww, None, None
    return ph, pw, pad, crop


def prebuild_chunk_transfer(optics, my_layers, chunk, ph, pw, hh, ww, pad_extra, linear_conv):
    """Pre-compute the per-chunk H_all (and g_all) transfer cats OUTSIDE the timed
    region (optimization ②).  The transfer functions depend ONLY on the layer index,
    the grid size and the channel wavelength -- NOT on the input image -- so they can
    be computed once and reused for every forward and every repeat.

    Returns a list of (H_all, g_all) tuples, one per chunk, where
      H_all: (Lc,1,ph,pw) complex,  Lc = len(this chunk's layers)
      g_all: scalar complex ones (structural) or (Lc,1,ph,pw).
    """
    packs = []
    for s in range(0, len(my_layers), chunk):
        idx = my_layers[s:s + chunk]
        pair_list = []
        for i in idx:
            if pad_extra > 0 and not linear_conv:
                prop_z = -(FIRST_Z + DELTA_Z * i)
                pair_list.append(build_custom_transfer(optics, prop_z, ph, pw, hh, ww))
            else:
                # Compute the per-layer (s, g) DIRECTLY via precal_h WITHOUT
                # populating optics._backward_layer_cache.  This function only
                # exists to build the concatenated packs consumed by the fused
                # timed path (the layer cache is never read afterwards), and
                # caching every layer duplicates GPU memory -- on the 2x-grid
                # 4k lc=1 case each layer is ~265 MB complex, so 70 layers x
                # (cache + pack) x 3 channels OOMs an 80 GB card.  (build_optics
                # uses fixed band_limit_mode="hard", where get_backward_layer_
                # transfer is exactly precal_h(prop_z=-(first_z+delta_z*i)).)
                prop_z = -(optics.first_z + optics.delta_z * i)
                pair_list.append(optics.precal_h(prop_z=prop_z))
        H_all = torch.cat([p[0] for p in pair_list], dim=0)
        # ZCODE (fftshift folding): even-sized grid => FFT(ifftshift(x)) =
        # (-1)^(kx+ky) * FFT(x).  Pre-fold the exact +-1 sign into H (no
        # rounding: sign flip of a complex64 is exact), then drop the per-frame
        # full-tensor ifftshift roll (70 layers x 3 channels ~ 27ms at 4k70).
        # fold900_check: ZC_NO_FOLD=1 restores the pre-fold runtime ifftshift
        # as the paired-A/B reference arm (identical code otherwise).
        ky, kx = torch.meshgrid(torch.arange(H_all.shape[-2], device=H_all.device),
                                torch.arange(H_all.shape[-1], device=H_all.device),
                                indexing="ij")
        if _ZC_FOLD:
            H_all = H_all * torch.where(((kx + ky) % 2) == 0,
                                        1.0 + 0j, -1.0 + 0j).to(H_all.dtype)
        if USE_STRUCTURAL:
            g_all = torch.tensor(1.0, dtype=torch.complex64).to(H_all.device)
        else:
            g_all = torch.cat([p[1] for p in pair_list], dim=0)
        if _ZC_R2C:
            # Half-spectrum packs: Hh = positive-frequency half of the folded H,
            # Hb(r, m) = conj(H(PR(r), pw-m)) for m in 1..pw/2-1 (zeros at DC and
            # Nyquist) so the negative-frequency half of the layer sum is a
            # second half-grid product (see channel_S_r2c).  Stacked along a new
            # leading dim so ONE broadcast multiply + layer reduction computes
            # both partial sums (2.3x faster than the per-layer loop; the
            # reduction order changes -> roundoff-level diff, same class as the
            # r2c transform itself).  Same total bytes as the full H_all it
            # replaces.
            ph_g, pw_g = H_all.shape[-2:]
            if pw_g % 2:
                raise RuntimeError("ZC_FFT_R2C requires an even grid width")
            half_g = pw_g // 2 + 1
            Hh = H_all[..., :half_g]
            Hb = torch.zeros_like(Hh)
            pr = _pr_rows(ph_g, H_all.device)
            Hb[..., 1:half_g - 1] = torch.conj(
                H_all.index_select(2, pr)[..., half_g:].flip(-1))
            packs.append((torch.stack([Hh.squeeze(1), Hb.squeeze(1)]),))
        else:
            packs.append((H_all, g_all))
        # The fused path copies each layer's (h_s, h_g) into the H_all cat, so the
        # per-layer tensors held in build_custom_transfer's cache are dead weight.
        # Each layer's key (wavelength, prop_z, ph, pw) is unique within a channel,
        # so the cache never yields a reuse hit here -- it only duplicates ~6.4 GB
        # (complex64 2640x4320) per channel and OOMs once all 3 channels stack up.
        # Drop the cache refs so the individual layer tensors are freed and only the
        # concatenated packs stay resident.
        _CUSTOM_TF_CACHE.clear()
    return packs


def channel_S(full_field, packs, soft_all, grid, layer_phase=None):
    """One colour channel, all repeats batched into the leading batch dim (④).

    full_field: (R,1,H,W) complex (R = repeat count).
    packs:      list of (H_all, g_all) from prebuild_chunk_transfer (② cached).
    soft_all:   (N,1,H,W) wavelength-independent soft masks.
    grid:       (ph,pw,pad,crop).
    layer_phase: optional (N,) complex per-depth-layer phase (my_layers order).
                 Multiplying each layer's contribution by a phase that is constant
                 over that depth plane but random ACROSS planes decorrelates the
                 coherent cross-plane ghost interference that paints the depth-
                 silhouette halo, while leaving the within-plane image coherence
                 (and hence detail) untouched.

    Returns S: (R,1,ph,pw) complex = the frequency-domain partial sum for this
    channel over this rank's layers (before the cross-rank all_reduce + IFFT).
    """
    ph, pw, pad, crop = grid
    S = None
    off = 0
    per_frame_soft = (soft_all.dim() == 5)   # ZCODE: (Lc,B,1,H,W) multi-frame masks
    for H_all, g_all in packs:
        Lc = H_all.shape[0]
        soft_c = soft_all[off:off + Lc].to(full_field.dtype)      # (Lc,1,H,W) or (Lc,B,1,H,W)
        ph_chunk = (layer_phase[off:off + Lc].view(1, Lc, 1, 1, 1).to(full_field.dtype)
                    if layer_phase is not None else None)
        off += Lc
        if per_frame_soft:
            # (B,Lc,1,H,W): each frame uses its OWN soft mask for layer Lc
            field_all = (soft_c.permute(1, 0, 2, 3, 4) * full_field.unsqueeze(1))
        else:
            # (1,Lc,1,H,W) * (R,1,1,H,W) -> (R,Lc,1,H,W)
            field_all = soft_c.unsqueeze(0) * full_field.unsqueeze(2)
        if ph_chunk is not None:
            field_all = field_all * ph_chunk
        if pad is not None:
            # ReflectionPad2d only accepts 4D input; fold R*Lc into the batch dim.
            R, Lc = field_all.shape[0], field_all.shape[1]
            field_all = field_all.reshape(R * Lc, 1, *field_all.shape[-2:])  # (R*Lc,1,H,W)
            field_all = pad(field_all)                            # (R*Lc,1,ph,pw)
            field_all = field_all.reshape(R, Lc, 1, *field_all.shape[-2:])   # (R,Lc,1,ph,pw)
        # ZCODE (fftshift folding): ifftshift phase lives in H now.
        if _ZC_LAYER_FFT_REF:
            # Quality acceptance only: independent FFT calls, followed by the
            # same stacked spectrum reduction as the batched arm.  The extra
            # concatenation makes this arm unsuitable for production timing.
            if per_frame_soft:
                raise RuntimeError("ZC_LAYER_FFT_REF supports single-frame quality runs only")
            U_parts = []
            for j in range(Lc):
                field_j = field_all[:, j:j + 1]
                if _ZC_FOLD:
                    U_j = torch.fft.fftn(field_j, dim=(-2, -1), norm="ortho")
                else:
                    U_j = torch.fft.fftn(torch.fft.ifftshift(field_j, dim=(-2, -1)),
                                         dim=(-2, -1), norm="ortho")
                U_parts.append(U_j)
            U = torch.cat(U_parts, dim=1)
        elif _ZC_FOLD:
            U = torch.fft.fftn(field_all, dim=(-2, -1), norm="ortho")
        else:
            U = torch.fft.fftn(torch.fft.ifftshift(field_all, dim=(-2, -1)),
                               dim=(-2, -1), norm="ortho")
        # In structural mode g_all is the scalar complex 1.0 (see prebuild_chunk_transfer),
        # so multiplying by it is an IEEE no-op.  Skipping it drops one full-tensor
        # elementwise multiply on the (R,Lc,ph,pw) spectrum per chunk.  Beware: keep the
        # multiply in non-structural mode where g_all is a real per-layer factor.
        if USE_STRUCTURAL:
            contrib = (U * H_all.unsqueeze(0)).sum(dim=1)         # (R,1,ph,pw)
        else:
            contrib = (U * H_all.unsqueeze(0) * g_all).sum(dim=1) # (R,1,ph,pw)
        S = contrib if S is None else S + contrib
        del field_all, U
    return S


# ZC_FFT_COMPILE: torch.compile (inductor) fusion of the field build + reflection
# pad in channel_S_r2c.  Inductor decomposes the reflect pad and fuses the
# soft*amp multiply into the pad writes: one kernel instead of two, measured
# 5.1 -> 2.1 ms/chunk at the 4k grid and BIT-EXACT vs eager (verified).
# Compile happens on the first (untimed warm-up) frame; failures fall back to
# the eager path.
_ZC_FFT_COMPILE = os.environ.get("ZC_FFT_COMPILE", "1") == "1"
_FUSED_BUILD_FNS = {}


def _get_fused_build(per_frame, pad_tuple, dev):
    key = (per_frame, pad_tuple, str(dev))
    fn = _FUSED_BUILD_FNS.get(key)
    if fn is not None or key in _FUSED_BUILD_FNS:
        return _FUSED_BUILD_FNS.get(key)
    import torch.nn.functional as TF

    if per_frame:
        # soft (Lc,1,H,W) per frame slice arrives as (Lc,B,1,H,W) already
        # permuted by the caller; keep a uniform (B,Lc,H,W) contract instead.
        def _f(s, a):                      # s (B,Lc,H,W), a (B,1,H,W)
            x = s * a.unsqueeze(1)
            b_, l_ = x.shape[0], x.shape[1]
            y = TF.pad(x.reshape(b_ * l_, 1, *x.shape[-2:]), pad_tuple, mode="reflect")
            return y.reshape(b_, l_, *y.shape[-2:])
    else:
        def _f(s, a):                      # s (1,Lc,H,W), a (R,H,W)
            x = s * a.unsqueeze(1)
            b_, l_ = x.shape[0], x.shape[1]
            y = TF.pad(x.reshape(b_ * l_, 1, *x.shape[-2:]), pad_tuple, mode="reflect")
            return y.reshape(b_, l_, *y.shape[-2:])

    out = _f
    if _ZC_FFT_COMPILE:
        try:
            out = torch.compile(_f)
        except Exception as _exc:  # pragma: no cover
            print(f"[WARN] torch.compile unavailable ({_exc}) -> eager build+pad",
                  file=sys.stderr)
    _FUSED_BUILD_FNS[key] = out
    return out


def channel_S_r2c(amp_fields, packs, soft_all, grid, layer_phase=None):
    """Real-input half-spectrum variant of channel_S (ZC_FFT_R2C=1).

    amp_fields: (R,1,H,W) REAL amplitude fields (the complex u differs from it
    only by the constant init phase, folded into `alpha` at assembly, and per-
    layer random phases, applied here as spectrum scalars).
    packs:      list of (Hs,) with Hs = stack([Hh, Hb]) (2, Lc, ph, half).
    Returns (Sp, Sn): the positive- and negative-half partial sums, each
    (R, ph, pw//2+1) complex, to be reduced and assembled by the caller.

    The two half-grid products run as ONE broadcast multiply + layer reduction
    (F read once, two kernels' worth of small-kernel launch overhead gone);
    measured 1.6x faster than the per-layer loop at the 4k grid.  The reduction
    order changes (tree vs sequential), a roundoff-level diff of the same
    class as the r2c transform itself.  The field build + reflection pad run
    as one inductor-fused kernel (bit-exact, see _get_fused_build).
    """
    ph, pw, pad, crop = grid
    half = pw // 2 + 1
    Sp = None
    Sn = None
    off = 0
    per_frame_soft = (soft_all.dim() == 5)   # (Lc,B,1,H,W) multi-frame masks
    pad_tuple = None
    fused_build = None
    if pad is not None:
        ppx = ph - soft_all.shape[-2]
        ppy = pw - soft_all.shape[-1]
        pad_tuple = (ppy // 2, ppy // 2, ppx // 2, ppx // 2)
        fused_build = _get_fused_build(False, pad_tuple, amp_fields.device)
    for (Hs,) in packs:
        Lc = Hs.shape[1]
        soft_c = soft_all[off:off + Lc].to(amp_fields.dtype)
        off += Lc
        if per_frame_soft:
            # frame-batch path keeps the eager v2 structure (the compiled
            # per-frame variant measured pathological recompile behaviour in
            # the B>1 bench; B=1 production never reaches this branch).
            field_all = soft_c.permute(1, 0, 2, 3, 4) * amp_fields.unsqueeze(1)
            if pad is not None:
                B_, L_ = field_all.shape[0], field_all.shape[1]
                field_all = pad(field_all.reshape(B_ * L_, 1, *field_all.shape[-2:]))
                field_all = field_all.reshape(B_, L_, ph, pw)
            else:
                field_all = field_all.reshape(field_all.shape[0], field_all.shape[1],
                                              *field_all.shape[-2:])        # (B,Lc,H,W)
        elif pad is not None:
            # inductor-fused build+pad (bit-exact; falls back to eager mul+pad)
            s = soft_c.squeeze(1).unsqueeze(0).contiguous()                 # (1,Lc,H,W)
            field_all = fused_build(s, amp_fields.squeeze(1))               # (R,Lc,ph,pw)
        else:
            field_all = soft_c.unsqueeze(0) * amp_fields.unsqueeze(2)       # REAL (R,Lc,1,H,W)
            field_all = field_all.reshape(field_all.shape[0], field_all.shape[1],
                                          *field_all.shape[-2:])            # (R,Lc,H,W)
        # No ifftshift roll (fold lives in H) and no norm (backward/backward
        # round-trips to the identity exactly like ortho/ortho).
        F = torch.fft.rfft2(field_all, dim=(-2, -1))                   # (R,Lc,ph,half)
        del field_all
        if layer_phase is not None:
            lp = layer_phase[off - Lc:off].view(1, -1, 1, 1).to(F.dtype)
            F2 = torch.stack([F * lp, F * torch.conj(lp)], dim=0)      # (2,R,Lc,..)
            del F
        else:
            F2 = F.unsqueeze(0)                                         # (1,R,Lc,..)
        P = (F2 * Hs.unsqueeze(1)).sum(dim=2)                           # (2,R,ph,half)
        del F2
        if Sp is None:
            Sp, Sn = P[0], P[1]
        else:
            Sp = Sp + P[0]
            Sn = Sn + P[1]
        del P
    return Sp, Sn


def fused_direct_sum_multi_r2c(all_fields, all_packs, soft_all, grid, layer_phase=None):
    """Half-spectrum fused direct_sum (ZC_FFT_R2C=1); same contract as
    fused_direct_sum_multi.  all_fields carry REAL amplitudes.  The all_reduce
    moves the two HALF grids (half the bytes of the full spectrum); the final
    assembly rebuilds the full spectrum per channel and ONE batched ifftn
    covers all channels and repeats."""
    halves = [channel_S_r2c(f, packs, soft_all, grid, layer_phase)
              for f, packs in zip(all_fields, all_packs)]
    Sp_cat = torch.stack([h[0] for h in halves], dim=0)      # (3,R,ph,half)
    Sn_cat = torch.stack([h[1] for h in halves], dim=0)
    both = torch.stack([Sp_cat, Sn_cat], dim=0)              # (2,3,R,ph,half)
    del Sp_cat, Sn_cat, halves
    dist.all_reduce(both, op=dist.ReduceOp.SUM)

    ph, pw, pad, crop = grid
    half = pw // 2 + 1
    pr = _pr_rows(ph, both.device)
    # Global constant init phase (init_phs=0 -> exactly 1, a no-op).
    alpha = torch.exp(torch.tensor(1j * torch.pi * float(Hyperparams.init_phs),
                                   dtype=torch.complex64, device=both.device))
    neg = torch.conj(both[1].index_select(-2, pr)[..., 1:half - 1].flip(-1))
    S = (torch.cat([both[0] * alpha, neg * alpha], dim=-1)
         .unsqueeze(2))                                      # (3,R,1,ph,pw)
    u = torch.fft.ifftshift(torch.fft.ifftn(S, dim=(-2, -1)), dim=(-2, -1))
    if crop is not None:
        u = u[..., crop[0]:crop[1], crop[2]:crop[3]]
    return [u[ch] for ch in range(u.shape[0])]


def fused_direct_sum_multi(all_fields, all_packs, soft_all, grid, layer_phase=None):
    """Optimized fused direct_sum for a whole colour image (single forward).

    * ②  transfer cats are pre-computed (all_packs) outside the timed region.
    * ④  all repeats are batched into the leading dim of each channel's field.
    * ①  the three channels' partial sums are stacked and reduced with ONE
         all_reduce instead of three separate per-channel reductions.
    *    each channel still needs exactly one IFFT afterwards.

    all_fields: list of three (R,1,H,W) complex fields (one per channel).
    all_packs:  list of three chunk-pack lists (one per channel).
    soft_all:   (N,1,H,W) shared.
    grid:       (ph,pw,pad,crop) shared (linear_conv same across channels).
    layer_phase: optional (N,) complex per-depth-layer phase, passed to channel_S.

    Returns a list of three u_slm, each (R,1,H,W) complex.

    fold900_check ZC_RAWPAD=1: per-layer reference on the SAME padded grid and
    the SAME packs/masks — per layer pad -> FFT -> xH_j -> IFFT -> crop, sum in
    the TIME domain. The only difference to the fused arm is the synthesis
    structure (N IFFTs + time-domain sum vs frequency sum + 1 IFFT)."""
    if _ZC_R2C:
        # ZC_FFT_R2C real path: all_fields must already carry REAL amplitudes
        # (see run_once / run_production_batch).
        return fused_direct_sum_multi_r2c(all_fields, all_packs, soft_all, grid,
                                          layer_phase)
    if os.environ.get("ZC_RAWPAD", "0") == "1":
        if soft_all.dim() == 5:            # (N,B,1,H,W) batched stacking
            soft_all = soft_all[:, 0]
        ph, pw, pad, crop = grid
        S_list = []
        for f, packs in zip(all_fields, all_packs):
            u_sum = None
            off = 0
            for H_all, _g_all in packs:
                Lc = H_all.shape[0]
                for j in range(Lc):
                    field = soft_all[off + j].to(f.dtype).unsqueeze(0) * f  # (B,1,H,W)
                    if layer_phase is not None:
                        field = field * layer_phase[off + j].to(f.dtype)
                    if pad is not None:
                        B = field.shape[0]
                        field = pad(field.reshape(B, 1, *field.shape[-2:]))
                        field = field.reshape(B, 1, ph, pw)
                    U = torch.fft.fftn(torch.fft.ifftshift(field, dim=(-2, -1)),
                                       dim=(-2, -1), norm="ortho")
                    U = U * H_all[j].unsqueeze(0)
                    u = torch.fft.ifftshift(torch.fft.ifftn(U, dim=(-2, -1), norm="ortho"),
                                            dim=(-2, -1))
                    if crop is not None:
                        u = u[..., crop[0]:crop[1], crop[2]:crop[3]]
                    u_sum = u if u_sum is None else u_sum + u
                off += Lc
            S_list.append(u_sum)
        S_cat = torch.stack(S_list, dim=0)      # (3,B,1,H,W)
        dist.all_reduce(S_cat, op=dist.ReduceOp.SUM)
        return [S_cat[ch] for ch in range(S_cat.shape[0])]

    S_list = [channel_S(f, packs, soft_all, grid, layer_phase) for f, packs in zip(all_fields, all_packs)]

    # ① single batched all_reduce across the three colour channels * all repeats.
    S_cat = torch.stack(S_list, dim=0)      # (3,R,1,ph,pw)
    dist.all_reduce(S_cat, op=dist.ReduceOp.SUM)

    ph, pw, pad, crop = grid
    u_list = []
    for ch in range(S_cat.shape[0]):
        u = torch.fft.ifftshift(torch.fft.ifftn(S_cat[ch], dim=(-2, -1), norm="ortho"), dim=(-2, -1))
        if crop is not None:
            u = u[..., crop[0]:crop[1], crop[2]:crop[3]]
        u_list.append(u)
    return u_list


def raw_direct_sum(trainer, optics, full_field, image_depth_slm, my_layers, soft_all=None):
    """ORIGINAL-style direct_sum parallelised: each layer goes through the full
    per-layer FFT+IFFT chain (no frequency fusion, no batching) exactly like the
    sequential reference, then the time-domain fields are all_reduced.

    fold900_check: with soft_all given (the SAME precomputed (soft*occ) masks the
    fused path consumes, built outside the timed region), the only difference to
    the fused arm is the synthesis structure — isolates frequency fusion alone."""
    ones = torch.tensor(1.0, dtype=torch.complex64).to(full_field.device)
    occ_weights = None
    if soft_all is None:
        occ_weights = (trainer._occlusion_weights_from_depth(image_depth_slm, optics.layer_num)
                       if trainer.use_occlusion else None)
    u_sum = None
    for k, i in enumerate(my_layers):
        if soft_all is not None:
            field = soft_all[k].to(full_field.dtype) * full_field
        else:
            v = (optics.layer_num - i - 1) / optics.layer_num
            hard = (image_depth_slm == v)
            soft = trainer._generate_soft_depth_mask(hard).to(full_field.dtype)
            field = soft * full_field
            if occ_weights is not None:
                field = field * occ_weights[i].to(full_field.dtype)
        h_s, h_g = optics.get_backward_layer_transfer(i)
        u_i = optics.prop_asm(h_s, ones if USE_STRUCTURAL else h_g, u0=field)
        u_sum = u_i if u_sum is None else u_sum + u_i
    dist.all_reduce(u_sum, op=dist.ReduceOp.SUM)
    return u_sum


def raw_direct_sum_packs(packs, soft_all, full_field, grid, layer_phase=None):
    """fusion-A/B reference arm: per-layer full propagation (FFT -> H -> IFFT
    per layer, time-domain sum) on the SAME padded grid and the SAME precomputed
    masks / transfer packs as the fused path (channel_S).  Isolates the
    synthesis structure alone: identical math up to floating-point
    reassociation, so quality must track the fused arm to metric noise."""
    _, _, pad, crop = grid
    u_sum = None
    off = 0
    for H_all, _g_all in packs:
        Lc = H_all.shape[0]
        for k in range(Lc):
            field = soft_all[off + k].to(full_field.dtype) * full_field      # (1,1,H,W)
            if layer_phase is not None:
                field = field * layer_phase[off + k]
            if pad is not None:
                field = pad(field)                                           # (1,1,ph,pw)
            if _ZC_FOLD:
                U = torch.fft.fftn(field, dim=(-2, -1), norm="ortho")
            else:
                U = torch.fft.fftn(torch.fft.ifftshift(field, dim=(-2, -1)),
                                   dim=(-2, -1), norm="ortho")
            u_i = torch.fft.ifftshift(
                torch.fft.ifftn(U * H_all[k], dim=(-2, -1), norm="ortho"), dim=(-2, -1))
            u_sum = u_i if u_sum is None else u_sum + u_i
        off += Lc
    if crop is not None:
        u_sum = u_sum[..., crop[0]:crop[1], crop[2]:crop[3]]
    return u_sum


def _make_trainer(optics, aperture_sigma, aperture_kernel=5, use_occlusion=False,
                  aperture_mode=APERTURE_MODE):
    return Trainer(
        optics, optics, None,
        spatial_aperture_mode=aperture_mode,
        spatial_aperture_sigma=aperture_sigma,
        spatial_aperture_kernel=aperture_kernel,
        spatial_aperture_radius=3,
        spatial_aperture_tukey_radius=5,
        spatial_aperture_tukey_transition=0.25,
        spatial_kernel_mode=KERNEL_MODE,
        layer_compositing_mode="direct_sum",
        use_occlusion=use_occlusion,
    )


def run_image(rank, world, backend, use_cuda, device, args, my_layers, img_p, dep_p, Hh, Ww, layers,
              img_sigma=None, pre=None, sigma_wait=0.0, sigma_compute=0.0,
              next_hint=None, frame_local=0):
    """Run the 3-colour-channel direct_sum for ONE image. Returns
    (img_name, avg_psnr, avg_ssim, t_full_color) on rank0 else None.
    img_sigma: auto 模式下由主循环流水线预取的 σ；None 时在函数内同步决策。"""
    if args.variant == "raw":
        return run_image_raw(rank, world, backend, use_cuda, device, args, my_layers,
                             img_p, dep_p, Hh, Ww, layers, img_sigma,
                             sigma_wait, sigma_compute)
    return run_image_fused(rank, world, backend, use_cuda, device, args, my_layers,
                           img_p, dep_p, Hh, Ww, layers, img_sigma, pre,
                           sigma_wait, sigma_compute, next_hint, frame_local)


def run_image_raw(rank, world, backend, use_cuda, device, args, my_layers, img_p, dep_p, Hh, Ww, layers,
                  img_sigma=None, sigma_wait=0.0, sigma_compute=0.0):
    """ORIGINAL-style per-layer path: each channel, each repeat does its own
    all_reduce. Kept as the `raw` reference (per-layer FFT+IFFT, no fusion)."""
    img_name = os.path.splitext(os.path.basename(img_p))[0]
    out_sub = os.path.join(args.outdir, img_name)
    thick = TOTAL_Z_MM / layers
    if rank == 0:
        os.makedirs(out_sub, exist_ok=True)

    # Per-image adaptive soft-aperture sigma (only in auto mode).
    # ZCODE: the sigma decision is part of the measured encoding loop.  A
    # prefetched value costs only its residual wait (sigma_wait); otherwise
    # (--sigma-serial, or prefetch miss) the frame pays the full synchronous
    # decision time.
    t_sigma = float(sigma_wait)
    if img_sigma is None:
        _ts = time.perf_counter()
        img_sigma = _resolve_sigma(img_p, dep_p, args, img_sigma, Hh, Ww, layers)
        t_sigma = time.perf_counter() - _ts
        sigma_compute = t_sigma
        _LAST_SIGMA["serial"] = True
    else:
        _LAST_SIGMA["serial"] = False
    _LAST_SIGMA["wait"] = float(sigma_wait)
    _LAST_SIGMA["compute"] = float(sigma_compute)

    all_res = {}
    t_color = {}
    # TPN pure-phase encoder: SLM can only modulate phase, so encode u_slm -> phase.
    phs_net = load_phase_model(args.tpn_model, device=device) if (args.tpn_model and rank == 0) else None

    shared_soft = None  # wavelength-independent soft masks, computed once (B channel)
    zc_grid = None      # fusion-A/B: padded grid shared across channels (ZC_RAW_PACKS)
    for ch_idx, ch_name in enumerate(CHANNEL_NAMES):
        optics = build_optics(ch_idx, layers, Hh, Ww, linear_conv=bool(args.linear_conv),
                              band_limit_mode=args.band_limit_mode, band_transition=args.band_transition,
                              band_sigma=args.band_sigma, band_order=args.band_order)
        trainer = _make_trainer(optics, img_sigma, args.aperture_kernel, use_occlusion=args.occlusion,
                                aperture_mode=args.aperture_mode)
        attach_spatial_band(trainer, dep_p, Hh, Ww, args)
        img_gray, image_amp_slm, image_depth_slm, _u, image_ints_ts = load_input(optics, img_p, dep_p)

        if shared_soft is None:
            shared_soft = build_shared_masks(trainer, optics, image_depth_slm, my_layers,
                                             occlusion=args.occlusion,
                                             occlusion_norm=args.occlusion_norm)

        # Pre-warm per-rank transfer functions OUTSIDE the timed region.
        # fusion-A/B (ZC_RAW_PACKS): the prebuilt packs replace this cache
        # (same precal_h, chunk-split) and spare its ~6.4 GB/channel duplication.
        packs = None
        if _ZC_RAW_PACKS:
            if zc_grid is None:
                zc_grid = _grid_params(optics, Hh, Ww, args.pad_extra)
            packs = prebuild_chunk_transfer(optics, my_layers, args.chunk, zc_grid[0], zc_grid[1],
                                            Hh, Ww, args.pad_extra, bool(args.linear_conv))
        else:
            for i in my_layers:
                optics.get_backward_layer_transfer(i)

        if args.verify and rank == 0:
            u_ref = trainer._build_direct_sum_field(
                _u, image_depth_slm, layers, optics, use_structural=USE_STRUCTURAL,
            )

        def run_once():
            if _ZC_RAW_PACKS:
                return raw_direct_sum_packs(packs, shared_soft, _u, zc_grid)
            return raw_direct_sum(trainer, optics, _u, image_depth_slm, my_layers,
                                  soft_all=shared_soft)

        if args.warmup:
            run_once()
            torch.cuda.synchronize() if use_cuda else None
            dist.barrier()

        dist.barrier()
        torch.cuda.synchronize() if use_cuda else None
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            u_slm = run_once()
        torch.cuda.synchronize() if use_cuda else None
        dist.barrier()
        t_ch = (time.perf_counter() - t0) / args.repeat

        # fusion-A/B: match the fused production convention — normalise the SLM
        # field by its global max modulus BEFORE the TPN/eval (the fused path
        # does the same outside its timed region; synthesis timing unaffected).
        u_slm = u_slm / torch.max(torch.abs(u_slm))

        if args.verify and rank == 0:
            rel = float((u_slm - u_ref).abs().mean() / (u_ref.abs().mean() + 1e-12))
            print(f"  [verify] rel_err(fused vs sequential full) = {rel:.2e}")

        if rank == 0:
            fwd_optics = build_optics(ch_idx, layers, Hh, Ww, linear_conv=bool(args.forward_lc),
                                      band_limit_mode=args.band_limit_mode, band_transition=args.band_transition,
                                      band_sigma=args.band_sigma, band_order=args.band_order)
            # TPN encode (warm-up then timed) -> pure-phase hologram. The forward
            # propagation itself is optical (not counted in FPS): only backward +
            # TPN encoding are timed here.
            t_tpn = 0.0
            if phs_net is not None:
                _ = encode_slm_phase(phs_net, fwd_optics, u_slm)
                torch.cuda.synchronize() if use_cuda else None
                ts0 = time.perf_counter()
                phs_slm = encode_slm_phase(phs_net, fwd_optics, u_slm)
                torch.cuda.synchronize() if use_cuda else None
                t_tpn = time.perf_counter() - ts0
            else:
                phs_slm = None
            rec_weights = None
            if args.recon_mode in ("soft", "edge", "softi", "edgei"):
                rec_weights = build_frozen_eval_weights(
                    optics, image_depth_slm, dep_p, Hh, Ww, args)
            rec_img = forward_reconstruct(fwd_optics, u_slm, image_amp_slm, image_depth_slm,
                                          image_ints_ts, phs_slm=phs_slm, depth_weights=rec_weights,
                                          recon_mode=args.recon_mode)
            p, s = psnr(img_gray, rec_img, data_range=255), ssim(img_gray, rec_img, data_range=255)
            t_color[ch_name] = t_ch + t_tpn
            all_res[ch_name] = (p, s, rec_img, t_color[ch_name])
            print(f"  [{img_name}|{ch_name}] world={world} variant={args.variant} t/ch={t_ch:.3f}s "
                  f"t_tpn={t_tpn * 1e3:.2f}ms PSNR={p:.4f} SSIM={s:.4f}")

    if rank == 0:
        t_full_color = float(np.sum([t_color[c] for c in CHANNEL_NAMES]))
        avg_p = float(np.mean([all_res[c][0] for c in CHANNEL_NAMES]))
        avg_s = float(np.mean([all_res[c][1] for c in CHANNEL_NAMES]))
        print(f"  [{img_name}] colour t={t_full_color:.3f}s FPS={1.0 / t_full_color:.3f} "
              f"avgPSNR={avg_p:.4f} avgSSIM={avg_s:.4f}")

        rgb = cv2.merge([all_res[c][2] for c in CHANNEL_NAMES])
        if not NO_RECON:
            cv2.imwrite(os.path.join(out_sub, f"recon_mgpu_w{world}_lc{args.linear_conv}_rgb.png"), rgb)
        with open(os.path.join(out_sub, "summary.txt"), "w", encoding="utf-8") as f:
            f.write(f"backend={backend} world={world} variant={args.variant} device={device}  "
                    f"total_z={TOTAL_Z_MM:.2f}mm layers={layers} thick={thick:.4f}mm\n")
            f.write(f"aperture={args.aperture_mode} sigma={img_sigma} kernel={KERNEL_MODE}  {Hh}x{Ww}\n")
            f.write(f"aperture_spatial={args.aperture_spatial} sigma_hi={args.aperture_sigma_hi} "
                    f"band_thresh={args.aperture_band_thresh} band_dilate={args.aperture_band_dilate} "
                    f"band={'GPU' if _ZC_BAND_GPU else 'CPU'}\n")
            f.write(f"occlusion={args.occlusion} occlusion_norm={args.occlusion_norm} structural={USE_STRUCTURAL}\n")
            f.write(f"tpn={os.path.basename(args.tpn_model) if args.tpn_model else 'none'}\n")
            f.write(f"linear_conv={args.linear_conv} pad_extra={args.pad_extra} input_image = {img_p}\n")
            f.write(f"round-robin: rank{rank} -> layers {my_layers}\n\n")
            f.write(f"colour t={t_full_color:.3f}s (backward+warmup) FPS={1.0 / t_full_color:.3f} "
                    f"avgPSNR={avg_p:.4f} avgSSIM={avg_s:.4f}\n")
            for c in CHANNEL_NAMES:
                f.write(f"  {c}: t={t_color[c]:.3f}s PSNR={all_res[c][0]:.4f} SSIM={all_res[c][1]:.4f}\n")
        print(f"  saved -> {out_sub}")
        return img_name, avg_p, avg_s, t_full_color
    return None


@torch.no_grad()
def run_image_fused(rank, world, backend, use_cuda, device, args, my_layers, img_p, dep_p, Hh, Ww, layers,
                    img_sigma=None, pre=None, sigma_wait=0.0, sigma_compute=0.0,
                    next_hint=None, frame_local=0):
    """OPTIMIZED fused path.

    ② pre-computes the per-chunk H_all/g_all cats outside the timed region;
    ④ batches all repeats into the leading dim (one forward per image);
    ① reduces the three channels' partial sums with a single all_reduce (one
       (3,R,1,ph,pw) reduce instead of 3*R per-channel/per-repeat reduces).
    Each channel still needs exactly one IFFT afterwards.
    """
    img_name = os.path.splitext(os.path.basename(img_p))[0]
    out_sub = os.path.join(args.outdir, img_name)
    thick = TOTAL_Z_MM / layers
    if rank == 0:
        os.makedirs(out_sub, exist_ok=True)

    # Per-image adaptive soft-aperture sigma (only in auto mode).
    # ZCODE: the sigma decision is part of the measured encoding loop.  A
    # prefetched value costs only its residual wait (sigma_wait); otherwise
    # (--sigma-serial, or prefetch miss) the frame pays the full synchronous
    # decision time.
    t_sigma = float(sigma_wait)
    if img_sigma is None:
        _ts = time.perf_counter()
        img_sigma = _resolve_sigma(img_p, dep_p, args, img_sigma, Hh, Ww, layers)
        t_sigma = time.perf_counter() - _ts
        sigma_compute = t_sigma
        _LAST_SIGMA["serial"] = True
    else:
        _LAST_SIGMA["serial"] = False
    _LAST_SIGMA["wait"] = float(sigma_wait)
    _LAST_SIGMA["compute"] = float(sigma_compute)

    # ---- build per-channel CONFIG OUTSIDE the timed region -------------------
    # Only fixed hardware/layer/channel-dependent setup lives here; it is reused
    # for every frame and every repeat, so it is NOT a per-frame cost.
    # ZCODE: with --cache-setup the whole ch_cfg (optics/trainer/packs/fwd_optics)
    # is cached across images keyed by (channel, sigma, geometry, flags) — it is
    # frame-invariant, so this only removes redundant rebuild wall-time.  The
    # per-frame spatial band is attached INSIDE the timed preprocess() instead.
    ch_cfg = []
    grid = None
    grp_key = None
    if args.cache_setup:
        grp_key = (float(img_sigma), layers, Hh, Ww, args.linear_conv, args.pad_extra,
                   args.forward_lc, args.band_limit_mode, args.band_sigma,
                   args.band_order, args.band_transition, args.occlusion,
                   args.chunk, tuple(my_layers))
        if grp_key not in _CHCFG_GRP:
            _CHCFG_GRP.clear()   # sigma switch: drop the old group's packs
            _CHCFG_GRP[grp_key] = True
    for ch_idx, ch_name in enumerate(CHANNEL_NAMES):
        ck = None

        if args.cache_setup:
            ck = (ch_idx, layers, Hh, Ww, float(img_sigma), args.linear_conv,
                  args.pad_extra, args.forward_lc, args.band_limit_mode,
                  args.band_transition, args.band_sigma, args.band_order,
                  args.aperture_mode, args.aperture_kernel, args.occlusion,
                  args.chunk, tuple(my_layers))
            hit = _CHCFG_CACHE.get(ck)
            if hit is not None:
                ch_cfg.append(hit)
                if grid is None:
                    grid = hit["grid"]
                continue
        optics = build_optics(ch_idx, layers, Hh, Ww, linear_conv=bool(args.linear_conv),
                              band_limit_mode=args.band_limit_mode, band_transition=args.band_transition,
                              band_sigma=args.band_sigma, band_order=args.band_order)
        trainer = _make_trainer(optics, img_sigma, args.aperture_kernel, use_occlusion=args.occlusion,
                                aperture_mode=args.aperture_mode)
        # ZCODE: attach_spatial_band moved into the TIMED preprocess() — it is
        # per-frame input-dependent mask construction (depth decode + gradient +
        # dilation + blur).  The trainer itself stays frame-invariant.
        # grid is identical across channels (same linear_conv / Hh / Ww).
        if grid is None:
            grid = _grid_params(optics, Hh, Ww, args.pad_extra)
        # ② pre-compute transfer cats outside the timed region (cached, image-independent).
        packs = prebuild_chunk_transfer(optics, my_layers, args.chunk, grid[0], grid[1],
                                        Hh, Ww, args.pad_extra, bool(args.linear_conv))
        # Evaluation forward ALWAYS uses the correct 2x-grid linear convolution.
        fwd_optics = build_optics(ch_idx, layers, Hh, Ww, linear_conv=bool(args.forward_lc),
                                  band_limit_mode=args.band_limit_mode, band_transition=args.band_transition,
                                  band_sigma=args.band_sigma, band_order=args.band_order)
        entry = dict(name=ch_name, optics=optics, trainer=trainer,
                     packs=packs, fwd_optics=fwd_optics, grid=grid)
        ch_cfg.append(entry)

        if ck is not None:
            # ZCODE: LRU at the SIGMA-GROUP level (all 3 channels together).
            # Keeping one entry per sigma would OOM once several sigmas appear
            # (~22 GB per channel at 4k/70L), so a sigma switch drops the old
            # group first; within a group all channels coexist.  The group
            # check runs once before the channel loop below.
            _CHCFG_CACHE[ck] = entry

    # TPN pure-phase encoder: SLM can only modulate phase, so encode u_slm -> phase.
    # ZCODE: with --cache-setup the weights are loaded once per process.
    phs_net = None
    if args.tpn_model and rank == 0:
        if args.cache_setup and _PHS_NET_CACHE.get("net") is not None:
            phs_net = _PHS_NET_CACHE["net"]
        else:
            phs_net = load_phase_model(args.tpn_model, device=device)
            if args.cache_setup:
                _PHS_NET_CACHE["net"] = phs_net

    # Per-depth-layer phase decorrelation (physical-field fix).  A phase that is
    # constant over each depth plane but random ACROSS planes is multiplied into
    # each layer's contribution to u_slm at synthesis time.  The coherent cross-
    # plane ghost terms that paint the depth-silhouette halo get a random phase
    # difference and decorrelate, while each plane's own field is unchanged in
    # intensity (reconstruction takes |cdot|^2, removing the plane's own constant
    # phase), so the in-focus image and its detail are preserved.  Values in
    # [0, 1] set the random-phase amplitude in units of pi (0 = off, 0.3 is a
    # light spread, 1.0 = fully random per-plane).  Fixed seed -> reproducible.
    layer_phase = None
    if args.layer_phase_rand > 0.0:
        _gen = torch.Generator(device=device).manual_seed(20240907)
        theta = (torch.rand(layers, generator=_gen, device=device) * 2.0 - 1.0) * math.pi * args.layer_phase_rand
        layer_phase = torch.polar(torch.ones(layers, device=device, dtype=theta.dtype), theta)
        if my_layers != list(range(layers)):
            layer_phase = layer_phase[torch.tensor(my_layers, device=device)]

    def preprocess(pre=None):
        """Per-frame input preprocessing + shared soft depth masks.

        Depth is wavelength-independent, so it is read + resize + quantised ONCE
        (not 3x), the 70-bin quantisation is vectorised, and the whole soft-aperture
        blur is batched into a single call -- numerically identical to the original
        load_input + build_shared_masks loop, but far faster.  The result still
        varies per frame, and together with the backward + TPN it makes up the
        whole SLM-encoding cost (the FPS the user measures)."""
        # Depth is wavelength-independent: read + quantise it ONCE (not 3x), build
        # the SLM depth tensor ONCE, and launch the image-independent GPU soft-mask
        # chain FIRST.  The chain only needs the depth, so it runs async on the
        # default CUDA stream while the CPU decodes/resizes/ampps the RGB image in
        # the background; the two workloads are independent so the wall-clock is
        # ~max(CPU image decode, GPU masks) instead of their sum.  Pure reordering
        # of deterministic ops -> bit-exact result.
        prof = _LAST_PRE_PROF
        prof.clear()
        # ZCODE (timed): per-frame spatial sigma band — depth decode + gradient
        # threshold + dilation + gaussian smear on CPU, then a GPU upload and
        # attach to every channel trainer.  This is soft-aperture mask
        # construction, so it belongs to the measured preprocess stage.
        if getattr(args, "fast_pre", False) or pre is not None:
            return _preprocess_fast(pre, ch_cfg, device, my_layers, args, layers,
                                     img_p, dep_p, Hh, Ww, use_cuda)
        tb = time.perf_counter()
        if getattr(args, "aperture_spatial", False):
            band = build_sigma_band_np(dep_p, Hh, Ww, args.aperture_band_thresh,
                                       args.aperture_band_dilate)
            for cfg in ch_cfg:
                cfg["trainer"].set_spatial_sigma_band(band, sigma_hi=args.aperture_sigma_hi)
        prof["band"] = time.perf_counter() - tb
        t0 = time.perf_counter()
        depth_np = _load_depth_shared(dep_p, Hh, Ww, layers)
        prof["depth_cpu"] = time.perf_counter() - t0
        image_depth_slm = torch.Tensor(depth_np).unsqueeze(0).unsqueeze(0).to(device)
        t0 = time.perf_counter()
        shared_soft = batched_shared_masks(ch_cfg[0]["trainer"], ch_cfg[0]["optics"],
                                           image_depth_slm, my_layers,
                                           occlusion=args.occlusion,
                                           occlusion_norm=args.occlusion_norm,
                                           hi_halfres=getattr(args, "fast_mask_hi", False))
        if _PROF and use_cuda:
            torch.cuda.synchronize()
        prof["masks_gpu"] = time.perf_counter() - t0
        # The full RGB image is channel-independent, so decode it ONCE and slice
        # per-channel (identical to re-decoding per channel; saves 2 decodes/frame).
        t0 = time.perf_counter()
        img_full = cv2.imread(img_p)
        ch_input = []
        t_h2d = 0.0
        for cfg in ch_cfg:
            optics = cfg["optics"]
            img = img_full[:, :, optics.channel]
            if img.shape[0] != Hh or img.shape[1] != Ww:
                img = cv2.resize(img, (Ww, Hh))
            image = img.astype(np.float32) / 255.0
            image_amp = np.sqrt(image)
            img_gray = img.astype(np.uint8)
            th = time.perf_counter()
            image_amp_slm = torch.Tensor(image_amp).unsqueeze(0).unsqueeze(0).to(device)
            _u = torch.polar(image_amp_slm, torch.ones_like(image_amp_slm) * torch.pi * Hyperparams.init_phs)
            image_ints_ts = torch.Tensor(np.ascontiguousarray(image_amp ** 2)).unsqueeze(0).unsqueeze(0).to(device)
            t_h2d += time.perf_counter() - th
            if shared_soft is None:
                shared_soft = batched_shared_masks(cfg["trainer"], optics, image_depth_slm, my_layers,
                                                   occlusion=args.occlusion,
                                                   occlusion_norm=args.occlusion_norm)
            ch_input.append(dict(img_gray=img_gray, image_amp_slm=image_amp_slm,
                                 image_depth_slm=image_depth_slm, image_ints_ts=image_ints_ts,
                                 u=_u))
        if _PROF and use_cuda:
            torch.cuda.synchronize()
        prof["img_cpu"] = time.perf_counter() - t0 - t_h2d
        prof["h2d_ops"] = t_h2d
        return shared_soft, ch_input

    def run_once(ch_input, shared_soft):
        # ④ batch all repeats into the leading dim (one forward per image).
        if _ZC_R2C:
            # Real amplitude fields; init phase / layer phase are folded onto
            # the spectrum inside channel_S_r2c / the assembly.
            fields = [ci["image_amp_slm"].expand(args.repeat, -1, -1, -1)
                      for ci in ch_input]
        else:
            fields = [ci["u"].expand(args.repeat, -1, -1, -1) for ci in ch_input]  # (R,1,H,W)
        return fused_direct_sum_multi(fields, [cfg["packs"] for cfg in ch_cfg],
                                      shared_soft, grid, layer_phase)

    global _WARMED_UP
    if args.warmup and not (args.warmup_once and _WARMED_UP):
        _s0, _c0 = preprocess(pre)
        run_once(_c0, _s0)
        torch.cuda.synchronize() if use_cuda else None
        dist.barrier()
        del _s0, _c0
        _WARMED_UP = True
        # ZCODE: the timed preprocess below must pay the full per-frame cost, so
        # drop any band-map entry the warm-up just cached for this depth.
        _BAND_CACHE.clear()

    if args.verify and rank == 0:
        _s0, _c0 = preprocess(pre)
        cs0, ci0 = ch_cfg[0], _c0[0]
        u_ref = cs0["trainer"]._build_direct_sum_field(
            ci0["u"], ci0["image_depth_slm"], layers, cs0["optics"], use_structural=USE_STRUCTURAL,
        )
        del _s0, _c0

    dist.barrier()
    torch.cuda.synchronize() if use_cuda else None
    # Input preprocessing + soft depth masks.  Together with the backward + TPN
    # this is the whole SLM-encoding cost, so time it too (t_pre) and report the
    # encoding-loop FPS alongside the original backward+TPN-only FPS.
    t_pre0 = time.perf_counter()
    pend = _GPUPIPE.get("pending")
    if args.gpu_pipe and pend is not None and pend["key"] == img_name:
        # ZCODE: GPU preprocess for this frame was launched on the side stream
        # at the end of the previous frame; pay only the residual event wait.
        pend["event"].synchronize()
        shared_soft, ch_input = pend["data"]
        t_pre = time.perf_counter() - t_pre0
        _LAST_PRE_PROF.clear()
        _LAST_PRE_PROF["pipe_wait"] = t_pre
        _GPUPIPE["pending"] = None
    else:
        if pend is not None:
            _GPUPIPE["pending"] = None  # stale (sigma switched) -> drop
        shared_soft, ch_input = preprocess(pre)
        torch.cuda.synchronize() if use_cuda else None
        t_pre = time.perf_counter() - t_pre0

    # ── timed: backward synthesis (④ one forward for all repeats, ① all_reduce) ──
    t1 = time.perf_counter()
    u_list = run_once(ch_input, shared_soft)
    torch.cuda.synchronize() if use_cuda else None
    dist.barrier()
    t_back = (time.perf_counter() - t1) / args.repeat
    # Per-frame cost = single-run backward (per repeat).
    t_ch = t_back

    if args.verify and rank == 0:
        rel = float((u_list[0][:1] - u_ref).abs().mean() / (u_ref.abs().mean() + 1e-12))
        print(f"  [verify] rel_err(fused vs sequential full) = {rel:.2e}")

    if rank == 0:
        if os.environ.get("ZC_DUMP_COMPLEX_NPZ", "0") == "1":
            # Acceptance-only raw complex SLM fields; no 8-bit field quantisation.
            np.savez(os.path.join(out_sub, "field_complex.npz"), **{
                cfg["name"].lower(): u_list[k][0, 0].detach().cpu().numpy()
                for k, cfg in enumerate(ch_cfg)})
        all_res = {}
        t_color = {}
        # Depth-soft reconstruction weights (off the timed path; wavelength-independent,
        # depends only on the depth map + trainer, so build once for all channels).
        if args.production:
            # ZCODE production: self-contained encoding path -- TPN warm-up,
            # batched 3-channel encode, optional async hologram save; NO recon,
            # NO PSNR/SSIM, NO recon PNG.  Frames before --warmup-frames are
            # warmup (startup tax) and excluded from steady stats.
            if phs_net is not None:
                u_warm = torch.cat([u_list[k][:1] / torch.max(torch.abs(u_list[k][:1]))
                                    for k in range(len(ch_cfg))], dim=0)
                _ = phs_net(u_warm)
                torch.cuda.synchronize() if use_cuda else None
            steady = frame_local >= max(1, args.warmup_frames)
            ts_now = time.time()
            if steady:
                if _PROD_TS["first"] is None:
                    _PROD_TS["first"] = ts_now
                _PROD_TS["frames"] += 1
            t_tpn_batch = 0.0
            phs3 = None
            if phs_net is not None:
                ts0 = time.perf_counter()
                u3 = torch.cat([u_list[k][:1] / torch.max(torch.abs(u_list[k][:1]))
                                for k in range(len(ch_cfg))], dim=0)
                if _ZC_TPN_PERCH:
                    phs3 = torch.cat([phs_net(u_list[k][:1] / torch.max(torch.abs(u_list[k][:1])))
                                      for k in range(len(ch_cfg))], dim=0)
                else:
                    phs3 = phs_net(u3)
                for k, cfg in enumerate(ch_cfg):
                    phs3[k:k+1] -= cfg["fwd_optics"].phase_grating
                torch.cuda.synchronize() if use_cuda else None
                t_tpn_batch = time.perf_counter() - ts0
            t_full_color = t_ch + t_tpn_batch
            if args.save_holo and phs3 is not None:
                _enqueue_holo_save(os.path.join(out_sub, f"holo_{img_name}.png"), phs3)
            fps_enc = 1.0 / max(t_sigma + t_pre + t_full_color, 1e-9)
            with open(os.path.join(out_sub, "summary.txt"), "w", encoding="utf-8") as f:
                f.write(f"frame_local={frame_local} steady={'Y' if steady else 'N'}\n")
                f.write(f"sigma={img_sigma} t_sigma={t_sigma*1e3:.1f}ms t_pre={t_pre*1e3:.1f}ms "
                        f"backward={t_back*1e3:.1f}ms tpn={t_tpn_batch*1e3:.2f}ms\n")
                f.write(f"t_total={(t_sigma + t_pre + t_full_color)*1e3:.1f}ms "
                        f"FPS_enc={fps_enc:.3f}\n")
            print(f"  [{img_name}] prod steady={'Y' if steady else 'N'} "
                  f"t={(t_sigma + t_pre + t_full_color)*1e3:.1f}ms "
                  f"(sigma={t_sigma:.3f}s pre={t_pre:.3f}s backward={t_back:.3f}s "
                  f"+ tpn {t_tpn_batch*1e3:.2f}ms) FPS_enc={fps_enc:.3f}")
            if steady:
                _PROD_TS["last"] = time.time()
            ts_last = time.time()
            return (img_name, None, None, t_full_color, t_pre, t_sigma,
                    steady, ts_now, ts_last)
        soft_recon_weights = None
        if args.recon_mode in ("soft", "edge", "softi", "edgei"):
            # ZCODE: synthesis masks are released BEFORE building the exact
            # recon weights — the 2.3GB stack is needed by neither at the same
            # time, which keeps 4k70 within a 31GB card.  Weights stay the
            # exact fp32 path; frozen reference weights do not follow ablation switches.
            shared_soft = None
            soft_recon_weights = build_frozen_eval_weights(
                ch_cfg[0]["fwd_optics"], ch_input[0]["image_depth_slm"],
                dep_p, Hh, Ww, args)
        # TPN warm-up on one frame outside the timed block (builds cuDNN plans).
        if phs_net is not None:
            _ = encode_slm_phase(phs_net, ch_cfg[0]["fwd_optics"], u_list[0][:1])
            torch.cuda.synchronize() if use_cuda else None
        # ZCODE (tpn-batch): normalise all three SLM fields first, then run the
        # TPN ONCE on a (3,1,H,W) batch.  Every op inside TPN_R (cat/unshuffle/
        # conv/trig/shuffle) is per-batch-item independent, so this is the same
        # math as three serial forwards; cudnn may pick a different algorithm
        # for batch=3, so per-image PSNR is verified against the serial path in
        # the bench (delta expected at print rounding level).  t_tpn divides ~3x.
        u_norm = {}
        for ch_idx, cfg in enumerate(ch_cfg):
            u_slm = u_list[ch_idx][:1]
            u_norm[ch_idx] = u_slm / torch.max(torch.abs(u_slm))
        if os.environ.get("ZC_DUMP_FIELD"):
            # ZCODE (holo-los debug): dump the pre-TPN complex SLM field per
            # channel: amplitude (max-normalised) + wrapped phase, 8-bit PNG,
            # plus raw complex arrays in an npz.
            _fd = os.environ["ZC_DUMP_FIELD"]
            os.makedirs(_fd, exist_ok=True)
            _img_name = img_name
            for _c, _nm in enumerate(CHANNEL_NAMES):
                _u = u_list[_c][0, 0].detach().float()
                _amp = _u.abs() / (_u.abs().max() + 1e-12)
                cv2.imwrite(os.path.join(_fd, f"field_amp_{img_name}_{_nm.lower()}.png"),
                            (_amp * 255.0).round().to(torch.uint8).cpu().numpy())
                _ph = torch.remainder(_u.angle(), 2 * math.pi)
                cv2.imwrite(os.path.join(_fd, f"field_phase_{img_name}_{_nm.lower()}.png"),
                            (_ph / (2 * math.pi) * 255.0).round().to(torch.uint8).cpu().numpy())
            np.savez_compressed(os.path.join(_fd, f"field_complex_{img_name}.npz"), **{
                f"{_img_name}_{_nm.lower()}": u_list[_c][0, 0].detach().cpu().numpy()
                for _c, _nm in enumerate(CHANNEL_NAMES)})
        phs3 = None
        t_tpn_batch = 0.0
        if phs_net is not None:
            ts0 = time.perf_counter()
            u3 = torch.cat([u_norm[k] for k in range(len(ch_cfg))], dim=0)
            if _ZC_TPN_PERCH:
                phs3 = torch.cat([phs_net(u_norm[k]) for k in range(len(ch_cfg))], dim=0)
            else:
                phs3 = phs_net(u3)
            torch.cuda.synchronize() if use_cuda else None
            t_tpn_batch = time.perf_counter() - ts0
        phs_slm_list = []
        phs_net_list = []  # raw TPN output (pre grating subtraction) = SLM 载入口径
        for ch_idx, cfg in enumerate(ch_cfg):
            ci = ch_input[ch_idx]
            u_slm = u_norm[ch_idx]
            if phs3 is not None:
                phs_net = phs3[ch_idx:ch_idx + 1]
                phs_net_list.append(phs_net)
                # channel-specific carrier grating subtraction (cheap elementwise).
                # 该减除属于【数值仿真口径】（评估/损失用）；【真实 SLM 载入口径】
                # = phs_net（不减），两者不可混用，SLM 文件在下方 ZC_DUMP 块另存。
                phs_slm = phs_net - cfg["fwd_optics"].phase_grating
                phs_slm_list.append(phs_slm)
                t_tpn = t_tpn_batch / len(ch_cfg)
                if os.environ.get("ZC_DUMP_HOLO"):
                    # 辅助口径：网络原始输出（减光栅前）按实际范围线性映射（不 wrap）
                    _p = phs_net[0, 0].detach().float()
                    _p = (_p - _p.min()) / (_p.max() - _p.min() + 1e-12)
                    cv2.imwrite(os.path.join(out_sub, f"phase_senior_{cfg['name'].lower()}.png"),
                                (_p * 255.0).round().to(torch.uint8).cpu().numpy())
            else:
                phs_slm = None
                t_tpn = 0.0
            rec_img = forward_reconstruct(cfg["fwd_optics"], u_slm, ci["image_amp_slm"],
                                          ci["image_depth_slm"], ci["image_ints_ts"], phs_slm=phs_slm,
                                          depth_weights=soft_recon_weights, recon_mode=args.recon_mode)
            if os.environ.get("ZC_DUMP_PLANES"):
                os.environ["ZC_DUMP_PLANES_TAG"] = f"{img_name}_{cfg['name']}_phase"
                _ = forward_reconstruct(cfg["fwd_optics"], u_slm, ci["image_amp_slm"],
                                        ci["image_depth_slm"], ci["image_ints_ts"], phs_slm=phs_slm,
                                        depth_weights=soft_recon_weights, recon_mode=args.recon_mode)
            if os.environ.get("ZC_COMPLEX_RECON"):
                # 复振幅场的逐层重建（振幅+相位一起传播，TPN 编码前）
                os.environ["ZC_DUMP_PLANES_TAG"] = f"{img_name}_{cfg['name']}_complex"
                _ = forward_reconstruct(cfg["fwd_optics"], u_norm[ch_idx], ci["image_amp_slm"],
                                        ci["image_depth_slm"], ci["image_ints_ts"], phs_slm=None,
                                        depth_weights=soft_recon_weights, recon_mode=args.recon_mode)
            p, s = psnr(ci["img_gray"], rec_img, data_range=255), ssim(ci["img_gray"], rec_img, data_range=255)
            t_color[cfg["name"]] = t_ch / len(CHANNEL_NAMES) + t_tpn
            all_res[cfg["name"]] = (p, s, rec_img, t_color[cfg["name"]])
            print(f"  [{img_name}|{cfg['name']}] world={world} variant={args.variant} "
                  f"t/ch={t_ch:.3f}s t_tpn={t_tpn * 1e3:.2f}ms "
                  f"PSNR={p:.4f} SSIM={s:.4f}")

        if os.environ.get("ZC_DUMP_HOLO") and phs_net_list:
            # ============ 两种口径显式区分（2026-10-12） ============
            # 【真实 SLM 载入口径】phase_{ch}.png = TPN 网络原始输出（不减光栅），
            #   与参考实现的 Trainer.predict 存盘逐字一致，经物理验证可直接加载。
            # 【数值仿真口径】phase_sim_{ch}.png = 网络输出 − phase_grating（= 上面
            #   馈入 forward_reconstruct 的 phs_slm_list，论文 PSNR/SSIM 以此计算）。
            # 两者相差一个"隔行 ±1"（隔行 π）调制，物理上不等价。
            for _c, _nm in enumerate(CHANNEL_NAMES):
                _p = phs_net_list[_c][0, 0].detach().float()
                _p = torch.remainder(_p - _p.mean() + math.pi, 6.283185307179586)
                _u8 = (_p / 6.283185307179586 * 255.0).round().to(torch.uint8).cpu().numpy()
                cv2.imwrite(os.path.join(out_sub, f"phase_{_nm.lower()}.png"), _u8)
                _s = phs_slm_list[_c][0, 0].detach().float()
                _s = torch.remainder(_s - _s.mean() + math.pi, 6.283185307179586)
                _s8 = (_s / 6.283185307179586 * 255.0).round().to(torch.uint8).cpu().numpy()
                cv2.imwrite(os.path.join(out_sub, f"phase_sim_{_nm.lower()}.png"), _s8)
            _u16 = (torch.stack([torch.remainder(_p[0, 0].detach().float(), 6.283185307179586)
                                  for _p in phs_net_list], dim=-1)
                    / 6.283185307179586 * 65535.0).round().to(torch.uint16
                    ).contiguous().cpu().numpy()  # (H,W,3)
            cv2.imwrite(os.path.join(out_sub, "holo_rgb16.png"), _u16)
            with open(os.path.join(out_sub, "README_holo_convention.txt"), "w",
                      encoding="utf-8") as _f:
                _f.write(
                    "全息图文件口径说明（2026-10-12）\n"
                    "================================\n"
                    "phase_b/g/r.png      真实 SLM 载入口径：TPN 网络原始输出（不减光栅），\n"
                    "                     ((phi-mean+pi) mod 2pi)/2pi*255，与参考实现的\n"
                    "                     Trainer.predict 存盘逐字一致；物理实验/演示用这组。\n"
                    "phase_sim_b/g/r.png  数值仿真口径：网络输出 − phase_grating（减光栅）后同式\n"
                    "                     存盘，仅用于数值评估（论文 PSNR/SSIM 以该相位计算），勿上 SLM。\n"
                    "holo_rgb16.png       三通道 16bit 主档，内容为 SLM 口径（mod 2pi 高精度版）。\n"
                    "两种口径相差一个\"隔行 ±1\"（隔行 π）调制：2026-10-12 之前导出的旧库\n"
                    "phase_*.png 实为仿真口径，SLM 载入重建模糊，需改用本目录的 phase_*.png。\n")
        t_full_color = float(np.sum([t_color[c] for c in CHANNEL_NAMES]))
        t_tpn_total = float(np.sum([t_color[c] - t_ch / len(CHANNEL_NAMES) for c in CHANNEL_NAMES]))
        avg_p = float(np.mean([all_res[c][0] for c in CHANNEL_NAMES]))
        avg_s = float(np.mean([all_res[c][1] for c in CHANNEL_NAMES]))
        if os.environ.get("ZC_QUALITY_JSON", "0") == "1":
            import json
            with open(os.path.join(out_sub, "quality.json"), "w", encoding="utf-8") as qf:
                json.dump({
                    "image": img_name,
                    "psnr": avg_p,
                    "ssim": avg_s,
                    "channels": {c: {"psnr": all_res[c][0], "ssim": all_res[c][1]}
                                 for c in CHANNEL_NAMES},
                    "fft_r2c": _ZC_R2C,
                    "layer_fft_reference": _ZC_LAYER_FFT_REF,
                    "fft_fold": _ZC_FOLD,
                    "fft_compile": _ZC_FFT_COMPILE,
                    "sigma_s": float(img_sigma),
                    "sigma_hi": args.aperture_sigma_hi,
                    "band_thresh": args.aperture_band_thresh,
                    "band_dilate": args.aperture_band_dilate,
                    "aperture_kernel": args.aperture_kernel,
                    "frozen_eval": "soda_frozen_q_v1",
                }, qf, indent=1)
        # FPS_orig = backward+TPN only (the original reported metric).
        fps_orig = 1.0 / max(t_full_color, 1e-9)
        # FPS_enc = input preprocessing (image decode/resize/amp, depth
        # quantisation, spatial band + soft/occlusion mask build) + backward + TPN.
        # ZCODE: this is the headline FPS — per the goal, preprocess is now part
        # of the timed encoding loop.  The reconstruction forward is optical.
        fps_enc = 1.0 / max(t_sigma + t_pre + t_full_color, 1e-9)
        print(f"  [{img_name}] colour t={t_full_color:.3f}s "
              f"(sigma={t_sigma:.3f}s pre={t_pre:.3f}s backward={t_back:.3f}s + tpn {t_tpn_total * 1e3:.2f}ms) "
              f"FPS_enc(sigma+pre+back+tpn)={fps_enc:.3f}  FPS_orig(back+tpn)={fps_orig:.3f} "
              f"avgPSNR={avg_p:.4f} avgSSIM={avg_s:.4f}")

        rgb = cv2.merge([all_res[c][2] for c in CHANNEL_NAMES])
        if not NO_RECON:
            cv2.imwrite(os.path.join(out_sub, f"recon_mgpu_w{world}_lc{args.linear_conv}_rgb.png"), rgb)
        with open(os.path.join(out_sub, "summary.txt"), "w", encoding="utf-8") as f:
            f.write(f"backend={backend} world={world} variant={args.variant} device={device}  "
                    f"total_z={TOTAL_Z_MM:.2f}mm layers={layers} thick={thick:.4f}mm\n")
            f.write(f"aperture={args.aperture_mode} sigma={img_sigma} kernel={KERNEL_MODE}  {Hh}x{Ww}\n")
            f.write(f"aperture_spatial={args.aperture_spatial} sigma_hi={args.aperture_sigma_hi} "
                    f"band_thresh={args.aperture_band_thresh} band_dilate={args.aperture_band_dilate} "
                    f"band={'GPU' if _ZC_BAND_GPU else 'CPU'}\n")
            f.write(f"occlusion={args.occlusion} structural={USE_STRUCTURAL}\n")
            f.write(f"tpn={os.path.basename(args.tpn_model) if args.tpn_model else 'none'}\n")
            f.write(f"linear_conv={args.linear_conv} pad_extra={args.pad_extra} input_image = {img_p}\n")
            f.write(f"round-robin: rank{rank} -> layers {my_layers}\n\n")
            # ZCODE: the FIRST FPS= line is the inclusive metric
            # (sigma+pre+back+tpn) so downstream parsers regexing FPS= pick it up.
            f.write(f"colour t={t_full_color:.3f}s (sigma={t_sigma:.3f}s pre={t_pre:.3f}s backward={t_back:.3f}s + "
                    f"tpn={t_tpn_total:.3f}s) FPS={fps_enc:.3f} avgPSNR={avg_p:.4f} avgSSIM={avg_s:.4f}\n")
            f.write(f"FPS_orig(back+tpn)={fps_orig:.3f}  (excludes sigma decision and preprocessing; "
                    f"reconstruction forward is optical and untimed)\n")
            f.write(f"sigma: wait={_LAST_SIGMA['wait'] * 1e3:.1f}ms compute={_LAST_SIGMA['compute'] * 1e3:.1f}ms "
                    f"serial={_LAST_SIGMA['serial']}\n")
            if _LAST_PRE_PROF:
                f.write("pre breakdown: "
                        + " ".join(f"{k}={v * 1e3:.1f}ms" for k, v in _LAST_PRE_PROF.items())
                        + f" (pre_total={t_pre * 1e3:.1f}ms)\n")
            for c in CHANNEL_NAMES:
                f.write(f"  {c}: t={t_color[c]:.3f}s PSNR={all_res[c][0]:.4f} SSIM={all_res[c][1]:.4f}\n")
        print(f"  saved -> {out_sub}")
        # ZCODE (--gpu-pipe): while this frame's result is being saved, launch
        # the next frame's GPU preprocess on the side stream (same-sigma frames
        # reuse the cached ch_cfg objects; different sigma skips the pipe).
        if args.gpu_pipe and next_hint is not None:
            n_sigma = next_hint.get("sigma")
            cached = n_sigma is not None and any(
                ck is not None and ck[4] == float(n_sigma) for ck in _CHCFG_CACHE)
            if cached:
                _launch_gpu_pipe(next_hint["key"], next_hint["pre"], ch_cfg,
                                 device, my_layers, args, layers)
        # ZCODE: 5th/6th elements = t_pre / t_sigma for inclusive global averages.
        return img_name, avg_p, avg_s, t_full_color, t_pre, t_sigma
    return None


@torch.no_grad()
def run_production_batch(rank, device, args, my_layers, ch_cfg, grid, phs_net,
                         layers, Hh, Ww, frames, steady_all):
    """ZCODE multi-frame batch: encode `frames` (list of dicts with name/pre)
    in ONE batched backward + ONE batched TPN.  Each frame keeps its OWN soft
    mask stack (soft (L,B,1,H,W)) -- frames are independent so batching is pure
    execution structure.  Returns per-frame result tuples (production)."""
    B = len(frames)
    t0 = time.perf_counter()
    prof = getattr(args, "_batch_prof", None)
    softs = []
    ch_us = {c: [] for c in range(len(ch_cfg))}
    t_back = t_tpn_batch = 0.0
    u_list = None
    for fi, fr in enumerate(frames):
        pre = fr["pre"]
        band = pre["band"]
        band_t = None
        if band is not None:
            key = tuple(band.shape)
            pool = _PINNED_F32.get(key)
            if pool is None:
                pool = [torch.empty(key, dtype=torch.float32, pin_memory=True) for _ in range(4)]
                _PINNED_F32[key] = pool
                _PINNED_F32_IDX[key] = 0
            buf = pool[_PINNED_F32_IDX[key]]
            _PINNED_F32_IDX[key] = (_PINNED_F32_IDX[key] + 1) % len(pool)
            buf.copy_(torch.from_numpy(band))
            band_t = buf.to(device, non_blocking=True).unsqueeze(0).unsqueeze(0)
        for cfg in ch_cfg:
            cfg["trainer"]._spatial_sigma_band = band_t
            if band_t is not None:
                cfg["trainer"].spatial_aperture_sigma_hi = float(args.aperture_sigma_hi)
        du8 = _to_gpu_u8(pre["dep_u8"], device)
        image_depth_slm = _quant_depth_gpu(du8, layers, device)
        softs.append(batched_shared_masks(ch_cfg[0]["trainer"], ch_cfg[0]["optics"],
                                          image_depth_slm, my_layers,
                                          occlusion=args.occlusion,
                                          occlusion_norm=args.occlusion_norm,
                                          hi_halfres=getattr(args, "fast_mask_hi", False)))
        for ch_idx, cfg in enumerate(ch_cfg):
            img = np.ascontiguousarray(pre["img_full"][:, :, cfg["optics"].channel])
            u8 = _to_gpu_u8(img, device)
            f255 = torch.full((), 255.0, dtype=torch.float32, device=device)
            amp = torch.div(u8.to(torch.float32), f255).sqrt_().unsqueeze(0)   # (1,H,W)
            if _ZC_R2C:
                ch_us[ch_idx].append(amp)   # real path: amplitude only
                continue
            u = torch.polar(amp, torch.ones_like(amp) * torch.pi * Hyperparams.init_phs)
            ch_us[ch_idx].append(u)   # stack -> (B,1,H,W)
    torch.cuda.synchronize() if device.type == "cuda" else None
    t_pre = time.perf_counter() - t0
    soft_all = torch.stack(softs, dim=1)                       # (L,B,1,H,W)
    del softs
    u_per_ch = [torch.stack(ch_us[c], dim=0) for c in range(len(ch_cfg))]   # (B,1,H,W)
    del ch_us
    t1 = time.perf_counter()
    u_list = fused_direct_sum_multi(u_per_ch, [cfg["packs"] for cfg in ch_cfg],
                                    soft_all, grid)
    torch.cuda.synchronize() if device.type == "cuda" else None
    t_back = time.perf_counter() - t1
    del soft_all, u_per_ch
    t2 = time.perf_counter()
    phs3 = None
    if phs_net is not None:
        u3 = torch.cat([u_list[c] / torch.max(torch.abs(u_list[c]))
                        for c in range(len(ch_cfg))], dim=0)   # (3B,1,H,W)
        phs3 = phs_net(u3)
        for j in range(B):
            for c, cfg in enumerate(ch_cfg):
                phs3[j * 3 + c: j * 3 + c + 1] -= cfg["fwd_optics"].phase_grating
        torch.cuda.synchronize() if device.type == "cuda" else None
        t_tpn_batch = time.perf_counter() - t2
    batch_t = t_pre + t_back + t_tpn_batch
    out = []
    for j, fr in enumerate(frames):
        steady = steady_all[j]
        ts_now = time.time()
        if steady:
            if _PROD_TS["first"] is None:
                _PROD_TS["first"] = ts_now
            _PROD_TS["frames"] += 1
        if args.save_holo and phs3 is not None:
            _enqueue_holo_save(os.path.join(args.outdir, fr["name"],
                                            f"holo_{fr['name']}.png"),
                               phs3[j * 3:(j + 1) * 3])
        t_share = batch_t / B
        fps_enc = B / max(batch_t, 1e-9)
        with open(os.path.join(args.outdir, fr["name"], "summary.txt"), "w",
                  encoding="utf-8") as f:
            f.write(f"frame_local={fr['i']} steady={'Y' if steady else 'N'} batch={B}\n")
            f.write(f"sigma={fr['sigma']} t_pre={t_pre*1e3/B:.1f}ms backward={t_back*1e3/B:.1f}ms "
                    f"tpn={t_tpn_batch*1e3/B:.2f}ms (per-frame share of batch)\n")
            f.write(f"t_total={t_share*1e3:.1f}ms FPS_enc={fps_enc:.3f} (batch amortised)\n")
        print(f"  [{fr['name']}] prod-batch B={B} steady={'Y' if steady else 'N'} "
              f"batch_t={batch_t*1e3:.1f}ms per-frame={t_share*1e3:.1f}ms "
              f"FPS_enc(amortised)={fps_enc:.3f}")
        out.append((fr["name"], None, None, t_share, t_pre / B, 0.0,
                    steady, ts_now, time.time()))
    if steady and all(s for _, s in [(0, o[6]) for o in out]):
        _PROD_TS["last"] = time.time()
    return out


def main():
    ap = argparse.ArgumentParser(description="Multi-GPU direct_sum (round-robin layers + all_reduce).")
    ap.add_argument("--layers", type=int, default=N_LAYER)
    ap.add_argument("--image", type=str, default=IMAGE)
    ap.add_argument("--depth", type=str, default=DEPTH)
    ap.add_argument("--outdir", type=str, default=os.path.join(REPO, "mgpu_out"))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=CHUNK, help="layers per batched-FFT chunk (mem guard).")
    ap.add_argument("--linear-conv", type=int, default=1, choices=[0, 1],
                    help="1 = pad grid to 2H x 2W (correct linear conv, 4x FFT cost); "
                         "0 = 1H x 1W grid (cyclic conv, 4x cheaper, wraps-around aliasing).")
    ap.add_argument("--pad-extra", type=int, default=0,
                    help="Extra border px for a sized partial linear conv (with --linear-conv 0): "
                         "grid = (H+2p)x(W+2p). 0 = pure cyclic; a few hundred px removes most wrap-around.")
    ap.add_argument("--forward-lc", type=int, default=1, choices=[0, 1],
                    help="Grid used by the EVALUATION forward propagation: 1 = 2x grid "
                         "(correct linear conv); 0 = same grid as the backward optics.")
    ap.add_argument("--aperture-sigma", type=str, default=str(APERTURE_SIGMA),
                    help="Gaussian spatial soft-aperture sigma, or 'auto' (ridge selector via "
                         "--sigma-selector) / 'cnn' (CNN predictor via --cnn-sigma-ckpt) to predict "
                         "it per-image. Default: APERTURE_SIGMA.")
    ap.add_argument("--sigma-selector", type=str,
                    default=os.path.join(REPO, "checkpoints", "adaptive_sigma_selector.npz"),
                    help="Adaptive sigma selector checkpoint; required when --aperture-sigma auto.")
    ap.add_argument("--sigma-coarse", action="store_true",
                    help="ZCODE: replace the CNN sigma predictor with the fitted coarse "
                         "spectral classifier (low/mid/high -> representative sigma; "
                         "bench/sigma_class_fit.json). ~ms per frame.")
    ap.add_argument("--cnn-freq-size", type=int, default=256,
                    help="ZCODE: FFT size for the CNN sigma predictor's frequency "
                         "branch. 256 (default) is bit-identical to the original; "
                         "128 is ~40%% faster with a small sigma-flip rate.")
    ap.add_argument("--cnn-sigma-ckpt", type=str,
                    default=os.path.join(REPO, "checkpoints", "cnn_sigma_v3_mid_full.pt"),
                    help="CNN sigma predictor checkpoint; required when --aperture-sigma cnn.")
    ap.add_argument("--aperture-mode", type=str, default=APERTURE_MODE,
                    choices=["none", "gaussian", "box", "disk"],
                    help="Spatial depth aperture mode: none = hard masks (each pixel in exactly one "
                         "layer), gaussian = soft gaussian blur of the hard mask (default). Matching "
                         "the l2rm baseline uses 'none'.")
    ap.add_argument("--aperture-kernel", type=int, default=5,
                    help="Gaussian spatial soft-aperture kernel width (default 5).")
    ap.add_argument("--aperture-spatial", action="store_true",
                    help="Spatially-adaptive aperture sigma: keep the base --aperture-sigma in flat "
                         "regions but widen the gaussian soft-aperture to --aperture-sigma-hi ONLY "
                         "inside the dilated depth-silhouette band. This suppresses the bright "
                         "depth-edge ring (which needs a wide sigma) without over-blurring (and "
                         "dropping PSNR on) texture-rich/flat regions, so it is the "
                         "non-compromising alternative to a global sigma bump.")
    ap.add_argument("--aperture-sigma-hi", type=float, default=30.0,
                    help="Wide gaussian sigma used inside the depth-silhouette band when "
                         "--aperture-spatial is on. Empirical 0763 data: sigma>=24 removes the "
                         "bright ring, but globally it drops PSNR on 0001/0002/0003/0004; the band "
                         "confines the wide sigma to the ring, keeping flat regions at base sigma.")
    ap.add_argument("--aperture-band-thresh", type=float, default=18.0,
                    help="Depth-gradient magnitude above which a pixel is inside the (silhouette) band.")
    ap.add_argument("--aperture-band-dilate", type=int, default=10,
                    help="Dilation iterations (px) + Gaussian smear of the silhouette band.")
    ap.add_argument("--tpn-model", type=str,
                    default=os.path.join(REPO, "checkpoints", "sgwn_encoder_dataset_free", "model_state_dict.pt"),
                    help="TPN pure-phase encoder checkpoint. The SLM can only modulate phase, so the "
                         "complex field is encoded to a pure-phase hologram (real-world relevance). "
                         "Set to '' (empty) to disable TPN and reconstruct the raw complex amplitude.")
    ap.add_argument("--height", type=int, default=H)
    ap.add_argument("--width", type=int, default=W)
    ap.add_argument("--4k", action="store_true", dest="four_k")
    ap.add_argument("--backend", type=str, default=None,
                    choices=["nccl", "gloo"],
                    help="Distributed backend. Default: nccl if CUDA else gloo.")
    ap.add_argument("--sigma-workers", type=int, default=1,
                    help="ZCODE: number of sigma-decision subprocesses (default 1 = original). "
                         "Decisions are unchanged (same npz selector, same values); more "
                         "workers overlap the CPU cost across frames.")
    ap.add_argument("--sigma-fast", action="store_true",
                    help="ZCODE: shared-decode + thread-parallel selector "
                         "(predict_resaware_threads); bit-identical sigma outputs "
                         "(verified on all 900 DIV2K images).")
    ap.add_argument("--sigma-serial", action="store_true",
                    help="ZCODE worst case: no prefetch — decide sigma synchronously inside "
                         "the timed path for every frame.")
    ap.add_argument("--mem-cap-gb", type=float, default=None,
                    help="ZCODE: cap this process's CUDA allocator to N GB (simulates a "
                         "smaller card, e.g. 32GB vGPU) via set_per_process_memory_fraction.")
    ap.add_argument("--pitch-um", type=float, default=3.6,
                    help="SLM pixel pitch in micrometres (physical simulation parameter; "
                         "larger pitch = larger SLM area and narrower angular bandwidth = better axial layer "
                         "separation at fixed pixel count).")
    ap.add_argument("--frame-batch", type=int, default=1,
                    help="ZCODE production: multi-frame batch -- stack B frames into ONE "
                         "batched backward + ONE batched TPN (each frame keeps its own soft "
                         "mask stack).  Raises GPU utilisation on Blackwell-class cards; "
                         "per-frame latency becomes B x single-frame.  Requires --production.")
    ap.add_argument("--production", action="store_true",
                    help="ZCODE production mode: skip reconstruction / PSNR / SSIM / recon "
                         "PNG entirely; emit per-frame SLM phase holograms only.  Frame "
                         "stats cover steady-state frames only (warmup frames excluded).")
    ap.add_argument("--warmup-frames", type=int, default=1,
                    help="ZCODE: per-GPU frames excluded from steady-state stats (startup "
                         "tax: cudnn plans, allocator pools).  Default 1.")
    ap.add_argument("--save-holo", action="store_true",
                    help="ZCODE production: asynchronously save the per-frame SLM phase "
                         "hologram as a 3x16-bit PNG (never blocks the encoding loop).")
    ap.add_argument("--gpu-pipe", action="store_true",
                    help="ZCODE: launch the next frame's GPU preprocess (masks/uploads) "
                         "on a side CUDA stream during this frame's backward+TPN.  "
                         "Same ops on another stream -> bit-identical; per-frame t_pre "
                         "becomes the residual event wait.  Same-sigma frames only.")
    ap.add_argument("--fast-mask-hi", action="store_true",
                    help="ZCODE: compute the WIDE (sigma_hi) gaussian of the soft-aperture "
                         "mask stack at half resolution (avgpool2 -> sigma/2 blur -> bilinear "
                         "upsample).  Approximate; reconstruction delta measured in bench.")
    ap.add_argument("--fast-pre", action="store_true",
                    help="ZCODE: fast preprocess — single depth/image decode, cv2.dilate band "
                         "(bit-identical to scipy), GPU IEEE-exact /255+sqrt+quant from pinned "
                         "uint8 uploads. Outputs are bit-identical to the reference path.")
    ap.add_argument("--pipeline", action="store_true",
                    help="ZCODE: overlap the CPU preprocess stage of frame N+1 with the GPU "
                         "chain of frame N (implies --fast-pre scheduling via _cpu_stage).")
    ap.add_argument("--cache-setup", action="store_true",
                    help="ZCODE: cache frame-invariant per-channel setup (optics/trainer/"
                         "packs/fwd_optics/TPN weights) across images instead of rebuilding "
                         "per frame. Purely removes redundant host-side rebuild wall-time; "
                         "the timed per-frame numbers are unaffected.")
    ap.add_argument("--variant", type=str, default="fused", choices=["fused", "raw"],
                    help="fused = batched-FFT + freq fusion + one IFFT; raw = original per-layer FFT+IFFT.")
    ap.add_argument("--warmup", action="store_true", default=True,
                    help="run one untimed pass before timing (builds cuFFT plans, fair timing).")
    ap.add_argument("--warmup-once", action="store_true",
                    help="ZCODE: full warm-up only on the FIRST frame; later frames skip it "
                         "(cuFFT/cuDNN plans persist across frames). Removes ~100ms/frame of "
                         "untimed wall-clock; timed metrics unchanged.")
    ap.add_argument("--verify", action="store_true",
                    help="rank0 also runs the sequential full-frame reference and prints rel_err.")
    ap.add_argument("--occlusion", action="store_true",
                    help="inject depth-order occlusion into the direct_sum superposition: each layer is "
                         "attenuated by the cumulative transmittance of all nearer layers "
                         "(occ_i = prod_{j<i}(1-soft_j)). Keeps the parallel fused path unchanged.")
    ap.add_argument("--occlusion-norm", action="store_true",
                    help="normalize the occlusion weights w_i = soft_i*occ_i / sum_j(soft_j*occ_j) so that "
                         "the per-pixel depth weights sum to exactly 1 (unit-sum convex weights, mimicking l2rm's "
                         "replacement convex-combination instead of the darkening raw occlusion). Requires "
                         "--occlusion.")
    ap.add_argument("--recon-mode", type=str, default="softi", choices=["hard", "soft", "edge", "softi", "edgei"],
                    help="Forward-reconstruction compositing at the EVALUATION stage. 'hard' re-samples the "
                         "single depth plane each pixel falls in (archive baseline, paints a thin overshoot/"
                         "ringing band on depth-discontinuity silhouettes). 'soft'/'edge' blend per-depth "
                         "AMPLITUDES with the soft/occlusion weights (coherent: keeps inter-plane cross terms "
                         "that are the source of the edge fringes). 'softi'/'edgei' blend per-depth "
                         "INTENSITIES (w_i*|u_i|^2, incoherent: no cross terms -> kills the fringes; 'edgei' "
                         "only applies it in the depth-silhouette band via T=1-max_i(w_i), keeping flat/detail "
                         "regions pixel-identical). Forward reconstruction is optical (not timed) so FPS is "
                         "unaffected.")
    ap.add_argument("--band-scale", type=float, default=1.0,
                    help="ZCODE: scale on the band-limit cutoff frequency (1.0 = original).")
    ap.add_argument("--gpu-band", action="store_true",
                    help="ZCODE: compute the spatial sigma band tail (cross dilation + "
                         "gaussian smear) on GPU from the uploaded depth; band stays on GPU. "
                         "Default CPU path; equivalent to env ZC_BAND_GPU=1.")
    ap.add_argument("--cpu-band", action="store_true",
                    help="ZCODE: force the CPU band path (overrides env ZC_BAND_GPU=1).")
    ap.add_argument("--band-limit-mode", type=str, default="tukey",
                    choices=["hard", "tukey", "cosine", "hann", "hamming", "blackman", "gaussian", "super_gaussian"],
                    help="Frequency band-limit window on the ASM transfer function. 'hard' is a rectangular "
                         "cut whose sinc PSF rings (Gibbs) on sharp depth edges; a soft taper (tukey/blackman/"
                         "hann/hamming/gaussian) suppresses those edge fringes at a small resolution cost. "
                         "Default 'tukey' keeps a flat passband (detail-preserving, never crashes on "
                         "texture-rich images) and only tapers the outermost 10%%, so it is the only non-"
                         "overfitting window across all test images (full-taper windows like hann/blackman "
                         "blur detail and can crash PSNR by ~10dB on textured scenes).")
    ap.add_argument("--band-transition", type=float, default=0.10,
                    help="tukey window taper width in (0,1] (0.5 = balanced, 1.0 = full hann).")
    ap.add_argument("--band-sigma", type=float, default=0.50,
                    help="gaussian / super_gaussian window sigma. Larger = softer (more ringing suppression).")
    ap.add_argument("--layer-phase-rand", type=float, default=0.0,
                    help="Per-depth-layer random-phase decorrelation amplitude, in units of pi (0 = off). "
                         "Multiplying each depth plane's contribution to the physical SLM field u_slm by a "
                         "phase that is constant within the plane but random ACROSS planes decorrelates the "
                         "coherent cross-plane ghost interference that paints the depth-silhouette halo, "
                         "while leaving within-plane image coherence (and detail) intact. Applied at field "
                         "synthesis, so it fixes the halo in EVERY reconstruction mode (hard/soft/edgei), "
                         "not just the evaluation compositing.")
    ap.add_argument("--band-order", type=int, default=8,
                    help="super_gaussian window order (positive even integer).")
    args = ap.parse_args()

    # ZC_BAND_GPU: CPU path is the default; --gpu-band (or env) switches the
    # spatial band tail to GPU. --cpu-band forces the CPU path.
    global _ZC_BAND_GPU
    if args.gpu_band:
        _ZC_BAND_GPU = True
    elif args.cpu_band:
        _ZC_BAND_GPU = False

    # TPN checkpoint sanity: if requested but missing, fall back to the raw
    # complex-amplitude path (no-TPN) so the run does not crash.
    if args.tpn_model and not os.path.exists(args.tpn_model):
        print(f"[WARN] --tpn-model not found: {args.tpn_model} -> disabling TPN (raw complex-amplitude path)",
              file=sys.stderr)
        args.tpn_model = None

    # Adaptive soft-aperture mode: validate the selector / CNN checkpoint.
    args.aperture_sigma_default = float(APERTURE_SIGMA)
    if args.aperture_sigma in ("auto", "cnn"):
        model = args.sigma_selector if args.aperture_sigma == "auto" else args.cnn_sigma_ckpt
        if not os.path.exists(model):
            print(f"[WARN] {model} not found -> --aperture-sigma {args.aperture_sigma} "
                  f"disabled, using {args.aperture_sigma_default}", file=sys.stderr)
            args.aperture_sigma = str(args.aperture_sigma_default)
        else:
            print(f"[adaptive] --aperture-sigma {args.aperture_sigma}, "
                  f"selector={model} (fallback σ={args.aperture_sigma_default})")
    else:
        args.aperture_sigma_default = float(args.aperture_sigma)

    use_cuda = torch.cuda.is_available()
    if _ZC_R2C and (args.variant != "fused" or os.environ.get("ZC_RAWPAD", "0") == "1"
                    or _ZC_RAW_PACKS):
        raise RuntimeError("ZC_FFT_R2C only supports the fused production path "
                           "(--variant fused, no ZC_RAWPAD / ZC_RAW_PACKS)")
    if _ZC_R2C and not USE_STRUCTURAL:
        raise RuntimeError("ZC_FFT_R2C requires USE_STRUCTURAL (g_all == 1)")
    if _ZC_LAYER_FFT_REF and (_ZC_R2C or args.variant != "fused" or
                              args.production or args.frame_batch != 1):
        raise RuntimeError("ZC_LAYER_FFT_REF is a single-frame, complex-spectrum "
                           "quality reference; use --variant fused without production/R2C")
    backend = args.backend or ("nccl" if use_cuda else "gloo")
    local_rank = int(os.environ["LOCAL_RANK"])
    # torch 2.4+ removed the device_id kwarg from init_process_group; bind each
    # rank to its CUDA device explicitly instead.
    if use_cuda:
        torch.cuda.set_device(local_rank)
        if args.mem_cap_gb:
            total = torch.cuda.get_device_properties(local_rank).total_memory / 1024**3
            torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_cap_gb / total),
                                                       local_rank)
            print(f"[mem-cap] allocator limited to ~{args.mem_cap_gb:.0f}GB of {total:.0f}GB")
    dist.init_process_group(backend=backend, init_method="env://")
    rank, world = dist.get_rank(), dist.get_world_size()

    global PITCH
    PITCH = float(args.pitch_um) * 1e-6
    Hh = 2160 if args.four_k else int(args.height)
    Ww = 3840 if args.four_k else int(args.width)
    layers = int(args.layers)
    # Fixed total depth across the stack: when --layers changes, recompute the
    # inter-layer spacing so the whole 3D volume always spans TOTAL_Z_MM.
    # (Otherwise FIRST_Z/DELTA_Z stay at the N_LAYER=70 defaults and the total
    # depth would silently shrink as layers decreases.)
    global THICK_MM, FIRST_Z, DELTA_Z
    thick = TOTAL_Z_MM / layers
    THICK_MM = thick
    FIRST_Z = thick / 1000.0
    DELTA_Z = thick / 1000.0
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    Hyperparams.device = device

    # round-robin layer assignment (paper §3.5.1)
    my_layers = [i for i in range(layers) if i % world == rank]

    if rank == 0:
        os.makedirs(args.outdir, exist_ok=True)
        print(f"backend={backend} world={world} rank={rank} device={device}  "
              f"total_z={TOTAL_Z_MM:.2f}mm layers={layers} thick={thick:.4f}mm "
              f"aperture={args.aperture_mode}(σ={args.aperture_sigma}) {Hh}x{Ww} chunk={args.chunk} "
              f"occlusion={args.occlusion} structural={USE_STRUCTURAL} "
              f"band={'GPU' if _ZC_BAND_GPU else 'CPU'}")
        print(f"round-robin: rank {rank} gets layers {my_layers}")
        print(f"TPN pure-phase encoder: {os.path.basename(args.tpn_model) if args.tpn_model else 'none (raw complex-amplitude)'}")

    # Multi-image loop (comma-separated --image/--depth).
    images = [x.strip() for x in args.image.split(",")]
    depths = [x.strip() for x in args.depth.split(",")]
    assert len(images) == len(depths), f"--image ({len(images)}) / --depth ({len(depths)}) count mismatch"

    # ── 自适应 σ 决策异步化 ──────────────────────────────────────────────
    # auto/cnn 模式下，σ 决策(CPU: 特征提取+推理 ~0.1-0.7s)在独立子进程预取，
    # 与 GPU 重建流水线重叠。子进程绕开 GIL，不拖慢主进程的 CUDA 提交，
    # 端到端墙钟回到接近纯渲染水平；非 auto/cnn 模式不启动。
    executor = None
    futures = {}
    submitted = 0
    global _PIPE_EXEC
    if args.pipeline or args.fast_pre:
        from concurrent.futures import ThreadPoolExecutor as _TPE
        _PIPE_EXEC = _TPE(max_workers=2)
    _PRELOAD_Q = None
    if args.pipeline:
        # Dedicated prefetch thread: runs _cpu_stage for frame N+1 (which itself
        # fans subtasks out to _PIPE_EXEC) while the main thread is inside the
        # GPU chain of frame N.
        import queue as _queue, threading as _threading
        _PRELOAD_Q = _queue.Queue()

        def _prefetch_worker():
            while True:
                item = _PRELOAD_Q.get()
                if item is None:
                    break
                _j, _fn, _fargs, _fut = item
                try:
                    _fut.set_result(_fn(*_fargs))
                except Exception as _exc:
                    _fut.set_exception(_exc)

        _threading.Thread(target=_prefetch_worker, daemon=True).start()
    if args.aperture_sigma in ("auto", "cnn") and not args.sigma_serial:
        executor = concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.sigma_workers))
        model_path = args.sigma_selector if args.aperture_sigma == "auto" else args.cnn_sigma_ckpt

    results = []
    sigmas_memo = {}
    if args.production and args.frame_batch > 1:
        B = int(args.frame_batch)
        grid = None
        n_done = 0
        for bstart in range(0, len(images), B):
            idxs = list(range(bstart, min(bstart + B, len(images))))
            frames = []
            for i in idxs:
                pre = _cpu_stage(images[i], depths[i], Hh, Ww, args, device)
                frames.append(dict(name=os.path.splitext(os.path.basename(images[i]))[0],
                                   pre=pre, sigma=float(args.aperture_sigma)
                                   if args.aperture_sigma not in ("auto", "cnn") else None,
                                   i=i))
                os.makedirs(os.path.join(args.outdir, frames[-1]["name"]), exist_ok=True)
            steady_flags = [i >= args.warmup_frames for i in idxs]
            img_sigma0 = frames[0]["sigma"]
            ch_cfg = grid = None
            # build/reuse the sigma-group ch_cfg (same logic as run_image_fused)
            if args.cache_setup:
                grp_key = (float(img_sigma0), layers, Hh, Ww, args.linear_conv, args.pad_extra,
                           args.forward_lc, args.band_limit_mode, args.band_sigma,
                           args.band_order, args.band_transition, args.occlusion,
                           args.chunk, tuple(my_layers))
                if grp_key not in _CHCFG_GRP:
                    _CHCFG_GRP.clear()
                    _CHCFG_GRP[grp_key] = True
            keys = [ (c, layers, Hh, Ww, float(img_sigma0), args.linear_conv,
                      args.pad_extra, args.forward_lc, args.band_limit_mode,
                      args.band_transition, args.band_sigma, args.band_order,
                      args.aperture_mode, args.aperture_kernel, args.occlusion,
                      args.chunk, tuple(my_layers))
                     for c in range(len(CHANNEL_NAMES)) ]
            if all(k in _CHCFG_CACHE for k in keys):
                ch_cfg = [ _CHCFG_CACHE[k] for k in keys ]
                grid = ch_cfg[0]["grid"]
            if ch_cfg is None:
                ch_cfg = []
                for ch_idx in range(len(CHANNEL_NAMES)):
                    optics = build_optics(ch_idx, layers, Hh, Ww, linear_conv=bool(args.linear_conv),
                                          band_limit_mode=args.band_limit_mode, band_transition=args.band_transition,
                                          band_sigma=args.band_sigma, band_order=args.band_order)
                    trainer = _make_trainer(optics, img_sigma0, args.aperture_kernel,
                                            use_occlusion=args.occlusion, aperture_mode=args.aperture_mode)
                    if grid is None:
                        grid = _grid_params(optics, Hh, Ww, args.pad_extra)
                    packs = prebuild_chunk_transfer(optics, my_layers, args.chunk, grid[0], grid[1],
                                                    Hh, Ww, args.pad_extra, bool(args.linear_conv))
                    fwd_optics = build_optics(ch_idx, layers, Hh, Ww, linear_conv=bool(args.forward_lc),
                                              band_limit_mode=args.band_limit_mode, band_transition=args.band_transition,
                                              band_sigma=args.band_sigma, band_order=args.band_order)
                    entry = dict(name=CHANNEL_NAMES[ch_idx], optics=optics, trainer=trainer,
                                 packs=packs, fwd_optics=fwd_optics, grid=grid)
                    ch_cfg.append(entry)
                    _CHCFG_CACHE[keys[ch_idx]] = entry
            phs_net = None
            if args.tpn_model:
                if _PHS_NET_CACHE.get("net") is None:
                    _PHS_NET_CACHE["net"] = load_phase_model(args.tpn_model, device=device)
                phs_net = _PHS_NET_CACHE["net"]
            r = run_production_batch(rank, device, args, my_layers, ch_cfg, grid,
                                     phs_net, layers, Hh, Ww, frames, steady_flags)
            results.extend(r)
            n_done += len(frames)
        # production report (accumulated over batches)
        steady = [r for r in results if r[6]]
        n_s = len(steady)
        tot_t = sum(r[3] + r[4] + r[5] for r in steady)
        mean_t = tot_t / max(n_s, 1)
        wall = (max(r[8] for r in steady) - min(r[7] for r in steady)) if n_s > 1 else 0.0
        thr_wall = (n_s - 1) / wall if wall > 0 and n_s > 1 else float("nan")
        fps_enc_mean = 1.0 / mean_t if mean_t > 0 else float('nan')  # ZCODE: single-frame runs have no steady frames -> mean_t=0
        with open(os.path.join(args.outdir, "production_report.txt"), "w") as f:
            f.write(f"multi-frame batch          : B = {B}\n")
            f.write(f"production steady frames : {n_s} (+{len(results)-n_s} warmup)\n")
            f.write(f"mean per-frame encoding  : {mean_t*1e3:.1f} ms (amortised)\n")
            f.write(f"mean FPS_enc (per GPU)   : {fps_enc_mean:.3f}\n")
            f.write(f"steady wall              : {wall:.2f} s\n")
            f.write(f"steady throughput        : {thr_wall:.3f} FPS (per GPU)\n")
            f.write(f"holo dropped frames      : {_HOLO_DROP[0]}\n")
        if _HOLO_Q is not None:
            _HOLO_Q.put(None)
            _HOLO_Q.join()
        print(f"\n[production-batch B={B}] steady={n_s}  amortised={mean_t*1e3:.1f}ms/frame  "
              f"FPS_enc/GPU={fps_enc_mean:.3f}  steady-throughput/GPU={thr_wall:.3f} FPS")
        dist.destroy_process_group()
        return

    results = []
    sigmas_memo = {}
    for i, (img_p, dep_p) in enumerate(zip(images, depths)):
        img_sigma = None
        sigma_wait = 0.0
        sigma_compute = 0.0
        if i in sigmas_memo:
            img_sigma = sigmas_memo.pop(i)
        if executor is not None:
            while submitted < len(images) and submitted <= i + max(SIGMA_PREFETCH, max(1, args.sigma_workers)):
                futures[submitted] = executor.submit(
                    _sigma_predict_proc, images[submitted], depths[submitted],
                    model_path, args.aperture_sigma_default, args.aperture_sigma,
                    Hh, Ww, layers, args.sigma_fast, int(args.cnn_freq_size),
                    bool(args.sigma_coarse))
                submitted += 1
            _tw = time.perf_counter()
            if i in sigmas_memo:
                img_sigma = sigmas_memo.pop(i)
                sigma_compute = 0.0
            else:
                img_sigma, sigma_compute = futures.pop(i).result()
            sigma_wait = time.perf_counter() - _tw
        pre = None
        next_hint = None

        if args.gpu_pipe and i + 1 < len(images):
            nxt = i + 1
            fut = _PRELOAD.get(nxt)
            pre_n = fut.result() if fut is not None else _cpu_stage(
                images[nxt], depths[nxt], Hh, Ww, args, device)
            # sigma of the next frame: memo/steal from the prefetch future so
            # the side-stream launch can check ch_cfg cache availability.
            if nxt in sigmas_memo:
                sig_n = sigmas_memo[nxt]
            elif futures and nxt in futures:
                sig_n = sigmas_memo[nxt] = futures.pop(nxt).result()[0]
            else:
                sig_n = None
            if sig_n is None and args.aperture_sigma not in ("auto", "cnn"):
                sig_n = float(args.aperture_sigma)
            next_hint = {"pre": pre_n, "key": os.path.splitext(
                os.path.basename(images[nxt]))[0], "sigma": sig_n}
    

        if args.pipeline:
            # This frame's CPU stage was submitted during the previous frame's
            # GPU work; wait for it, then queue the next frame's CPU stage so it
            # overlaps our GPU chain.
            fut = _PRELOAD.pop(i, None)
            pre = fut.result() if fut is not None else _cpu_stage(img_p, dep_p, Hh, Ww, args)
            j = i + 1
            if j < len(images):
                _PRELOAD[j] = concurrent.futures.Future()
                _PRELOAD_Q.put((j, _cpu_stage, (images[j], depths[j], Hh, Ww, args, device), _PRELOAD[j]))
        r = run_image(rank, world, backend, use_cuda, device, args, my_layers,
                      img_p, dep_p, Hh, Ww, layers, img_sigma, pre,
                      sigma_wait, sigma_compute, next_hint, frame_local=i)

        if r is not None:
            results.append(r)
    if executor is not None:
        executor.shutdown(wait=False)

    if rank == 0 and args.production and results:
        steady = [r for r in results if r[6]]
        n_s = len(steady)
        tot_t = sum(r[3] + r[4] + r[5] for r in steady)
        mean_t = tot_t / max(n_s, 1)
        wall = (max(r[8] for r in steady) - min(r[7] for r in steady)) if n_s > 1 else 0.0
        thr_wall = (n_s - 1) / wall if wall > 0 and n_s > 1 else float("nan")
        fps_enc_mean = 1.0 / mean_t if mean_t > 0 else float('nan')  # ZCODE: single-frame runs have no steady frames -> mean_t=0
        with open(os.path.join(args.outdir, "production_report.txt"), "w") as f:
            f.write(f"production steady frames : {n_s} (+{len(results)-n_s} warmup)\n")
            f.write(f"mean per-frame encoding  : {mean_t*1e3:.1f} ms\n")
            f.write(f"mean FPS_enc (per GPU)   : {fps_enc_mean:.3f}\n")
            f.write(f"steady wall              : {wall:.2f} s\n")
            f.write(f"steady throughput        : {thr_wall:.3f} FPS (per GPU)\n")
            f.write(f"holo dropped frames      : {_HOLO_DROP[0]}\n")
        if _HOLO_Q is not None:
            _HOLO_Q.put(None)
            _HOLO_Q.join()   # drain pending hologram writes before exit
        print(f"\n[production] steady={n_s}  mean={mean_t*1e3:.1f}ms  "
              f"FPS_enc/GPU={fps_enc_mean:.3f}  steady-throughput/GPU={thr_wall:.3f} FPS")
        dist.destroy_process_group()
        return

    if rank == 0 and len(results) > 1:
        n = len(results)
        g_avg_p = float(np.mean([r[1] for r in results]))
        g_avg_s = float(np.mean([r[2] for r in results]))
        g_avg_t = float(np.mean([r[3] for r in results]))  # mean colour time per image
        # ZCODE: inclusive FPS (sigma + preprocess + backward + TPN).
        g_avg_tpre = float(np.mean([r[4] for r in results]))
        g_avg_tsig = float(np.mean([r[5] for r in results]))
        g_avg_tall = g_avg_t + g_avg_tpre + g_avg_tsig
        print("\n=========== GLOBAL AVERAGE (%d images) ===========" % n)
        for nm, p, s, t, tpre, tsig in results:
            print(f"  {nm}: FPS_enc={1.0 / (t + tpre + tsig):.3f} FPS_orig={1.0 / t:.3f} "
                  f"PSNR={p:.4f} SSIM={s:.4f}")
        print(f"  AVERAGE: FPS_enc(sigma+pre+back+tpn)={1.0 / g_avg_tall:.3f} "
              f"FPS_orig(back+tpn)={1.0 / g_avg_t:.3f} PSNR={g_avg_p:.4f} SSIM={g_avg_s:.4f}")
        with open(os.path.join(args.outdir, "average_summary.txt"), "w", encoding="utf-8") as f:
            f.write(f"world={world} variant={args.variant} linear_conv={args.linear_conv} pad_extra={args.pad_extra} "
                    f"layers={layers} {Hh}x{Ww} images={n}\n")
            f.write(f"AVERAGE: FPS_enc(sigma+pre+back+tpn)={1.0 / g_avg_tall:.3f} "
                    f"FPS_orig(back+tpn)={1.0 / g_avg_t:.3f} PSNR={g_avg_p:.4f} SSIM={g_avg_s:.4f}\n")
            for nm, p, s, t, tpre, tsig in results:
                f.write(f"  {nm}: FPS_enc={1.0 / (t + tpre + tsig):.3f} FPS_orig={1.0 / t:.3f} "
                        f"PSNR={p:.4f} SSIM={s:.4f}\n")
        print(f"Saved average_summary.txt to: {args.outdir}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
