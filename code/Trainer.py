import json
import os
import shutil
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from HolographyDataset import HolographyDataset
from TrainingLogger import TrainingLogger
from checkpoint_utils import load_phase_model
from hyperparams import Hyperparams



class Trainer:
    """
    Trainer class for CGH (Computer-Generated Hologram) training and evaluation.
    
    Handles training of phase encoding networks, evaluation on datasets, and prediction.
    Supports both regular RGBD dataset training and dataset-free random-field training.
    """
    def __init__(self, train_optics_ins, eval_optics_ins, phs_code_model=None, root_path='', train_path='', eval_path='', PSD_name='/PSD_EVAL.npy', use_structural_propagation_in_training=True, use_structural_propagation_in_evaluation=False, spatial_aperture_mode="none", spatial_aperture_sigma=2.0, spatial_aperture_kernel=5, spatial_aperture_radius=3, spatial_aperture_tukey_radius=5, spatial_aperture_tukey_transition=0.25, spatial_kernel_mode="separable", spatial_aperture_couple="both", layer_compositing_mode="l2rm", ringing_penalty_weight=0.0, learnable_aperture=None, early_stopping_patience=0, freeze_tpn=False, use_tpn_encoding=True, use_occlusion=False, spatial_aperture_sigma_hi=None):
        """
        Initialize Trainer.
        
        Args:
            train_optics_ins: Optics instance for training
            eval_optics_ins: Optics instance for evaluation
            phs_code_model: Phase encoding model (None for prediction-only mode)
            root_path: Root directory for saving models and logs
            train_path: Path to training dataset
            eval_path: Path to evaluation dataset
            PSD_name: Name of PSD data file
            use_structural_propagation_in_training: Whether to use structural propagation in training
            use_structural_propagation_in_evaluation: Whether to use structural propagation in evaluation
            spatial_aperture_mode: Spatial aperture mode: "none", "gaussian", "box", "disk", "tukey", "learn"
            spatial_aperture_sigma: Gaussian sigma for "gaussian" mode
            spatial_aperture_kernel: Kernel size for "box" mode (odd integer >= 3)
            spatial_aperture_radius: Radius for "disk" mode (integer >= 1)
            spatial_aperture_tukey_radius: Kernel radius for "tukey" mode (integer >= 1)
            spatial_aperture_tukey_transition: Transition ratio for "tukey" mode (0 < t <= 1)
            spatial_kernel_mode: Gaussian kernel mode: "2d" (direct conv2d) or "separable" (two 1D convs)
            spatial_aperture_couple: Coupling mode: "both" (amplitude+phase) or "amp_only" (amplitude only, preserve phase)
            ringing_penalty_weight: Ringing penalty weight (0.0 = disabled; fixed mode suggest 0.05~0.2; learn mode (Laplacian) suggest 1.0)
            learnable_aperture: LearnableTukeyAperture instance (required for spatial_aperture_mode="learn")
            early_stopping_patience: Epochs without PSNR improvement before stopping (0 = disabled, default: 0)
            freeze_tpn: If True, freeze all TPN parameters and only train learnable aperture params (default: False)
            use_tpn_encoding: If True, TPN encodes the SLM complex field into a pure-phase hologram
                             before forward reconstruction. If False, the SLM complex amplitude field
                             is directly forward-propagated for reconstruction (no TPN encoding).
        """
        self.freeze_tpn = freeze_tpn
        self.use_tpn_encoding = use_tpn_encoding
        self.train_path = train_path
        self.eval_path = eval_path
        self.root_path = root_path
        self.use_structural_propagation_in_training = use_structural_propagation_in_training
        self.use_structural_propagation_in_evaluation = use_structural_propagation_in_evaluation
        if root_path:
            self.model_best_path = os.path.join(self.root_path, 'model_state_dict.pt')
            self.PSD_path = self.root_path + PSD_name
        else:
            self.model_best_path = ''
            self.PSD_path = ''

        self.train_optics_ins = train_optics_ins
        self.eval_optics_ins = eval_optics_ins
        # Use eval_optics_ins if train_optics_ins is None (prediction-only mode)
        optics_for_resolution = train_optics_ins if train_optics_ins is not None else eval_optics_ins
        self.rgbd_res_h = optics_for_resolution.LCoS_res_h
        self.rgbd_res_w = optics_for_resolution.LCoS_res_w
        self.device = Hyperparams.device

        # Spatial soft aperture settings
        _SPATIAL_MODES = {"none", "gaussian", "box", "disk", "tukey", "learn"}
        if spatial_aperture_mode not in _SPATIAL_MODES:
            raise ValueError(
                f"Unsupported spatial_aperture_mode '{spatial_aperture_mode}'. "
                f"Choose from: {sorted(_SPATIAL_MODES)}."
            )
        if spatial_aperture_mode == "learn" and learnable_aperture is None:
            raise ValueError("spatial_aperture_mode='learn' requires learnable_aperture to be provided.")
        if spatial_aperture_mode != "learn":
            if spatial_aperture_sigma <= 0:
                raise ValueError("spatial_aperture_sigma must be greater than 0.")
            if not isinstance(spatial_aperture_kernel, int) or spatial_aperture_kernel < 3 or spatial_aperture_kernel % 2 == 0:
                raise ValueError("spatial_aperture_kernel must be an odd integer >= 3.")
            if not isinstance(spatial_aperture_radius, int) or spatial_aperture_radius < 1:
                raise ValueError("spatial_aperture_radius must be an integer >= 1.")
            if not isinstance(spatial_aperture_tukey_radius, int) or spatial_aperture_tukey_radius < 1:
                raise ValueError("spatial_aperture_tukey_radius must be an integer >= 1.")
            if not 0 < spatial_aperture_tukey_transition <= 1:
                raise ValueError("spatial_aperture_tukey_transition must be in the interval (0, 1].")
        if spatial_kernel_mode not in {"2d", "separable"}:
            raise ValueError(
                f"Unsupported spatial_kernel_mode '{spatial_kernel_mode}'. "
                f"Choose from: '2d', 'separable'."
            )
        if spatial_aperture_couple not in {"both", "amp_only"}:
            raise ValueError(
                f"Unsupported spatial_aperture_couple '{spatial_aperture_couple}'. "
                f"Choose from: 'both', 'amp_only'."
            )
        if layer_compositing_mode not in {"l2rm", "traditional", "direct_sum"}:
            raise ValueError(
                f"Unsupported layer_compositing_mode '{layer_compositing_mode}'. "
                f"Choose from: 'l2rm', 'traditional', 'direct_sum'."
            )
        if ringing_penalty_weight < 0:
            raise ValueError("ringing_penalty_weight must be >= 0.")
        self.spatial_aperture_mode = spatial_aperture_mode
        self.spatial_aperture_sigma = float(spatial_aperture_sigma)
        self.spatial_aperture_sigma_hi = float(spatial_aperture_sigma_hi) if spatial_aperture_sigma_hi else None
        self._spatial_sigma_band = None  # (1,1,H,W) float in [0,1]; 1 -> sigma_hi, 0 -> base sigma
        self.spatial_aperture_kernel = int(spatial_aperture_kernel)
        self.spatial_aperture_radius = int(spatial_aperture_radius)
        self.spatial_aperture_tukey_radius = int(spatial_aperture_tukey_radius)
        self.spatial_aperture_tukey_transition = float(spatial_aperture_tukey_transition)
        self.spatial_kernel_mode = spatial_kernel_mode
        self.spatial_aperture_couple = spatial_aperture_couple
        self.layer_compositing_mode = layer_compositing_mode
        self.ringing_penalty_weight = float(ringing_penalty_weight)
        self.use_occlusion = bool(use_occlusion)
        self.learnable_aperture = learnable_aperture
        self.early_stopping_patience = int(early_stopping_patience)
        self._early_stopping_best_psnr = -float("inf")
        self._early_stopping_best_epoch = -1
        self._spatial_kernel_cache = {}  # cached conv kernels on device

        if train_path:
            self.train_Dataset_ins = HolographyDataset(self.train_path, self.train_optics_ins)
        if eval_path:
            self.eval_Dataset_ins = HolographyDataset(self.eval_path, self.eval_optics_ins)

        self.best_loss = 99999
        self.psnr_best = 0
        self.phs_net = None

        # Initialize network and optimizer only if model is provided (i.e., training mode)
        # or in no-TPN mode where only the learnable aperture is trained
        no_tpn_training = (not self.use_tpn_encoding) and (phs_code_model is None) and (self.learnable_aperture is not None)
        if phs_code_model or no_tpn_training:
            if phs_code_model:
                self.phs_net = nn.Sequential(
                    phs_code_model.to(self.device),
                    nn.Hardtanh(-torch.pi, torch.pi)
                )
            self.loss = nn.L1Loss().to(self.device)

            if self.freeze_tpn:
                # Freeze all TPN parameters — only train learnable aperture
                if self.phs_net is not None:
                    for p in self.phs_net.parameters():
                        p.requires_grad_(False)
                    self.phs_net.eval()
                param_groups = []
                if self.learnable_aperture is not None:
                    param_groups.extend(self.learnable_aperture.parameter_groups())
                else:
                    raise ValueError("freeze_tpn=True requires learnable_aperture to be provided "
                                     "(no trainable parameters otherwise).")
                n_tpn_params = 0 if self.phs_net is None else sum(1 for p in self.phs_net.parameters())
                print(f"[freeze_tpn] TPN parameters frozen ({n_tpn_params} params). "
                      f"Only training learnable aperture ({len(param_groups)} param groups).")
            else:
                # Normal training: TPN + (optional) learnable aperture
                param_groups = []
                if self.phs_net is not None:
                    param_groups.append({"params": self.phs_net.parameters(), "lr": Hyperparams.learning_rate})
                if self.learnable_aperture is not None:
                    param_groups.extend(self.learnable_aperture.parameter_groups())
                if not param_groups:
                    raise ValueError("No trainable parameters: provide a phase model or learnable aperture.")

            self.optimizer = torch.optim.Adam(param_groups, lr=Hyperparams.learning_rate)
            self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, Hyperparams.learning_rate_step_size, Hyperparams.learning_rate_gamma)
            
            # Initialize training monitor
            if self.root_path:
                experiment_name = os.path.basename(self.root_path)
                self.logger = TrainingLogger(self.root_path, experiment_name)
                
                # Save configuration snapshot
                self.logger.save_config_snapshot(train_optics_ins, eval_optics_ins, train_path, eval_path, self.phs_net, self)

    def set_spatial_sigma_band(self, band, sigma_hi=None):
        """Enable a spatially-adaptive gaussian aperture.

        band: (H,W) numpy/float array in [0,1] (1 = use sigma_hi, 0 = base sigma),
              e.g. a dilated depth-silhouette band. The soft depth mask becomes
              blur_base(hard)*(1-band) + blur_sigma_hi(hard)*band, so the wide
              sigma (which suppresses the depth-edge bright ring) is applied ONLY
              where the silhouette needs it, keeping flat regions on the base sigma.
        sigma_hi: wide gaussian sigma used inside the band (when None, the current
                  spatial_aperture_sigma_hi is kept).
        """
        if sigma_hi is not None:
            self.spatial_aperture_sigma_hi = float(sigma_hi)
        band_t = torch.as_tensor(band, device=self.device, dtype=torch.float32)
        if band_t.ndim == 2:
            band_t = band_t.unsqueeze(0).unsqueeze(0)
        self._spatial_sigma_band = band_t

    def _get_spatial_kernel(self, sigma=None):
        """Build (or fetch from cache) the 2-D convolution kernel for spatial soft aperture.
        sigma: optional gaussian-sigma override (only meaningful for 'gaussian' mode)."""
        if self.spatial_aperture_mode == "none":
            return None

        if self.spatial_aperture_mode == "learn":
            return self.learnable_aperture.spatial_kernel(self.device, torch.float32)

        if self.spatial_aperture_mode == "gaussian":
            s = self.spatial_aperture_sigma if sigma is None else float(sigma)
            k = int(6 * s + 1) | 1  # cover +/- 3σ, always odd
            cache_key = f"gaussian_{s}_{k}_{self.spatial_kernel_mode}"
        elif self.spatial_aperture_mode == "box":
            k = self.spatial_aperture_kernel
            cache_key = f"box_{k}"
        elif self.spatial_aperture_mode == "disk":
            r = self.spatial_aperture_radius
            k = 2 * r + 1
            cache_key = f"disk_{r}_{k}"
        elif self.spatial_aperture_mode == "tukey":
            r = self.spatial_aperture_tukey_radius
            transition = self.spatial_aperture_tukey_transition
            k = 2 * r + 1
            cache_key = f"tukey_{r}_{transition}_{k}"
        else:
            raise RuntimeError(f"Unknown spatial_aperture_mode: {self.spatial_aperture_mode}")

        if cache_key in self._spatial_kernel_cache:
            return self._spatial_kernel_cache[cache_key]

        if self.spatial_aperture_mode == "gaussian":
            ax = torch.arange(k, device=self.device, dtype=torch.float32) - (k - 1) / 2
            if self.spatial_kernel_mode == "separable":
                kernel_1d = torch.exp(-ax ** 2 / (2 * s ** 2))
                kernel_1d = kernel_1d / kernel_1d.sum()
                kernel_h = kernel_1d.view(1, 1, 1, k)
                kernel_v = kernel_1d.view(1, 1, k, 1)
                self._spatial_kernel_cache[cache_key] = (kernel_h, kernel_v, k)
                return self._spatial_kernel_cache[cache_key]
            else:  # "2d"
                xx, yy = torch.meshgrid(ax, ax, indexing="ij")
                kernel_2d = torch.exp(-(xx ** 2 + yy ** 2) / (2 * s ** 2))
                kernel_2d = kernel_2d / kernel_2d.sum()
                kernel = kernel_2d.view(1, 1, k, k)
                self._spatial_kernel_cache[cache_key] = kernel
                return kernel
        elif self.spatial_aperture_mode == "box":
            kernel_2d = torch.ones(k, k, device=self.device, dtype=torch.float32)
        elif self.spatial_aperture_mode == "disk":
            r = self.spatial_aperture_radius
            ax = torch.arange(k, device=self.device, dtype=torch.float32) - r
            xx, yy = torch.meshgrid(ax, ax, indexing="ij")
            kernel_2d = (xx ** 2 + yy ** 2 <= r ** 2).float()
        elif self.spatial_aperture_mode == "tukey":
            r = self.spatial_aperture_tukey_radius
            transition = self.spatial_aperture_tukey_transition
            ax = torch.arange(k, device=self.device, dtype=torch.float32) - r
            xx, yy = torch.meshgrid(ax, ax, indexing="ij")
            rr = torch.sqrt(xx ** 2 + yy ** 2)
            flat_r = r * (1 - transition)
            kernel_2d = torch.where(
                rr < flat_r,
                torch.ones_like(rr),
                torch.where(
                    rr < r,
                    0.5 * (1 + torch.cos(np.pi * (rr - flat_r) / (r - flat_r))),
                    torch.zeros_like(rr),
                ),
            )

        kernel_2d = kernel_2d / kernel_2d.sum()
        kernel = kernel_2d.view(1, 1, k, k)
        self._spatial_kernel_cache[cache_key] = kernel
        return kernel

    def _blur_gaussian(self, hard_mask, sigma=None):
        """Gaussian-blur a binary mask (optionally with an overridden sigma)."""
        if self.spatial_kernel_mode == "separable":
            kernel_h, kernel_v, k = self._get_spatial_kernel(sigma)
            pad = k // 2
            # 1-D separable blur via conv1d: a k-tap 1D kernel is far more
            # efficient as two conv1d (along W then H) than two conv2d.
            kernel_1d = kernel_h.reshape(1, 1, k)
            b, c, h, w = hard_mask.shape
            soft_mask = hard_mask.float().reshape(b * c * h, 1, w)
            soft_mask = F.conv1d(soft_mask, kernel_1d, padding=pad)
            soft_mask = soft_mask.reshape(b, c, h, w)
            soft_mask = soft_mask.permute(0, 1, 3, 2).reshape(b * c * w, 1, h)
            soft_mask = F.conv1d(soft_mask, kernel_1d, padding=pad)
            soft_mask = soft_mask.reshape(b, c, w, h).permute(0, 1, 3, 2)
        else:  # "2d"
            kernel = self._get_spatial_kernel(sigma)
            k = kernel.shape[-1]
            pad = k // 2
            soft_mask = F.conv2d(hard_mask.float(), kernel, padding=pad)
        return soft_mask.clamp(0.0, 1.0)

    def _generate_soft_depth_mask(self, hard_mask):
        """
        Convert a binary depth mask into a soft mask via spatial convolution.

        When a spatial-sigma band map is attached (set_spatial_sigma_band) the
        mask is the band-weighted blend of a base-σ blur (flat regions) and a
        wide-σ blur (depth-silhouette band), which suppresses the bright ring at
        depth edges WITHOUT over-blurring flat/detail regions.

        Args:
            hard_mask: (B, 1, H, W) binary tensor.

        Returns:
            soft_mask: (B, 1, H, W) float tensor with values in [0, 1].
        """
        if self.spatial_aperture_mode == "none":
            return hard_mask.float()

        adaptive = (self.spatial_aperture_mode == "gaussian"
                    and self._spatial_sigma_band is not None
                    and self.spatial_aperture_sigma_hi is not None
                    and self.spatial_aperture_sigma_hi > self.spatial_aperture_sigma)
        if adaptive:
            base = self._blur_gaussian(hard_mask, None)
            hi = self._blur_gaussian(hard_mask, self.spatial_aperture_sigma_hi)
            band = self._spatial_sigma_band.to(hard_mask.device)
            return (base * (1.0 - band) + hi * band).clamp(0.0, 1.0)

        if self.spatial_aperture_mode == "gaussian":
            return self._blur_gaussian(hard_mask, None)

        kernel = self._get_spatial_kernel()
        k = kernel.shape[-1]
        pad = k // 2
        soft_mask = F.conv2d(hard_mask.float(), kernel, padding=pad)
        return soft_mask.clamp(0.0, 1.0)

    def _initialize_layer_field(self, full_field, image_depth_slm, depth_num):
        """Initialize the multilayer field for the selected compositing algorithm."""
        if self.layer_compositing_mode == "l2rm":
            return full_field.clone()
        first_layer_value = (depth_num - 1) / depth_num
        first_layer_mask = (image_depth_slm == first_layer_value)
        return full_field * first_layer_mask.to(full_field.dtype)

    def _composite_depth_layer(self, propagated_field, layer_field, hard_mask):
        """Composite one depth slice using L2RM replacement or traditional erase-and-add."""
        if self.layer_compositing_mode == "traditional":
            # Traditional erase-and-add with a soft aperture: cross-fade between the
            # propagated (deeper) field and the new layer using the same soft mask on
            # both sides, so weights sum to 1 everywhere and a constant field is
            # preserved. (Old code erased with soft but injected with hard, which
            # double-counted energy at depth boundaries and created rings.)
            soft_mask = self._generate_soft_depth_mask(hard_mask).to(layer_field.dtype)
            return (1.0 - soft_mask) * propagated_field + soft_mask * layer_field

        if self.spatial_aperture_mode == "none":
            result = propagated_field.clone()
            result[hard_mask] = layer_field[hard_mask]
            return result

        soft_mask = self._generate_soft_depth_mask(hard_mask)
        if self.spatial_aperture_couple == "amp_only":
            amp_prop = torch.abs(propagated_field)
            phase_prop = torch.angle(propagated_field)
            amp_new = soft_mask * torch.abs(layer_field) + (1.0 - soft_mask) * amp_prop
            return torch.polar(amp_new, phase_prop)
        return soft_mask * layer_field + (1.0 - soft_mask) * propagated_field

    def _occlusion_weights_from_depth(self, image_depth_slm, depth_num):
        """Cumulative-transmittance occlusion weights for direct-sum superposition.

        Standard depth-order occlusion: the visible portion of a layer is
        attenuated by the transmittance of every NEARER layer. With layer index i
        ordered so that i=0 is nearest to the SLM/camera (the plane at distance
        first_z) and increasing i stands for increasing first_z + delta_z*i
        distance, we have

            occ_i = prod_{j < i} (1 - soft_j)

        Injecting occ_i into the direct_sum linear superposition recovers the
        depth-order occlusion that l2rm captures via sequential replacement,
        WITHOUT breaking the parallel structure: each occ_i depends only on the
        depth map (not the input field or wavelength), so it can be computed once
        and multiplied into the layer field before the batched FFT / all_reduce.

        Returns a list of `depth_num` masks occ_i, each (B,1,H,W) float32.
        """
        cum = torch.ones_like(image_depth_slm, dtype=torch.float32)  # (B,1,H,W)
        occ = []
        for layer_index in range(depth_num):
            layer_value = (depth_num - layer_index - 1) / depth_num
            hard_mask = (image_depth_slm == layer_value)
            soft_mask = self._generate_soft_depth_mask(hard_mask).to(torch.float32)
            occ.append(cum)  # running transmittance of all nearer layers j < i
            cum = cum * (1.0 - soft_mask)
        return occ

    def _build_direct_sum_field(self, full_field, image_depth_slm, depth_num, optics_ins, use_structural=False, use_fft_fusion=False):
        """Direct-superposition ("direct_sum") multilayer field at the SLM plane.

        Independent of both layer-by-layer compositing modes:
          - l2rm: replaces the propagated field with the full field at each depth.
          - traditional: sequential erase-and-add as the field travels across layers.
          - direct_sum: each layer's content is built ONCE (layer mask × full field,
            with a hard or soft spatial aperture, exactly like the starting step of
            the traditional method), then INDEPENDENTLY back-propagated from its own
            depth plane (distance first_z + i*delta_z) straight to the SLM plane.
            The SLM field is the coherent sum of all layer contributions.

        Args:
            full_field: (B, 1, H, W) complex image field (amplitude with init phase).
            image_depth_slm: (B, 1, H, W) discretized depth map.
            depth_num: int, number of depth layers.
            optics_ins: Optics instance used for propagation (train or eval).
            use_structural: if True, drop the global phase term per layer (consistent
                with the sequential structural-propagation path).

        Returns:
            u_slm: (B, 1, H, W) complex field at the SLM plane.
        """
        if use_fft_fusion:
            # Fused direct_sum: since IFFT is linear, sum layer contributions in the
            # frequency domain (L FFTs + 1 IFFT) instead of L full propagations
            # (L FFTs + L IFFTs). Mathematically identical to the loop below.
            ones = torch.tensor(1.0, dtype=full_field.dtype, device=full_field.device)
            b, c, h, w = full_field.size()
            pad = nn.ReflectionPad2d((w // 2, w // 2, h // 2, h // 2)) if optics_ins.linear_conv else None
            occ_weights = self._occlusion_weights_from_depth(image_depth_slm, depth_num) if self.use_occlusion else None
            u_sum_freq = None
            for layer_index in range(depth_num):
                layer_value = (depth_num - layer_index - 1) / depth_num
                hard_mask = (image_depth_slm == layer_value)
                soft_mask = self._generate_soft_depth_mask(hard_mask).to(full_field.dtype)
                layer_field = soft_mask * full_field
                if occ_weights is not None:
                    layer_field = layer_field * occ_weights[layer_index].to(full_field.dtype)
                if pad is not None:
                    layer_field = pad(layer_field)
                h_s, h_g = optics_ins.get_backward_layer_transfer(layer_index)
                global_phase = ones if use_structural else h_g
                U1 = torch.fft.fftn(torch.fft.ifftshift(layer_field), dim=(-2, -1), norm="ortho")
                contrib = h_s * global_phase * U1
                u_sum_freq = contrib if u_sum_freq is None else u_sum_freq + contrib
            u_slm = torch.fft.ifftshift(torch.fft.ifftn(u_sum_freq, dim=(-2, -1), norm="ortho"))
            if pad is not None:
                u_slm = u_slm[..., h // 2:h // 2 + h, w // 2:w // 2 + w]
            return u_slm

        u_slm = torch.zeros_like(full_field)
        ones = torch.tensor(1.0, dtype=torch.complex64).to(full_field.device)
        occ_weights = self._occlusion_weights_from_depth(image_depth_slm, depth_num) if self.use_occlusion else None
        for layer_index in range(depth_num):
            layer_value = (depth_num - layer_index - 1) / depth_num
            hard_mask = (image_depth_slm == layer_value)
            soft_mask = self._generate_soft_depth_mask(hard_mask).to(full_field.dtype)
            layer_field = soft_mask * full_field
            if occ_weights is not None:
                layer_field = layer_field * occ_weights[layer_index].to(full_field.dtype)
            h_s, h_g = optics_ins.get_backward_layer_transfer(layer_index)
            u_slm = u_slm + optics_ins.prop_asm(h_s, ones if use_structural else h_g, u0=layer_field)
        return u_slm

    @staticmethod
    def compute_ringing_loss(recon_amp, target_amp, image_depth_slm, depth_num, coefficient_temp):
        """Compute ringing penalty from residual Laplacian in depth boundary bands.

        Steps:
          1. For each depth layer, dilate/erode the binary mask to find boundaries.
          2. Expand boundary into a 5×5 band to capture nearby ringing.
          3. Compute residual e = coefficient * recon - target.
          4. Apply 4-neighbour Laplacian to get Δe.
          5. Return mean(|Δe|) inside the band, or a connected zero scalar if none.

        Args:
            recon_amp:        (B, 1, H, W) reconstruction amplitude.
            target_amp:       (B, 1, H, W) target amplitude.
            image_depth_slm:  (B, 1, H, W) depth map (float layers).
            depth_num:        int, number of depth layers.
            coefficient_temp: (B, 1, 1, 1) or scalar, energy scale.

        Returns:
            ringing_loss: scalar tensor with grad.
        """
        # --- 1. boundary band via dilation/erosion ---
        boundary_band = torch.zeros_like(image_depth_slm, dtype=torch.bool)
        for dep_i in range(1, depth_num):
            lv = (depth_num - dep_i - 1) / depth_num
            m = (image_depth_slm == lv)
            dilated = F.max_pool2d(m.float(), 3, 1, 1) > 0.5
            eroded = F.max_pool2d((~m).float(), 3, 1, 1) < 0.5
            boundary_band = boundary_band | (dilated != eroded)

        # expand to 5×5 band
        boundary_band = F.max_pool2d(boundary_band.float(), 5, 1, 2) > 0.5
        if not boundary_band.any():
            # preserve grad connectivity
            return (recon_amp.sum() - target_amp.sum()) * 0.0

        # --- 2. residual & Laplacian ---
        residual = coefficient_temp * recon_amp - target_amp
        # 4-neighbour Laplacian kernel (3×3)
        lap_kernel = torch.tensor(
            [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
            dtype=residual.dtype, device=residual.device,
        ).view(1, 1, 3, 3)
        lap_residual = F.conv2d(
            F.pad(residual, (1, 1, 1, 1), mode="replicate"),
            lap_kernel,
        )
        ringing = torch.abs(lap_residual)[boundary_band]
        return ringing.mean()

    @staticmethod
    def _align_reconstruction_tensors(target_amp, recon_amp, use_ols=True, eps=1e-10):
        """
        Align target and reconstruction tensors before metric computation.

        Args:
            target_amp: Target amplitude tensor [B, C, H, W].
            recon_amp: Reconstructed amplitude tensor [B, C, H, W].
            use_ols: If True, fit the reconstruction scale with least squares.
            eps: Numerical stability term.

        Returns:
            target_norm: Target normalized by its own maximum.
            recon_aligned: Scaled and clamped reconstruction.
            scale_s: Fitted scale coefficient [B, 1, 1, 1].
        """
        reduce_dims = tuple(range(1, target_amp.dim()))
        target_max = torch.amax(target_amp, dim=reduce_dims, keepdim=True)
        target_norm = target_amp / (target_max + eps)

        if use_ols:
            numerator = torch.sum(target_norm * recon_amp, dim=reduce_dims, keepdim=True)
            denominator = torch.sum(recon_amp.square(), dim=reduce_dims, keepdim=True)
            scale_s = numerator / (denominator + eps)
            recon_aligned = torch.clamp(recon_amp * scale_s, 0.0, 1.0)
            return target_norm, recon_aligned, scale_s

        recon_max = torch.amax(recon_amp, dim=reduce_dims, keepdim=True)
        scale_s = torch.ones_like(target_max)
        recon_aligned = torch.clamp(recon_amp / (recon_max + eps), 0.0, 1.0)
        return target_norm, recon_aligned, scale_s

    def train(self):
        """
        Train the phase encoding network on RGBD dataset.

        Performs training loop with backward propagation, forward reconstruction, and evaluation.
        """
        for epoch in tqdm(range(Hyperparams.epochs), desc="Epochs"):
            # Training mode (skip if TPN is frozen)
            if not self.freeze_tpn:
                self.phs_net.train()
            loss_epoch = 0
            coefficient = 0
            # Record start time
            start_time = time.time()
            train_loader = DataLoader(
                    self.train_Dataset_ins, 
                    batch_size=Hyperparams.batch_size, 
                    shuffle=True,
                    num_workers=8,
                    pin_memory=True,
                    prefetch_factor=4  # Number of batches to prefetch per worker
                   )
            # Iterate batches using DataLoader
            for batch_idx, (_, _, image_amp_slm, image_depth_slm, _) in tqdm(enumerate(train_loader),
                                                                                         total=len(train_loader),
                                                                                         desc="Training Batches",
                                                                                         position=1,
                                                                                         leave=True,
                                                                                         dynamic_ncols=True,
                                                                                         miniters=5):
                image_amp_slm = image_amp_slm.to(self.device)
                image_depth_slm = image_depth_slm.to(self.device)
                # Rebuild learnable transfers before each batch so grads flow
                if self.train_optics_ins.band_limit and self.train_optics_ins.band_limit_mode == "learn":
                    self.train_optics_ins._rebuild_learn_transfers()
                _u = torch.polar(image_amp_slm, torch.ones_like(image_amp_slm)*torch.pi*Hyperparams.init_phs)
                depth_num = self.train_optics_ins.layer_num

                # Select global phase kernel for backward propagation based on flag
                if self.use_structural_propagation_in_training:
                    h_backward_g_selected = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
                    h_backward_delta_g_selected = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
                else:
                    h_backward_g_selected = self.train_optics_ins.h_backward_g
                    h_backward_delta_g_selected = self.train_optics_ins.h_backward_delta_g

                if self.layer_compositing_mode == "direct_sum":
                    # Each layer propagates independently from its own depth to the SLM plane, then sum.
                    u = self._build_direct_sum_field(
                        _u, image_depth_slm, depth_num,
                        self.train_optics_ins,
                        use_structural=self.use_structural_propagation_in_training,
                    )
                else:
                    u = self._initialize_layer_field(_u, image_depth_slm, depth_num)
                    for dep in range(depth_num):
                        if dep != 0:
                            layer_value = (depth_num - dep - 1) / depth_num
                            hard_mask = (image_depth_slm == layer_value)
                            u = self._composite_depth_layer(u, _u, hard_mask)
                        if dep == depth_num - 1:
                            u = self.train_optics_ins.prop_asm(self.train_optics_ins.h_backward_s, h_backward_g_selected, u0=u)
                        else:
                            u = self.train_optics_ins.prop_asm(self.train_optics_ins.h_backward_delta_s, h_backward_delta_g_selected, u0=u)

                # Complex amplitude
                u = u / torch.max(torch.abs(u))
                
                depth_num = self.train_optics_ins.layer_num
                self.optimizer.zero_grad()  # Reset gradients to zero
                phs_slm = self.phs_net(u)
                phs_slm = phs_slm - self.train_optics_ins.phase_grating

                # Holographic reconstruction
                rec_amp_slm = torch.zeros_like(image_amp_slm)
                rec_u = torch.polar(image_amp_slm, torch.zeros_like(image_amp_slm))

                # Select global phase component based on flag
                if self.use_structural_propagation_in_training:
                    h_g = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
                    h_delta_g = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
                else:
                    h_g = self.train_optics_ins.h_forward_g
                    h_delta_g = self.train_optics_ins.h_forward_delta_g

                for dep in range(depth_num):
                    if dep == 0:
                        rec_u = self.train_optics_ins.prop_asm(self.train_optics_ins.h_forward_s, h_g, phs_in=phs_slm)
                    else:
                        rec_u = self.train_optics_ins.prop_asm(self.train_optics_ins.h_forward_delta_s, h_delta_g, u0=rec_u)
                    rec_amp_slm[image_depth_slm == (depth_num - dep - 1) / depth_num] = torch.abs(rec_u)[
                        image_depth_slm == (depth_num - dep - 1) / depth_num]

                coefficient_temp = torch.sum(image_amp_slm) / torch.sum(rec_amp_slm)
                coefficient_temp = torch.clamp(coefficient_temp, 0.7, 1.5)
                coefficient = coefficient + coefficient_temp

                loss_val = self.loss(coefficient_temp * rec_amp_slm, image_amp_slm)

                if self.learnable_aperture is not None:
                    if self.ringing_penalty_weight > 0:
                        loss_val = loss_val + self.ringing_penalty_weight * self.compute_ringing_loss(
                            rec_amp_slm, image_amp_slm, image_depth_slm, depth_num, coefficient_temp)
                elif self.ringing_penalty_weight > 0:
                    boundary_band = torch.zeros_like(image_amp_slm, dtype=torch.bool)
                    for dep_i in range(1, depth_num):
                        lv = (depth_num - dep_i - 1) / depth_num
                        m = (image_depth_slm == lv)
                        dilated = F.max_pool2d(m.float(), 3, 1, 1) > 0.5
                        eroded = F.max_pool2d((~m).float(), 3, 1, 1) < 0.5
                        boundary_band = boundary_band | (dilated != eroded)
                    if boundary_band.any():
                        diff = torch.abs(coefficient_temp * rec_amp_slm - image_amp_slm)
                        ringing = torch.std(diff[boundary_band])
                        loss_val = loss_val + self.ringing_penalty_weight * ringing                
                loss_val.backward()  # Backpropagate loss

                self.optimizer.step()
                self.scheduler.step()
                loss_epoch = loss_epoch + loss_val.item()

            coefficient_avg = coefficient / len(self.train_Dataset_ins)
            end_time = time.time()
            training_time = end_time - start_time
            print("Train {} | Epoch {}/{} : Training Loss: {:.4f}, Coefficient_Avg:{:.4f}, Time: {:.2f} seconds".format(
                    os.path.splitext(os.path.basename(self.root_path))[0],
                    epoch, Hyperparams.epochs, loss_epoch, coefficient_avg.item(), training_time))

            if self.learnable_aperture is not None:
                pv = self.learnable_aperture.physical_values()
                parts = []
                if 'freq_transition' in pv:
                    parts.append(f"f_t={pv['freq_transition']:.4f}")
                if 'freq_sigma' in pv:
                    parts.append(f"f_σ={pv['freq_sigma']:.4f}")
                if 'spatial_radius' in pv:
                    parts.append(f"r_s={pv['spatial_radius']:.2f}px")
                if 'spatial_transition' in pv:
                    parts.append(f"t_s={pv['spatial_transition']:.4f}")
                if 'spatial_sigma' in pv:
                    parts.append(f"s_σ={pv['spatial_sigma']:.2f}px")
                print(f"  [Aperture] {'  '.join(parts)}")

            psnr_avg, ssim_avg, eval_results = self.evaluate(epoch)

            # Log training data
            is_best = self.logger.log_epoch(epoch, loss_epoch, coefficient_avg.item(), psnr_avg, ssim_avg, training_time)
            
            # Save model
            self.logger.save_model(self.phs_net, epoch, is_best=is_best, is_latest=True, trainer=self)
            
            # If best result, update best value and save to original path
            if is_best:
                self.psnr_best = psnr_avg
                torch.save(self.phs_net.state_dict(), self.model_best_path)  # Save plain state_dict checkpoint
                # Save best results (holograms and reconstructions) to best_results directory, reusing evaluate() results
                self.save_best_epoch_results(eval_results, epoch, psnr_avg, ssim_avg, coefficient_avg.item())
                    
            # Plot training curves
            self.logger.plot_training_curves()

            # Early stopping check
            if self._check_early_stopping(psnr_avg, epoch):
                break

        # Cleanup after training completes
        self.logger.save_training_log()
        print(f"Training completed. Best PSNR: {self.psnr_best:.4f} dB")

    def _check_early_stopping(self, psnr, epoch):
        """Update early-stopping state using actual epoch distance.  Returns True when
        training should stop.

        Uses epoch numbers (not eval-point counters) so that ``patience=30``
        means 30 actual epochs without PSNR improvement, regardless of
        ``--eval-every``.

        Args:
            psnr:  current eval PSNR (float).
            epoch: current epoch index (0-based).
        Returns:
            bool: True when patience is exhausted.
        """
        if self.early_stopping_patience <= 0:
            return False
        if psnr > self._early_stopping_best_psnr:
            self._early_stopping_best_psnr = psnr
            self._early_stopping_best_epoch = epoch
            return False
        epochs_since_best = epoch - self._early_stopping_best_epoch
        if epochs_since_best >= self.early_stopping_patience:
            print(f"\nEarly stopping at epoch {epoch + 1}: "
                  f"PSNR {psnr:.4f} dB, no improvement for {epochs_since_best} epochs "
                  f"(best: {self._early_stopping_best_psnr:.4f} dB at epoch {self._early_stopping_best_epoch + 1})")
            return True
        return False

    def train_dataset_free(self):
        """
        Train the phase encoding network on dataset-free random complex fields.
        
        Uses generated complex fields directly instead of RGBD images.
        """
        # Collect dataset-free samples in the first round
        if hasattr(self, 'train_Dataset_ins'):
            self.collect_and_save_dataset_free_samples()
        
        for epoch in tqdm(range(Hyperparams.epochs), desc="Epochs"):
            # Training mode (skip if TPN is frozen)
            if not self.freeze_tpn:
                self.phs_net.train()
            loss_epoch = 0
            coefficient = 0
            # Record start time
            start_time = time.time()
            train_loader = DataLoader(
                    self.train_Dataset_ins, 
                    batch_size=Hyperparams.batch_size, 
                    shuffle=False,
                    num_workers=4,
                    pin_memory=False,  # Speeds up data transfer but may increase memory pressure
                    prefetch_factor=2  # Number of batches to prefetch per worker
                   )
            # Iterate batches using DataLoader
            for batch_idx, (real_slm, imag_slm, _) in tqdm(enumerate(train_loader),
                                                    total=len(train_loader),
                                                    desc="Training Batches",
                                                    position=1,
                                                    leave=True,
                                                    dynamic_ncols=True,
                                                    miniters=5):
                

                real_slm = real_slm.to(self.device)
                imag_slm = imag_slm.to(self.device)
                u_data = torch.complex(real_slm, imag_slm) 

                # Complex amplitude
                u = u_data / torch.max(torch.abs(u_data))
                depth_num = self.train_optics_ins.layer_num
                self.optimizer.zero_grad()  # Reset gradients to zero
                phs_slm = self.phs_net(u)
                phs_slm = phs_slm - self.train_optics_ins.phase_grating
                
                # Disable gradient computation for prop_asm
                with torch.no_grad():
                    rec_u_abs = torch.abs(self.train_optics_ins.prop_asm(self.train_optics_ins.h_forward_s, self.train_optics_ins.h_forward_g, u0=u_data))  # No gradient computation

                # Select global phase component based on flag
                if self.use_structural_propagation_in_training:
                    h_g = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
                else:
                    h_g = self.train_optics_ins.h_forward_g
                
                rec_holo_abs = torch.abs(self.train_optics_ins.prop_asm(self.train_optics_ins.h_forward_s, h_g, phs_in=phs_slm))

                coefficient_temp = torch.sum(rec_u_abs) / torch.sum(rec_holo_abs)
                coefficient_temp = torch.clamp(coefficient_temp, 0.7, 1.5)
                coefficient = coefficient + coefficient_temp

                # Calculate loss value
                loss_val = self.loss(coefficient_temp * rec_holo_abs, rec_u_abs)
                
                loss_val.backward()  # Backpropagate loss
                self.optimizer.step()
                self.scheduler.step()
                loss_epoch = loss_epoch + loss_val.item()

                torch.cuda.empty_cache()  # Clear GPU cache after each batch to prevent OOM
                torch.cuda.synchronize()  # Wait for all devices to complete work

                
            coefficient_avg = coefficient / len(self.train_Dataset_ins)
            end_time = time.time()
            training_time = end_time - start_time
            print("Train {} | Epoch {}/{} : Training Loss: {:.4f}, Coefficient_Avg:{:.4f}, Time: {:.2f} seconds".format(
                    os.path.splitext(os.path.basename(self.root_path))[0],
                    epoch, Hyperparams.epochs, loss_epoch, coefficient_avg.item(), training_time))

            psnr_avg, ssim_avg, eval_results = self.evaluate(epoch)        
            
            # Log training data
            is_best = self.logger.log_epoch(epoch, loss_epoch, coefficient_avg.item(), psnr_avg, ssim_avg, training_time)
            
            # Save model
            self.logger.save_model(self.phs_net, epoch, is_best=is_best, is_latest=True, trainer=self)
            
            # If best result, update best value and save to original path
            if is_best:
                self.psnr_best = psnr_avg
                torch.save(self.phs_net.state_dict(), self.model_best_path)  # Save plain state_dict checkpoint
                # Save best results (holograms and reconstructions) to best_results directory, reusing evaluate() results
                self.save_best_epoch_results(eval_results, epoch, psnr_avg, ssim_avg, coefficient_avg.item())
                    
            # Plot training curves
            self.logger.plot_training_curves()
            
        # Cleanup after training completes
        self.logger.save_training_log()
        print(f"Training completed. Best PSNR: {self.psnr_best:.4f} dB")
            
    def collect_and_save_dataset_free_samples(self):
        """
        Collect and save dataset-free training samples.
        
        Extracts real, imaginary, amplitude, and phase components from generated complex fields.
        """
        try:
            train_loader = DataLoader(
                self.train_Dataset_ins,
                batch_size=1,  # Process only 1 sample at a time
                shuffle=False,
                num_workers=1
            )
            
            samples = []
            for i, (real_slm, imag_slm, _) in enumerate(train_loader):
                if i >= 5:  # Take only first 5 samples
                    break
                    
                # Convert to complex
                real_slm = real_slm.to(self.device)
                imag_slm = imag_slm.to(self.device)
                u_data = torch.complex(real_slm, imag_slm)
                u_normalized = u_data / torch.max(torch.abs(u_data))
                
                # Extract real part, imaginary part, amplitude, and phase
                real_part = torch.real(u_normalized).cpu().detach().squeeze().numpy()
                imag_part = torch.imag(u_normalized).cpu().detach().squeeze().numpy()
                amplitude = torch.abs(u_normalized).cpu().detach().squeeze().numpy()
                phase = torch.angle(u_normalized).cpu().detach().squeeze().numpy()
                
                # Convert to 8-bit images
                real_img = ((real_part + 1) * 127.5).clip(0, 255).astype(np.uint8)
                imag_img = ((imag_part + 1) * 127.5).clip(0, 255).astype(np.uint8)
                amp_img = (amplitude * 255).clip(0, 255).astype(np.uint8)
                phase_img = ((phase + np.pi) / (2 * np.pi) * 255).clip(0, 255).astype(np.uint8)
                
                sample = {
                    'real': real_img,
                    'imag': imag_img,
                    'amp': amp_img,
                    'phase': phase_img
                }
                samples.append(sample)
                
            # Save sample information
            sample_info = {
                'total_samples': len(samples),
                'data_type': 'dataset_free_complex',
                'normalization': 'max_absolute_normalization',
                'format': 'real_imag_amplitude_phase',
                'value_range': {
                    'real_imag': '[-1, 1] -> [0, 255]',
                    'amplitude': '[0, 1] -> [0, 255]',
                    'phase': '[-pi, pi] -> [0, 255]'
                }
            }
            
            self.logger.save_dataset_free_samples(samples, sample_info)
            
        except Exception as e:
            print(f"Warning: dataset-free sample collection failed: {e}")
            
    def save_best_epoch_results(self, results, epoch, psnr_avg, ssim_avg, coefficient_avg):
        """
        Save all results of the best epoch to best_results directory, named by original image name.
        
        Args:
            results: List of evaluation results
            epoch: Epoch number
            psnr_avg: Average PSNR
            ssim_avg: Average SSIM
            coefficient_avg: Average coefficient
        """
        try:
            best_results_dir = self.logger.dirs['best_results']
            
            # Save results for each evaluation image
            metrics_summary = []
            for result in results:
                base_name = result['filename']
                
                # Save hologram (phase map)
                hologram_path = os.path.join(best_results_dir, f'{base_name}_hologram.png')
                cv2.imwrite(hologram_path, result['hologram'])
                
                # Save reconstruction image
                reconstruction_path = os.path.join(best_results_dir, f'{base_name}_reconstruction.png')
                cv2.imwrite(reconstruction_path, result['reconstruction'])
                
                # Collect metrics information
                metrics_summary.append({
                    'filename': base_name,
                    'psnr': result['metrics']['psnr'],
                    'ssim': result['metrics']['ssim'],
                    'coefficient': result['metrics']['coefficient']
                })
            
            # Use passed average metrics directly, don't recalculate
            # Save detailed metrics information
            summary_info = {
                'epoch': epoch,
                'total_images': len(results),
                'average_metrics': {
                    'psnr': float(psnr_avg),
                    'ssim': float(ssim_avg),
                    'coefficient': float(coefficient_avg)
                },
                'individual_results': metrics_summary
            }
            
            with open(os.path.join(best_results_dir, 'best_epoch_metrics.json'), 'w') as f:
                json.dump(summary_info, f, indent=2)
            
            # Save human-readable summary file
            with open(os.path.join(best_results_dir, 'best_epoch_summary.txt'), 'w', encoding='utf-8') as f:
                f.write(f"Best Epoch Results Summary - Epoch {epoch}\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Number of evaluation images: {len(results)}\n")
                f.write(f"Average PSNR: {psnr_avg:.4f} dB\n")
                f.write(f"Average SSIM: {ssim_avg:.4f}\n")
                f.write(f"Average energy coefficient: {coefficient_avg:.4f}\n\n")
                f.write("Individual image results:\n")
                for metrics in metrics_summary:
                    f.write(f"  {metrics['filename']}: PSNR={metrics['psnr']:.4f}, SSIM={metrics['ssim']:.4f}\n")
            
            print(f"Saved best epoch {epoch} results: {len(results)} images to {best_results_dir}")
            
        except Exception as e:
            print(f"Warning: failed to save best epoch results: {e}")
                    
    
    def evaluate(self, epoch):
        """
        Evaluate the model on evaluation dataset.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            tuple: (psnr_avg, ssim_avg, eval_results)
        """
        # Safety check: if evaluation dataset is empty, return default values
        if len(self.eval_Dataset_ins) == 0:
            print("Warning: evaluation dataset is empty; skipping evaluation.")
            return 0.0, 0.0, []

        # Evaluation mode, disable dropout/fix BN
        if self.use_tpn_encoding:
            self.phs_net.eval()

        with torch.no_grad():
            coefficient = 0
            eval_results = []  # Store detailed results for each image
            eval_loader = DataLoader(self.eval_Dataset_ins,
                                    batch_size=1,
                                    num_workers=8,
                                    pin_memory=True,
                                    prefetch_factor=4  # Number of batches to prefetch per worker
                                    )
            # Iterate batches using DataLoader
            for _, (img, image_ints_ts, image_amp_slm, image_depth_slm, rgb_path) in tqdm(enumerate(eval_loader),
                                                                                         total=len(eval_loader),
                                                                                         desc="Evaluating Batches",
                                                                                         position=1,
                                                                                         leave=True,
                                                                                         dynamic_ncols=True,
                                                                                         miniters=5):
                image_amp_slm = image_amp_slm.to(self.device)
                image_depth_slm = image_depth_slm.to(self.device)
                _u = torch.polar(image_amp_slm, torch.zeros_like(image_amp_slm))
                depth_num = self.eval_optics_ins.layer_num

                # Select global phase kernel for backward propagation based on flag
                if self.use_structural_propagation_in_evaluation:
                    h_backward_g_selected = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
                    h_backward_delta_g_selected = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
                else:
                    h_backward_g_selected = self.eval_optics_ins.h_backward_g
                    h_backward_delta_g_selected = self.eval_optics_ins.h_backward_delta_g

                if self.layer_compositing_mode == "direct_sum":
                    # Each layer propagates independently from its own depth to the SLM plane, then sum.
                    u = self._build_direct_sum_field(
                        _u, image_depth_slm, depth_num,
                        self.eval_optics_ins,
                        use_structural=self.use_structural_propagation_in_evaluation,
                    )
                else:
                    u = self._initialize_layer_field(_u, image_depth_slm, depth_num)
                    for dep in range(depth_num):
                        if dep != 0:
                            layer_value = (depth_num - dep - 1) / depth_num
                            hard_mask = (image_depth_slm == layer_value)
                            u = self._composite_depth_layer(u, _u, hard_mask)
                        if dep == depth_num - 1:
                            u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_backward_s, h_backward_g_selected, u0=u)
                        else:
                            u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_backward_delta_s, h_backward_delta_g_selected, u0=u)

                # Complex amplitude
                u = u / torch.max(torch.abs(u))
                # Real and imaginary parts (commented out)
                # ri = torch.cat((torch.real(u), torch.imag(u)), -3)
                # Amplitude and phase (commented out)
                # aa = torch.cat((torch.abs(u), torch.angle(u)), -3)

                if self.use_tpn_encoding:
                    phs_slm = self.phs_net(u)
                else:
                    # No-TPN mode: keep the phase of the complex field only for hologram saving;
                    # reconstruction uses the complex amplitude field directly.
                    phs_slm = torch.angle(u)
                
                # Generate hologram (phase map)
                max_phs = 2 * np.pi
                output_phase = ((phs_slm - phs_slm.mean() + max_phs / 2) % max_phs) / max_phs
                hologram = ((output_phase[0, 0, ...]) * 255).round().cpu().detach().squeeze().numpy().astype(np.uint8)
                
              
                if Hyperparams.SAVE:
                    phase_out_8bit = hologram
                    eval_output_dir = os.path.join(self.root_path or '.', 'eval_outputs')
                    os.makedirs(eval_output_dir, exist_ok=True)
                    img_phs_path = os.path.join(
                        eval_output_dir,
                        os.path.splitext(os.path.basename(rgb_path[0]))[0] + '_' +
                        os.path.splitext(os.path.basename(self.root_path))[0] + '_phase.png'
                    )
                    cv2.imwrite(img_phs_path, phase_out_8bit)

                if self.use_tpn_encoding:
                    phs_slm = phs_slm - self.eval_optics_ins.phase_grating

                # Note: the phase grating is applied only to the SLM pure-phase hologram (TPN path).
                # For the no-TPN path the complex amplitude field is propagated directly (no grating).

                # Holographic reconstruction
                rec_amp_slm = torch.zeros_like(image_amp_slm)
                rec_u = torch.polar(image_amp_slm, torch.zeros_like(image_amp_slm))

                # Select global phase kernel for forward propagation based on flag
                if self.use_structural_propagation_in_evaluation:
                    h_forward_g_selected = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
                    h_forward_delta_g_selected = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
                else:
                    h_forward_g_selected = self.eval_optics_ins.h_forward_g
                    h_forward_delta_g_selected = self.eval_optics_ins.h_forward_delta_g

                for dep in range(depth_num):
                    if dep == 0:
                        if self.use_tpn_encoding:
                            rec_u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_forward_s, h_forward_g_selected, phs_in=phs_slm)
                        else:
                            rec_u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_forward_s, h_forward_g_selected, u0=u)
                    else:
                        rec_u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_forward_delta_s, h_forward_delta_g_selected, u0=rec_u)
                    rec_amp_slm[image_depth_slm == (depth_num - dep - 1) / depth_num] = torch.abs(rec_u)[
                        image_depth_slm == (depth_num - dep - 1) / depth_num]

                # Linear transformation for image brightness and contrast
                rec_ints = rec_amp_slm ** 2
                coefficient_temp = torch.sum(image_ints_ts) / torch.sum(rec_ints)
                coefficient = coefficient + coefficient_temp
                
                # uint8 version for saving
                rec_img_ints = (rec_ints * coefficient_temp * 255).round().squeeze(0).squeeze(0).cpu().detach().numpy().clip(0, 255).astype(np.uint8)

                # Only save to D_phs_rec when needed (keep original logic)
                if Hyperparams.SAVE:
                    eval_output_dir = os.path.join(self.root_path or '.', 'eval_outputs')
                    os.makedirs(eval_output_dir, exist_ok=True)
                    img_rec_path = os.path.join(
                        eval_output_dir,
                        os.path.splitext(os.path.basename(rgb_path[0]))[0] + '_' +
                        os.path.splitext(os.path.basename(self.root_path))[0] + '_rec.png'
                    )
                    cv2.imwrite(img_rec_path, rec_img_ints)

                rec = rec_img_ints
                img = img.squeeze(0).cpu().detach().numpy().clip(0, 255).astype(np.uint8)
                psnr_value2 = psnr(img, rec, data_range=255)
                psnr_value3 = psnr_value2
                # Since converted grayscale images are in range [0, 255], data_range is 255.
                # If converted to float and in range [0, 1], data_range should be 1
                ssim_value = ssim(img, rec, data_range=255)
                
                # Get base filename (remove path and extension)
                base_filename = os.path.splitext(os.path.basename(rgb_path[0]))[0]
                
                
                # Store detailed results for each image
                result = {
                    'hologram': hologram,
                    'reconstruction': rec_img_ints,  # uint8 version for saving
                    'metrics': {
                        'psnr': float(psnr_value3),  # PSNR calculated using [0,1] range
                        'ssim': float(ssim_value),
                        'coefficient': float(coefficient_temp.item())
                    },
                    'filename': base_filename
                }
                eval_results.append(result)
                
                # Still use skimage version when saving for consistency, but keep both versions for debugging
                PSNR_SSIM_data = np.array([os.path.splitext(os.path.basename(self.root_path))[0], epoch,
                                           os.path.splitext(os.path.basename(rgb_path[0]))[0], psnr_value2, psnr_value3, ssim_value, coefficient_temp.cpu()])
                self.save_train_data(self.PSD_path, PSNR_SSIM_data)
            coefficient_avg = coefficient / len(self.eval_Dataset_ins)
            PSNR_SSIM_data = self.load_train_data(self.PSD_path)
            LineData = np.zeros((1, 3), dtype='float32')
            LineData[:] = np.sum(PSNR_SSIM_data[epoch * len(self.eval_Dataset_ins):(epoch + 1) * len(self.eval_Dataset_ins), 3:6].astype('float32'),
                axis=0) / len(self.eval_Dataset_ins)
            print("Eval {} : PSNR: {:.4f}, SSIM: {:.4f}, Coefficient_Avg:{:.4f}".format(
                    os.path.basename(os.path.normpath(self.eval_path)),
                    LineData[0, 1], LineData[0, 2], coefficient_avg.item()))  # Use [0, 1] i.e., psnr_value3
            psnr_avg = LineData[0, 1]  # Use psnr_value3 as average value
            ssim_avg = LineData[0, 2]  # Use calculated SSIM average value

            if Hyperparams.PSNRSSIM:
                Hyperparams.PSNR.append(LineData[0, 1])  # Also use psnr_value3 for consistency
                Hyperparams.SSIM.append(LineData[0, 2])


        
        return psnr_avg, ssim_avg, eval_results  # Return average PSNR, SSIM, and detailed results

    def double_phase_encoding(self, u, reduce_resolution=True, epsilon=1e-8):
        """
        Double Phase Encoding (DPE) function - encode complex amplitude u into pure phase hologram.
        
        Args:
            u (torch.Tensor): Input complex amplitude [B, C, H, W]
            reduce_resolution (bool): Whether to reduce resolution to simulate real DPE effects
            epsilon (float): Small constant to prevent numerical instability
            
        Returns:
            torch.Tensor: DPE-encoded phase hologram [B, C, H, W]
        """
        # Extract amplitude and phase
        A = torch.abs(u)  # Amplitude
        phi = torch.angle(u)  # Phase
        
        # Normalize amplitude to [0, 1]
        A_norm = A / (torch.max(A) + epsilon)
        
        # Prevent acos numerical instability by clamping A_norm to [0, 1] range
        A_norm = torch.clamp(A_norm, 0.0, 1.0 - epsilon)
        
        # Calculate phase offset
        delta_theta = torch.acos(A_norm)
        
        # Calculate two phase channels
        theta1 = phi + delta_theta  # First phase channel
        theta2 = phi - delta_theta  # Second phase channel
        
        if reduce_resolution:
            # Simulate real DPE: reduce resolution then interpolate
            # Halve the original resolution
            B, C, H, W = u.shape
            
            # Downsample to half resolution
            theta1_half = torch.nn.functional.interpolate(theta1, size=(H//2, W//2), mode='bilinear', align_corners=False)
            theta2_half = torch.nn.functional.interpolate(theta2, size=(H//2, W//2), mode='bilinear', align_corners=False)
            
            # Create full-size phase map
            phs_slm_DPE = torch.zeros_like(u, dtype=torch.float32)
            
            # Upsample back to original size and interleave
            theta1_full = torch.nn.functional.interpolate(theta1_half, size=(H, W), mode='bilinear', align_corners=False)
            theta2_full = torch.nn.functional.interpolate(theta2_half, size=(H, W), mode='bilinear', align_corners=False)
            
            # Interleave: fill even columns with theta1, odd columns with theta2
            phs_slm_DPE[:, :, :, ::2] = theta1_full[:, :, :, ::2]    # Even columns
            phs_slm_DPE[:, :, :, 1::2] = theta2_full[:, :, :, 1::2]  # Odd columns
            
        else:
            # Ideal DPE without resolution reduction
            phs_slm_DPE = torch.zeros_like(u, dtype=torch.float32)
            
            # Direct interleaving
            phs_slm_DPE[:, :, :, ::2] = theta1[:, :, :, ::2]    # Even columns
            phs_slm_DPE[:, :, :, 1::2] = theta2[:, :, :, 1::2]  # Odd columns
        
        # Ensure phase range is in [-π, π]
        phs_slm_DPE = torch.fmod(phs_slm_DPE + np.pi, 2 * np.pi) - np.pi
        
        return phs_slm_DPE

    def predict(self, img_path, depth_path, phs_path, rec_path, mul_rec_path, use_structural_propagation=False, save_asm_input_field=False, colorize_asm_input_phase=False, output_dir_for_save='', save_prefix=None):
        """
        Predict phase hologram from RGB and depth images using trained model.
        
        Args:
            img_path: Path to RGB image
            depth_path: Path to depth image
            phs_path: Path to save phase hologram
            rec_path: Path to save reconstruction image
            mul_rec_path: Path to save multi-layer reconstruction (if enabled)
            use_structural_propagation: Whether to use structural propagation mode
            save_asm_input_field: Whether to save ASM input complex field
            colorize_asm_input_phase: Whether to colorize phase map when saving
            output_dir_for_save: Output directory for saved fields
            save_prefix: Optional prefix for auxiliary saved fields
        """
        # Dynamically load model, respecting self.device setting (loaded once and
        # reused across repeated predict() calls for the same model path).
        if self.use_tpn_encoding:
            if getattr(self, "_phs_path_loaded", None) != str(self.model_best_path):
                map_location = self.device if self.device.type == 'cuda' else 'cpu'
                self.phs_net = load_phase_model(self.model_best_path, device=map_location)
                # Evaluation mode, disable dropout/fix BN
                self.phs_net.eval()
                self._phs_path_loaded = str(self.model_best_path)
        with torch.no_grad():
            # Verify files exist
            if not os.path.exists(img_path) or not os.path.exists(depth_path):
                raise FileNotFoundError(f"Image {img_path} not found in specified path.")

            depth_num = self.eval_optics_ins.layer_num
            # Channel mapping: Blue=0, Green=1, Red=2
            img = cv2.imread(img_path)[:, :, self.eval_optics_ins.channel]
            if Hyperparams.DIFF:
                diff = cv2.imread(f'diff/diff_{self.eval_optics_ins.channel}.png')[:, :, self.eval_optics_ins.channel].astype(np.float32) / 255 + 0.001
                img = img.astype(np.float32) / diff
                img = img ** (1/Hyperparams.GAMMA[self.eval_optics_ins.channel])
                img = img / img.max() * 255

            # Load depth map without changing original format to check channel number
            image_depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
            
            # Check channel number, convert to grayscale if not single channel
            if image_depth_raw.ndim > 2 and image_depth_raw.shape[2] > 1:
                print(f"Warning: depth image {os.path.basename(depth_path)} is multi-channel (shape: {image_depth_raw.shape}); converting to grayscale.")
                image_depth = cv2.cvtColor(image_depth_raw, cv2.COLOR_BGR2GRAY)
            else:
                image_depth = image_depth_raw

            if img.shape[0] != self.eval_optics_ins.LCoS_res_h or img.shape[1] != self.eval_optics_ins.LCoS_res_w:
                img = cv2.resize(img, (self.eval_optics_ins.LCoS_res_w, self.eval_optics_ins.LCoS_res_h))  # Resize
            if image_depth.shape[0] != self.eval_optics_ins.LCoS_res_h or image_depth.shape[1] != self.eval_optics_ins.LCoS_res_w:
                image_depth = cv2.resize(image_depth, (self.eval_optics_ins.LCoS_res_w, self.eval_optics_ins.LCoS_res_h))  # Resize

            image = img.astype(np.float32) / 255
            image_amp = np.sqrt(image)  # Initial light field with phase=0
            image_amp_slm = torch.Tensor(image_amp).unsqueeze(0).unsqueeze(0).to(self.device)  # Add dimensions and move to GPU
            image_ints_ts = torch.Tensor(image).unsqueeze(0).unsqueeze(0).to(self.device)

            # Depth order issue: 0=black, 255(1)=white. To match human perception, use 1-depth, so 255(1)=black, 0=white
            image_depth = image_depth.astype(np.float32) / 255
            # Match SLM depth, perform depth inversion
            if Hyperparams.DEPTH_INVERSION:
                image_depth = 1 - image_depth
            for dep in range(depth_num):  # Depth discretization
                image_depth[(image_depth >= dep / depth_num) & (image_depth <= (dep + 1) / depth_num)] = dep / depth_num
            image_depth_slm = torch.Tensor(image_depth).unsqueeze(0).unsqueeze(0).to(self.device)
            # Depth ordering: 5-4,4-3,3-2,2-1,1-0;1-2,2-3,3-4,4-5,5-0
            _u = torch.polar(image_amp_slm, torch.ones_like(image_amp_slm)*torch.pi*Hyperparams.init_phs)

            # Select global phase kernel for backward propagation based on flag
            if use_structural_propagation:
                # When using only structural phase, global phase component is 1 (i.e., phase=0)
                h_backward_g_selected = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
                h_backward_delta_g_selected = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
            else:
                h_backward_g_selected = self.eval_optics_ins.h_backward_g
                h_backward_delta_g_selected = self.eval_optics_ins.h_backward_delta_g

            if self.layer_compositing_mode == "direct_sum":
                # Each layer propagates independently from its own depth to the SLM plane, then sum.
                u = self._build_direct_sum_field(
                    _u, image_depth_slm, depth_num,
                    self.eval_optics_ins,
                    use_structural=use_structural_propagation,
                )
            else:
                u = self._initialize_layer_field(_u, image_depth_slm, depth_num)
                for depth_index in range(depth_num):
                    if depth_index != 0:
                        layer_value = (depth_num - depth_index - 1) / depth_num
                        hard_mask = (image_depth_slm == layer_value)
                        u = self._composite_depth_layer(u, _u, hard_mask)
                    if depth_index == depth_num - 1:
                        u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_backward_s, h_backward_g_selected, u0=u)
                    else:
                        u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_backward_delta_s, h_backward_delta_g_selected, u0=u)

            u = u / torch.max(torch.abs(u))

            # If flag is True, save ASM-calculated diffraction field
            if save_asm_input_field:
                base_name = save_prefix or os.path.splitext(os.path.basename(img_path))[0]
                self._save_complex_field(u, output_dir_for_save, f"{base_name}_asm_input", colorize=colorize_asm_input_phase)

            if Hyperparams.TIME:
                total_time = 0

                # Define CUDA events
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)

                for i in range(10):
                    # Record program start time
                    start_event.record()

                    _u = torch.polar(image_amp_slm, torch.ones_like(image_amp_slm) * torch.pi * Hyperparams.init_phs)
                    if self.layer_compositing_mode == "direct_sum":
                        __u = self._build_direct_sum_field(
                            _u, image_depth_slm, depth_num,
                            self.eval_optics_ins,
                            use_structural=use_structural_propagation,
                        )
                    else:
                        __u = self._initialize_layer_field(_u, image_depth_slm, depth_num)

                        for depth_index in range(depth_num):
                            if depth_index != 0:
                                layer_value = (depth_num - depth_index - 1) / depth_num
                                hard_mask = (image_depth_slm == layer_value)
                                __u = self._composite_depth_layer(__u, _u, hard_mask)
                            if depth_index == depth_num - 1:
                                __u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_backward_s, self.eval_optics_ins.h_backward_g, u0=__u)
                            else:
                                __u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_backward_delta_s, self.eval_optics_ins.h_backward_delta_g, u0=__u)

                    # Record program end time
                    end_event.record()

                    # Wait for events to complete and calculate time
                    torch.cuda.synchronize()
                    elapsed_time = start_event.elapsed_time(end_event) / 1000.0  # Convert to seconds

                    if i >= 5:
                        total_time += elapsed_time

                # Calculate average time
                average_time = total_time / 5
                Hyperparams.time1.append(average_time)
                print(f'Average elapsed time: {average_time:.4f} seconds')

            # Real and imaginary parts (debug output, commented out)
            # ri = torch.cat((torch.real(u), torch.imag(u)), -3)
            # Amplitude and phase (debug output, commented out)
            # aa = torch.cat((torch.abs(u), torch.angle(u)), -3)
            # Output intensity representation of real and imaginary parts
            Real_Imag = 0
            if Real_Imag == 1:
                # Real part
                real = torch.real(u)
                real_out = (real * 255).round().cpu().detach().squeeze().squeeze().numpy().astype(np.uint8)
                cv2.imwrite(r'draw/Test_Real.png', real_out)
                # Imaginary part
                imag = torch.imag(u)
                imag_out = (imag * 255).round().cpu().detach().squeeze().squeeze().numpy().astype(np.uint8)
                cv2.imwrite(r'draw/Test_Imag.png', imag_out)
                        
            Amp_Phs = 0
            if Amp_Phs == 1:
                # Amplitude
                amp = torch.abs(u)
                amp_out = (amp * 255).round().cpu().detach().squeeze().squeeze().numpy().astype(np.uint8)
                cv2.imwrite(r'draw/Test_Amp.png', amp_out)
                # Phase
                phs = torch.angle(u)
                phs_out = (phs * 255).round().cpu().detach().squeeze().squeeze().numpy().astype(np.uint8)
                cv2.imwrite(r'draw/Test_Phs.png', phs_out)

            if self.use_tpn_encoding:
                phs_slm = self.phs_net(u)
            else:
                # No-TPN mode: keep the phase of the complex field only for phase-map saving;
                # reconstruction uses the complex amplitude field directly.
                phs_slm = torch.angle(u)

            if Hyperparams.TIME:
                total_time = 0
                for i in range(35):
                    # Record program start time
                    torch.cuda.synchronize()
                    start_time = time.time()

                    if self.use_tpn_encoding:
                        _ = self.phs_net(u)

                    # Record program end time
                    torch.cuda.synchronize()
                    end_time = time.time()
                    # Calculate program runtime
                    elapsed_time = end_time - start_time
                    if i >= 5:
                        total_time = total_time + elapsed_time
                Hyperparams.time2.append(total_time / 30)

            if Hyperparams.SAVE:
                max_phs = 2 * np.pi
                output_phase = ((phs_slm - phs_slm.mean() + max_phs / 2) % max_phs) / max_phs
                phase_out_8bit = ((output_phase[0, 0, ...]) * 255).round().cpu().detach().squeeze().numpy().astype(
                    np.uint8)
                # Ensure directory exists
                os.makedirs(os.path.dirname(phs_path), exist_ok=True)
                cv2.imwrite(phs_path, phase_out_8bit)

            if self.use_tpn_encoding:
                phs_slm = phs_slm - self.eval_optics_ins.phase_grating

            # Note: the phase grating is a physical carrier applied only to the SLM pure-phase
            # hologram (TPN path). For the no-TPN path we propagate the complex amplitude field
            # directly, so no grating is applied (applying it would shift the low-frequency
            # image spectrum to Nyquist and be cut by the band-limit window).

            # phs_slm = self.double_phase_encoding(u)    # Double phase encoding
            # Holographic reconstruction
            rec_amp_slm = torch.zeros_like(image_amp_slm)
            rec_u = torch.polar(image_amp_slm, torch.zeros_like(image_amp_slm))

            # Select global phase component based on flag
            if use_structural_propagation:
                # To disable global phase, we multiply by 1 (i.e., phase=0), not 0.
                h_g = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
                h_delta_g = torch.tensor(1.0, dtype=torch.complex64).to(self.device)
            else:
                h_g = self.eval_optics_ins.h_forward_g
                h_delta_g = self.eval_optics_ins.h_forward_delta_g

            for dep in range(depth_num):
                if dep == 0:
                    if self.use_tpn_encoding:
                        rec_u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_forward_s, h_g, phs_in=phs_slm)
                    else:
                        rec_u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_forward_s, h_g, u0=u)
                else:
                    rec_u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_forward_delta_s, h_delta_g, u0=rec_u)
                rec_amp_slm[image_depth_slm == (depth_num - dep - 1) / depth_num] = torch.abs(rec_u)[
                    image_depth_slm == (depth_num - dep - 1) / depth_num]

                if Hyperparams.MUL_SAVE:
                    if mul_rec_path:
                        mul_rec_path_temp = mul_rec_path.replace('.png', f"{str(dep)}.png")
                        mul_rec_amp_slm = torch.abs(rec_u)
                        # Linear transformation for image brightness and contrast
                        mul_rec_ints = mul_rec_amp_slm * mul_rec_amp_slm
                        mul_rec_ints *= torch.sum(image_ints_ts) / torch.sum(mul_rec_ints)
                        mul_rec_ints = (mul_rec_ints * 255).round().squeeze(0).squeeze(0).cpu().detach().numpy().clip(0, 255).astype(
                            np.uint8)
                        # Save reconstruction image
                        cv2.imwrite(mul_rec_path_temp, mul_rec_ints)

            # Linear transformation for image brightness and contrast
            rec_ints = rec_amp_slm ** 2

            coefficient_temp = torch.sum(image_ints_ts) / torch.sum(rec_ints)
            rec_img_ints = (rec_ints * coefficient_temp * 255).round().squeeze(0).squeeze(
                0).cpu().detach().numpy().clip(0, 255).astype(np.uint8)
            # Alternative reconstruction (commented out): rec_img_ints = (rec_ints*255).round().squeeze(0).squeeze(0).cpu().detach().numpy().clip(0, 255).astype(np.uint8)
            if Hyperparams.SAVE:
                # Ensure directory exists
                os.makedirs(os.path.dirname(rec_path), exist_ok=True)
                cv2.imwrite(rec_path, rec_img_ints)

            rec = rec_img_ints

            psnr_value2 = psnr(img, rec, data_range=255)
            psnr_value3 = psnr_value2
            # Since converted grayscale images are in range [0, 255], data_range is 255.
            # If converted to float and in range [0, 1], data_range should be 1
            ssim_value = ssim(img, rec, data_range=255)
            print("Test Image {} | Dataset {} : PSNR: {:.4f}, SSIM: {:.4f}, Coefficient:{:.4f}".format(
                os.path.splitext(os.path.basename(img_path))[0],
                os.path.splitext(os.path.basename(self.root_path))[0],
                psnr_value3, ssim_value, coefficient_temp.item()))


    def phs_predict(self, rgb_path, depth_path, phs_path, img_rec_path='', phase_grating=True):
        """
        Predict reconstruction from existing phase hologram.
        
        Unlike predict(), this method directly loads an existing phase hologram instead of generating it.
        Used to evaluate quality of phase holograms generated by other methods.
        
        Args:
            rgb_path: Path to RGB image (for comparison)
            depth_path: Path to depth image
            phs_path: Path to existing phase hologram
            img_rec_path: Path to save reconstruction image
            phase_grating: Whether to subtract phase grating
        """
        # Verify files exist
        if not os.path.exists(rgb_path) or not os.path.exists(depth_path):
            raise FileNotFoundError(f"Image {rgb_path} not found in specified path.")

        depth_num = self.eval_optics_ins.layer_num
        # Channel mapping: Blue=0, Green=1, Red=2
        img = cv2.imread(rgb_path)[:, :, self.eval_optics_ins.channel]
        image_depth = cv2.imread(depth_path, 0)

        # Resize to match SLM resolution
        if img.shape[0] != self.eval_optics_ins.LCoS_res_h or img.shape[1] != self.eval_optics_ins.LCoS_res_w:
            img = cv2.resize(img, (self.eval_optics_ins.LCoS_res_w, self.eval_optics_ins.LCoS_res_h))
        if image_depth.shape[0] != self.eval_optics_ins.LCoS_res_h or image_depth.shape[1] != self.eval_optics_ins.LCoS_res_w:
            image_depth = cv2.resize(image_depth, (self.eval_optics_ins.LCoS_res_w, self.eval_optics_ins.LCoS_res_h))

        image = img.astype(np.float32) / 255
        image_ints_ts = torch.Tensor(image).unsqueeze(0).unsqueeze(0).to(self.device)
        image_amp = np.sqrt(image)  # Initial light field with phase=0
        image_amp_slm = torch.Tensor(image_amp).unsqueeze(0).unsqueeze(0).to(self.device)  # Add dimensions and move to GPU

        # Depth order issue: 0=black, 255(1)=white. To match human perception, use 1-depth, so 255(1)=black, 0=white
        image_depth = image_depth.astype(np.float32) / 255
        for dep in range(depth_num):  # Depth discretization
            image_depth[(image_depth >= dep / depth_num) & (image_depth <= (dep + 1) / depth_num)] = dep / depth_num
        image_depth_slm = torch.Tensor(image_depth).unsqueeze(0).unsqueeze(0).to(self.device)

        # Load existing phase hologram directly (no model inference)
        image_phs_slm = cv2.imread(phs_path)[:, :, self.eval_optics_ins.channel].astype(np.float32) / 255 * 2 * np.pi
        phs_slm = torch.Tensor(image_phs_slm).unsqueeze(0).unsqueeze(0).to(self.device)  # Add dimensions and move to GPU
        if phase_grating:
            phs_slm = phs_slm - self.eval_optics_ins.phase_grating
        # Holographic reconstruction
        rec_amp_slm = torch.zeros_like(image_amp_slm)
        rec_u = torch.polar(image_amp_slm, torch.zeros_like(image_amp_slm))
        for dep in range(depth_num):
            if dep == 0:
                rec_u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_forward_s, self.eval_optics_ins.h_forward_g, phs_in=phs_slm)
            else:
                rec_u = self.eval_optics_ins.prop_asm(self.eval_optics_ins.h_forward_delta_s, self.eval_optics_ins.h_forward_delta_g, u0=rec_u)
            rec_amp_slm[image_depth_slm == (depth_num - dep - 1) / depth_num] = torch.abs(rec_u)[
                image_depth_slm == (depth_num - dep - 1) / depth_num]

            if Hyperparams.MUL_SAVE:
                img_mul_rec_path = r'mul_pred/' + os.path.splitext(os.path.basename(rgb_path))[0] + '_' + \
                            os.path.splitext(os.path.basename(self.root_path))[0] + '_' + \
                            str(self.eval_optics_ins.channel) + '_' + \
                            'rec' + '_' + \
                            str(dep) + '.png'  # Save path
                mul_rec_amp_slm = torch.abs(rec_u)
                # Linear transformation for image brightness and contrast
                mul_rec_ints = mul_rec_amp_slm * mul_rec_amp_slm
                mul_rec_ints *= torch.sum(image_ints_ts) / torch.sum(mul_rec_ints)
                mul_rec_ints = (mul_rec_ints * 255).round().squeeze(0).squeeze(0).cpu().detach().numpy().clip(0, 255).astype(
                    np.uint8)
                # Save reconstruction image
                cv2.imwrite(img_mul_rec_path, mul_rec_ints)

        # Linear transformation for image brightness and contrast
        rec_ints = rec_amp_slm ** 2

        coefficient_temp = torch.sum(image_ints_ts) / torch.sum(rec_ints)
        rec_img_ints = (rec_ints * coefficient_temp * 255).round().squeeze(0).squeeze(0).cpu().detach().numpy().clip(0, 255).astype(np.uint8)

        if Hyperparams.SAVE:
            if img_rec_path=='':
                img_rec_path = r'pred/' + os.path.splitext(os.path.basename(rgb_path))[0] + '_' + \
                            os.path.splitext(os.path.basename(self.root_path))[0] + '_' + \
                            str(self.eval_optics_ins.channel) + '_' + \
                            'rec.png'  # Save path
            cv2.imwrite(img_rec_path, rec_img_ints)

        rec = rec_img_ints

        psnr_value2 = psnr(img, rec, data_range=255)
        psnr_value3 = psnr_value2
        # Since converted grayscale images are in range [0, 255], data_range is 255.
        # If converted to float and in range [0, 1], data_range should be 1
        ssim_value = ssim(img, rec, data_range=255)
        print("Test Image {} | Dataset {} : PSNR: {:.4f}, SSIM: {:.4f}, Coefficient:{:.4f}".format(
            os.path.splitext(os.path.basename(rgb_path))[0],
            os.path.splitext(os.path.basename(self.root_path))[0],
            psnr_value3, ssim_value, coefficient_temp.item()))
            

    

    

        

    @staticmethod
    def save_train_data(data_path, new_data):
        """
        Save training data to file (append mode).
        
        If file exists, loads existing data and appends new row.
        If file doesn't exist, creates new array with new_data.
        
        Args:
            data_path: Path to save data file
            new_data: New data row to append
        """
        filename = data_path
        # Use numpy save function to save data
        # Note: If file already exists, we need to load existing data first, then append new row
        try:
            # Load existing data
            train_data = np.load(filename, allow_pickle=True)
            # Append new row
            train_data = np.vstack((train_data, new_data))
        except FileNotFoundError:
            # If file doesn't exist, create a new 2D array
            train_data = np.array([new_data])
        # Save updated data
        np.save(filename, train_data)

    @staticmethod
    def load_train_data(data_path):
        """
        Load training data from file.
        
        Args:
            data_path: Path to data file
            
        Returns:
            np.ndarray: Loaded training data
        """
        filename = data_path
        # Use numpy load function to read data
        return np.load(filename, allow_pickle=True)

    @staticmethod
    def delete_train_data(data_path):
        """
        Delete training data file.
        
        Args:
            data_path: Path to data file to delete
        """
        filename = data_path
        if os.path.exists(filename):  # Check if file exists
            os.remove(filename)  # Delete file
            print(data_path + "Train data file removed successfully!")
        else:
            print(data_path + "Train data file does not exist")

    @staticmethod
    def _save_complex_field(u: torch.Tensor, out_dir: str, basename: str, colorize: bool = False):
        """Helper to save complex field's amplitude and phase as PNG images."""
        os.makedirs(out_dir, exist_ok=True)
        # Ensure tensor is on CPU and converted to numpy
        amp = torch.abs(u).squeeze().cpu().numpy()
        phs = torch.angle(u).squeeze().cpu().numpy()

        # Normalize amplitude [0, 1] -> [0, 255]
        amp_norm = np.clip(amp, 0.0, 1.0)
        amp_8bit = (amp_norm * 255).astype(np.uint8)

        # Normalize phase [-pi, pi] -> [0, 1] -> [0, 255]
        phs_norm = (phs + np.pi) / (2 * np.pi)
        phs_8bit = (phs_norm * 255).astype(np.uint8)

        cv2.imwrite(os.path.join(out_dir, f'{basename}_amp.png'), amp_8bit)
        
        # Decide whether to colorize phase map based on flag
        phase_path = os.path.join(out_dir, f'{basename}_phs.png')
        if colorize:
            plt.imsave(phase_path, phs_8bit, cmap='Set3')
        else:
            cv2.imwrite(phase_path, phs_8bit)
            
        print(f"Saved ASM input field: {out_dir}/{basename}_amp.png and {basename}_phs.png")


