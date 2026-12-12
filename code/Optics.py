import numpy as np
import torch
import torch.fft
import torch.nn as nn
from hyperparams import Hyperparams

class Optics:
    SUPPORTED_BAND_LIMIT_MODES = {
        "hard", "tukey", "cosine", "hann", "hamming", "blackman", "gaussian", "super_gaussian", "learn",
    }
    TRANSFER_NAMES = (
        "backward_delta", "backward", "forward", "forward_df", "forward_delta",
    )

    def __init__(
        self,
        channel,
        first_z,
        delta_z,
        layer_num,
        factor=0.75,
        grating_type='vertical',
        LCoS_res_h=2160,
        LCoS_res_w=3840,
        LCoS_pitch=3.6e-6,
        linear_conv=True,
        band_limit=True,
        band_limit_mode="hard",
        soft_aperture_transition=0.10,
        soft_aperture_gaussian_sigma=0.50,
        soft_aperture_order=8,
        learnable_aperture=None,
    ): 
        # Wavelength dictionary, key is channel, value is corresponding wavelength
        self.wavelength_dict = {
            0: np.array(4.5e-7),    # 'B'
            1: np.array(5.2e-7),    # 'G'
            2: np.array(6.35e-7)    # 'R' (635nm, 2026-10-12 corrected from 638)
        }
        self.channel = channel
        self.wavelength = self.wavelength_dict[channel]
        self.linear_conv = linear_conv
        self.band_limit = band_limit
        self.band_limit_mode = band_limit_mode
        self.soft_aperture_transition = soft_aperture_transition
        self.soft_aperture_gaussian_sigma = soft_aperture_gaussian_sigma
        self.soft_aperture_order = soft_aperture_order
        self.learnable_aperture = learnable_aperture
        self._transfer_static = {}
        self._backward_layer_cache = {}  # per-layer straight-to-SLM transfers (direct_sum mode)
        self._validate_band_limit_config()
        self.factor = factor
        self.device = Hyperparams.device
        

        self.first_z = first_z
        self.delta_z = delta_z
        
        self.layer_num = layer_num
        self.LCoS_res_h = LCoS_res_h
        self.LCoS_res_w = LCoS_res_w
        self.LCoS_pitch = LCoS_pitch
        
        self.LCoS_LC_h = self.LCoS_res_h * self.LCoS_pitch
        self.LCoS_LC_w = self.LCoS_res_w * self.LCoS_pitch
        self.dtype_t = torch.float32
        self.dtype_n = np.float32
        
        self.phase_grating = self.phase_grating_init(grating_type=grating_type)
        
        # Pre-calculate transfer function (separated into spatial term 's' and global term 'g')
        # ASM backward transfer function
        self.h_backward_delta_s, self.h_backward_delta_g = self.precal_h(prop_z=self.delta_z)
        backward_z = -(self.first_z + self.delta_z * (self.layer_num - 1))
        self.h_backward_s, self.h_backward_g = self.precal_h(prop_z=backward_z)
        
        # ASM first forward transfer function
        self.h_forward_s, self.h_forward_g = self.precal_h(prop_z=self.first_z, factor=self.factor)
        self.h_forward_df_s, self.h_forward_df_g = self.precal_h(prop_z=self.first_z, factor=self.factor)
        
        # ASM delta forward transfer function
        self.h_forward_delta_s, self.h_forward_delta_g = self.precal_h(prop_z=self.delta_z, factor=self.factor)

        # Learn mode: build static cache (freq coords, hard support, spatial phase)
        # that is shared across all five distances, then re-generate initial transfers.
        if self.band_limit and self.band_limit_mode == "learn":
            self._build_static_transfer_cache()
            self._rebuild_learn_transfers()


    def _validate_band_limit_config(self):
        if not self.band_limit:
            return
        if self.band_limit_mode == "learn":
            if self.learnable_aperture is None:
                raise ValueError("band_limit_mode='learn' requires learnable_aperture to be provided.")
            return  # learn mode: skip static parameter checks, params live in LearnableTukeyAperture
        if self.band_limit_mode not in self.SUPPORTED_BAND_LIMIT_MODES:
            supported = ", ".join(sorted(self.SUPPORTED_BAND_LIMIT_MODES))
            raise ValueError(f"Unsupported band_limit_mode '{self.band_limit_mode}'. Choose from: {supported}.")
        if not 0 < self.soft_aperture_transition <= 1:
            raise ValueError("soft_aperture_transition must be in the interval (0, 1].")
        if self.soft_aperture_gaussian_sigma <= 0:
            raise ValueError("soft_aperture_gaussian_sigma must be greater than 0.")
        if not isinstance(self.soft_aperture_order, int) or self.soft_aperture_order <= 0 or self.soft_aperture_order % 2:
            raise ValueError("soft_aperture_order must be a positive even integer.")

    def _band_limit_window(self, FX, FY, fx_max, fy_max):
        hard_window = ((np.abs(FX) < fx_max) & (np.abs(FY) < fy_max)).astype(self.dtype_n)
        if self.band_limit_mode == "hard":
            return hard_window

        qx = np.abs(FX) / fx_max
        qy = np.abs(FY) / fy_max
        if self.band_limit_mode == "tukey":
            transition = self.soft_aperture_transition

            def tukey_1d(q):
                window = np.ones_like(q, dtype=self.dtype_n)
                edge = (q > 1 - transition) & (q < 1)
                window[edge] = 0.5 * (1 + np.cos(np.pi * (q[edge] - 1 + transition) / transition))
                window[q >= 1] = 0
                return window

            window = tukey_1d(qx) * tukey_1d(qy)
        elif self.band_limit_mode == "cosine":
            # w(q) = cos(pi/2 * q),  q in [0, 1)
            window = np.cos(np.pi / 2 * qx, dtype=self.dtype_n) * np.cos(
                np.pi / 2 * qy, dtype=self.dtype_n,
            )
        elif self.band_limit_mode == "hann":
            # w(q) = 0.5 * (1 + cos(pi * q))
            wx = 0.5 * (1 + np.cos(np.pi * qx, dtype=self.dtype_n))
            wy = 0.5 * (1 + np.cos(np.pi * qy, dtype=self.dtype_n))
            window = wx * wy
        elif self.band_limit_mode == "hamming":
            # w(q) = 0.54 + 0.46 * cos(pi * q)
            wx = 0.54 + 0.46 * np.cos(np.pi * qx, dtype=self.dtype_n)
            wy = 0.54 + 0.46 * np.cos(np.pi * qy, dtype=self.dtype_n)
            window = wx * wy
        elif self.band_limit_mode == "blackman":
            # w(q) = 0.42 + 0.5*cos(pi*q) + 0.08*cos(2*pi*q)

            def blackman_1d(q):
                return (
                    0.42
                    + 0.5 * np.cos(np.pi * q, dtype=self.dtype_n)
                    + 0.08 * np.cos(2 * np.pi * q, dtype=self.dtype_n)
                )

            window = blackman_1d(qx) * blackman_1d(qy)
        elif self.band_limit_mode == "gaussian":
            sigma = self.soft_aperture_gaussian_sigma
            window = np.exp(-0.5 * ((qx / sigma) ** 2 + (qy / sigma) ** 2))
        else:  # super_gaussian
            sigma = self.soft_aperture_gaussian_sigma
            order = self.soft_aperture_order
            window = np.exp(-0.5 * ((qx / sigma) ** order + (qy / sigma) ** order))

        return (window * hard_window).astype(self.dtype_n)

    def phase_grating_init(self, grating_type='vertical'): 
        """
        Initialize phase grating, supporting vertical, horizontal, and 2D gratings.

        Args:
            grating_type (str): Grating type, options include 'vertical', 'horizontal', '2d'.
                                'vertical' for vertical grating,
                                'horizontal' for horizontal grating,
                                '2d' for 2D grating.
        Returns:
            row_D_phase_grating (torch.Tensor): Initialized grating.
        """
        # Create a phase matrix with all zeros
        phase_grating = torch.zeros((1, 1, self.LCoS_res_h, self.LCoS_res_w)).to(self.device)

        if grating_type == 'vertical':
            # Vertical grating: generate grating in width direction (set π phase for every other column)
            phase_grating[..., 0::2, :] = np.pi
        elif grating_type == 'vertical4':
            # Vertical grating variant: generate grating in width direction (set π phase for every 3rd and 4th column)
            phase_grating[..., 0::3, :] = np.pi
            phase_grating[..., 0::4, :] = np.pi
        elif grating_type == 'horizontal':
            # Horizontal grating: generate grating in height direction (set π phase for every other row)
            phase_grating[..., :, 0::2] = np.pi
        elif grating_type == 'horizontal4':
            # Horizontal grating variant: generate grating in height direction (set π phase for every 3rd and 4th row)
            phase_grating[..., :, 0::3] = np.pi
            phase_grating[..., :, 0::4] = np.pi
        elif grating_type == '2d':
            # 2D grating: generate grating in both height and width directions (checkerboard pattern)
            phase_grating[..., 0::2, 0::2] = np.pi
            phase_grating[..., 1::2, 1::2] = np.pi
        elif grating_type == '2d4':
            # 2D grating variant: generate grating in both directions (checkerboard pattern with 3rd and 4th pattern)
            phase_grating[..., 0::3, 0::3] = np.pi
            phase_grating[..., 0::4, 0::4] = np.pi
            phase_grating[..., 1::3, 1::3] = np.pi
            phase_grating[..., 1::4, 1::4] = np.pi
        else:
            raise ValueError("Invalid grating_type. Choose from 'vertical', 'horizontal', or '2d'.")
        
        return phase_grating


    def precal_h(self, prop_z, factor=1.0):
        # Linear convolution
        num_y = self.LCoS_res_h * 2 if self.linear_conv else self.LCoS_res_h
        num_x = self.LCoS_res_w * 2 if self.linear_conv else self.LCoS_res_w

        y, x = (self.LCoS_pitch * float(num_y), self.LCoS_pitch * float(num_x))

        fy = np.linspace(-1 / (2 * self.LCoS_pitch) + 0.5 / (2 * y), 1 / (2 * self.LCoS_pitch) - 0.5 / (2 * y), num_y).astype(self.dtype_n)
        fx = np.linspace(-1 / (2 * self.LCoS_pitch) + 0.5 / (2 * x), 1 / (2 * self.LCoS_pitch) - 0.5 / (2 * x), num_x).astype(self.dtype_n)
        FX, FY = np.meshgrid(fx, fy)

        # Core modification: separate global phase and spatial phase
        k = 2 * np.pi / self.wavelength
        
        # 1. Global Phase Term
        # Phase offset caused by propagation, independent of spatial frequency (fx, fy)
        global_phase_term_Hg = torch.exp(torch.tensor(1j * k * prop_z, dtype=torch.complex64)).to(self.device)

        # 2. Spatial/Structural Phase Term
        # Phase change dependent on spatial frequency (fx, fy), which determines the structure of the diffraction pattern
        term_inside_sqrt = 1.0 - (self.wavelength * FX)**2 - (self.wavelength * FY)**2
        
        # Handle evanescent waves, avoid taking square root of negative numbers
        # When term_inside_sqrt < 0, sqrt will produce imaginary numbers, exp(j*k*z*j*...) = exp(-k*z*...) becomes a decay term
        # We directly set its phase contribution to 0 here, as they decay in the far field
        phase_spatial_numpy = k * prop_z * (np.sqrt(np.maximum(0, term_inside_sqrt)) - 1.0)
        
        H_prop_z_s = torch.tensor(phase_spatial_numpy, dtype=self.dtype_t).unsqueeze(0).unsqueeze(0).to(self.device)

        if self.band_limit:
            theta_y = np.arcsin(self.wavelength / self.LCoS_pitch)
            theta_x = np.arcsin(self.wavelength / self.LCoS_pitch)
            zmaxx = max(x / np.tan(theta_x), abs(prop_z))
            zmaxy = max(y / np.tan(theta_y), abs(prop_z))
            fx_max = 1 / np.sqrt((2 * zmaxx * (1 / x)) ** 2 + 1) / self.wavelength * factor
            fy_max = 1 / np.sqrt((2 * zmaxy * (1 / y)) ** 2 + 1) / self.wavelength * factor
            H_filter = torch.tensor(
                self._band_limit_window(FX, FY, fx_max, fy_max),
                dtype=self.dtype_t,
            ).to(self.device)
        else:
            H_filter = torch.tensor(1, dtype=self.dtype_t).to(self.device)
        
        transf_func_in_s = torch.polar(H_filter, H_prop_z_s)
        transf_func_H_s = torch.fft.ifftshift(transf_func_in_s)
        
        return transf_func_H_s, global_phase_term_Hg

    def prop_asm(self, transf_func_H_s, global_phase_term_Hg, u0=None, amp_in=None, phs_in=None):
        # ASM propagation (corrected physical model)
        if u0 is None:
            amp_in = amp_in if amp_in is not None else torch.ones_like(phs_in)
            phs_in = phs_in if phs_in is not None else torch.zeros_like(amp_in)
            u0 = torch.polar(amp_in, phs_in)

        b, c, h, w = u0.size()
        if self.linear_conv:
            u0 = nn.ReflectionPad2d((w // 2, w // 2, h // 2, h // 2))(u0)

        # U1 = torch.fft.fftn(torch.fft.ifftshift(u0) / np.sqrt(h * w), dim=(-2, -1), norm='ortho')
        U1 = torch.fft.fftn(torch.fft.ifftshift(u0), dim=(-2, -1), norm='ortho')
        
        # Core correction: combine spatial and global transfer functions in Fourier domain
        # H_complete = transf_func_H_s * global_phase_term_Hg
        U2 = transf_func_H_s * global_phase_term_Hg * U1
        
        # u_complete = torch.fft.ifftshift(torch.fft.ifftn(U2 * np.sqrt(h * w), dim=(-2, -1), norm='ortho'))
        u_complete = torch.fft.ifftshift(torch.fft.ifftn(U2, dim=(-2, -1), norm='ortho'))
        
        if self.linear_conv:
            u_complete = u_complete[..., int(h / 2):int(h / 2) + h, int(w / 2):int(w / 2) + w]
            
        return u_complete

    # ------------------------------------------------------------------
    #  learn-mode: static cache + dynamic transfer assembly
    # ------------------------------------------------------------------
    _TRANSFER_SPECS = {
        "backward_delta": ("delta_z", 1.0),
        "backward":        ("backward_z", 1.0),
        "forward":         ("first_z", "factor"),
        "forward_df":      ("first_z", "factor"),
        "forward_delta":   ("delta_z", "factor"),
    }

    def _build_static_transfer_cache(self):
        """Pre-compute and cache everything that does NOT depend on learnable params.

        For each of the five standard distances, store:
            qx, qy          – normalised frequency grids   (H, W) float32 tensors
            hard_window     – binary band-limit support     (H, W) float32 tensor
            H_prop_z_s      – spatial phase (radians)       (1, 1, H, W) float32
            global_phase_Hg – scalar complex64 global phase
        """
        specs = {
            "backward_delta": (self.delta_z, 1.0),
            "backward":        (-(self.first_z + self.delta_z * (self.layer_num - 1)), 1.0),
            "forward":         (self.first_z, self.factor),
            "forward_df":      (self.first_z, self.factor),
            "forward_delta":   (self.delta_z, self.factor),
        }
        # Per-layer straight-to-SLM transfers (used by "direct_sum" compositing):
        # layer i sits at distance first_z + i*delta_z, so it propagates back by
        # -(first_z + i*delta_z) to reach the SLM plane.
        for layer_index in range(self.layer_num):
            specs[f"backward_layer_{layer_index}"] = (-(self.first_z + self.delta_z * layer_index), 1.0)
        for name, (prop_z, factor) in specs.items():
            num_y = self.LCoS_res_h * 2 if self.linear_conv else self.LCoS_res_h
            num_x = self.LCoS_res_w * 2 if self.linear_conv else self.LCoS_res_w
            y_p, x_p = self.LCoS_pitch * float(num_y), self.LCoS_pitch * float(num_x)

            fy_np = np.linspace(
                -1 / (2 * self.LCoS_pitch) + 0.5 / (2 * y_p),
                1 / (2 * self.LCoS_pitch) - 0.5 / (2 * y_p),
                num_y,
            ).astype(self.dtype_n)
            fx_np = np.linspace(
                -1 / (2 * self.LCoS_pitch) + 0.5 / (2 * x_p),
                1 / (2 * self.LCoS_pitch) - 0.5 / (2 * x_p),
                num_x,
            ).astype(self.dtype_n)
            FX_np, FY_np = np.meshgrid(fx_np, fy_np)

            # hard support
            theta_y = np.arcsin(self.wavelength / self.LCoS_pitch)
            theta_x = np.arcsin(self.wavelength / self.LCoS_pitch)
            zmaxx = max(x_p / np.tan(theta_x), abs(prop_z))
            zmaxy = max(y_p / np.tan(theta_y), abs(prop_z))
            fx_max = 1 / np.sqrt((2 * zmaxx * (1 / x_p)) ** 2 + 1) / self.wavelength * factor
            fy_max = 1 / np.sqrt((2 * zmaxy * (1 / y_p)) ** 2 + 1) / self.wavelength * factor

            hard_np = ((np.abs(FX_np) < fx_max) & (np.abs(FY_np) < fy_max)).astype(self.dtype_n)
            hard_window = torch.tensor(hard_np, dtype=self.dtype_t).to(self.device)

            # normalised q
            qx = torch.tensor(np.abs(FX_np) / fx_max, dtype=self.dtype_t).to(self.device)
            qy = torch.tensor(np.abs(FY_np) / fy_max, dtype=self.dtype_t).to(self.device)

            # spatial phase
            k = 2 * np.pi / self.wavelength
            term_inside = 1.0 - (self.wavelength * FX_np) ** 2 - (self.wavelength * FY_np) ** 2
            phase_np = k * prop_z * (np.sqrt(np.maximum(0, term_inside)) - 1.0)
            H_prop_z_s = torch.tensor(phase_np, dtype=self.dtype_t).unsqueeze(0).unsqueeze(0).to(self.device)

            # global phase
            global_phase = torch.exp(torch.tensor(1j * k * prop_z, dtype=torch.complex64)).to(self.device)

            self._transfer_static[name] = {
                "qx": qx,
                "qy": qy,
                "hard_window": hard_window,
                "H_prop_z_s": H_prop_z_s,
                "global_phase_Hg": global_phase,
            }

    def _rebuild_learn_transfers(self):
        """Rebuild all five transfer functions from static cache + learnable aperture."""
        for name in self.TRANSFER_NAMES:
            s, g = self._assemble_transfer(name)
            setattr(self, f"h_{name}_s", s)
            setattr(self, f"h_{name}_g", g)

    def _assemble_transfer(self, name):
        """Build transfer function (s, g) for one distance using current params."""
        static = self._transfer_static[name]
        window = self.learnable_aperture.frequency_window(
            static["qx"], static["qy"], static["hard_window"],
        )
        transf_s = torch.polar(window, static["H_prop_z_s"])
        transf_s = torch.fft.ifftshift(transf_s)
        return transf_s, static["global_phase_Hg"]

    def get_transfer(self, name):
        """Return (spatial_transfer, global_phase) for the named distance.

        For fixed modes this reads the pre-cached attribute.
        For learn mode it dynamically assembles from the static cache.
        """
        if self.band_limit and self.band_limit_mode == "learn":
            return self._assemble_transfer(name)
        return (
            getattr(self, f"h_{name}_s"),
            getattr(self, f"h_{name}_g"),
        )

    def get_backward_layer_transfer(self, layer_index):
        """Return (spatial_transfer, global_phase) to back-propagate the field at
        layer ``layer_index`` (0 = closest to the SLM, distance first_z + i*delta_z)
        straight back to the SLM plane, i.e. prop_z = -(first_z + i*delta_z).

        Used by the "direct_sum" compositing mode: each layer's content is propagated
        from its own depth plane to the SLM independently and the results are summed.
        Each layer distance gets its own band-limit window (closer layers keep a wider
        passband). Fixed modes are cached per instance; learn mode is assembled on
        demand from the static cache so the current aperture params are always used.
        """
        if self.band_limit and self.band_limit_mode == "learn":
            return self._assemble_transfer(f"backward_layer_{layer_index}")
        if layer_index in self._backward_layer_cache:
            return self._backward_layer_cache[layer_index]
        prop_z = -(self.first_z + self.delta_z * layer_index)
        s, g = self.precal_h(prop_z=prop_z)
        self._backward_layer_cache[layer_index] = (s, g)
        return self._backward_layer_cache[layer_index]


# if __name__ == '__main__':
#     # Test case
#     optics = Optics(2, 0.010, 0.005*2**0, 2**2)
#
#     # Test distance_int_wavelength_process method
#     test_z = 0.005
#     processed_z = optics.distance_int_wavelength_process(test_z)
#     # Test distance_int_wavelength_process method
#     test_z = 0.005
#     processed_z = optics.distance_int_wavelength_process(test_z)
