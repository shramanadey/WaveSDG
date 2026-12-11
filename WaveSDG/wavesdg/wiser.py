"""Wavelet-based Inter-band Structure Extraction and Refinement (WISER)."""

from typing import Optional

import torch
from torch import Tensor, nn

from .config import DEFAULT_CONFIG, WaveSDGConfig
from .losses import orthogonality_loss
from .wavelet import FixedHaarDWT, FixedHaarIDWT


class ConvBlockSame(nn.Module):
    """Two 3 × 3 Conv–ReLU layers that preserve channels and spatial size."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class StyleContentWaveletFilter(nn.Module):
    """Refine one encoder skip using manuscript Eqs. (1)–(12)."""

    def __init__(
        self,
        channels: int,
        *,
        config: WaveSDGConfig = DEFAULT_CONFIG,
        residual_alpha: Optional[float] = None,
        selector_epsilon: Optional[float] = None,
        edge_threshold_beta: Optional[float] = None,
        use_sigmoid_selector: Optional[bool] = None,
        ortho_eps: Optional[float] = None,
        edge_energy_min: Optional[float] = None,
        edge_energy_max: Optional[float] = None,
        use_adaptive_e_threshold: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.residual_alpha = config.alpha if residual_alpha is None else residual_alpha
        self.selector_epsilon = config.epsilon if selector_epsilon is None else selector_epsilon
        self.edge_threshold_beta = config.beta if edge_threshold_beta is None else edge_threshold_beta
        self.use_sigmoid_selector = (
            config.use_sigmoid_selector if use_sigmoid_selector is None else use_sigmoid_selector
        )
        self.ortho_eps = config.ortho_eps if ortho_eps is None else ortho_eps
        self.edge_energy_min = config.edge_E_min if edge_energy_min is None else edge_energy_min
        self.edge_energy_max = config.edge_E_max if edge_energy_max is None else edge_energy_max
        self.use_adaptive_e_threshold = (
            config.use_adaptive_e_threshold if use_adaptive_e_threshold is None else use_adaptive_e_threshold
        )
        self.edge_energy_eps = config.edge_energy_eps

        self.dwt = FixedHaarDWT(channels)
        self.idwt = FixedHaarIDWT(channels)
        self.phi_s = ConvBlockSame(channels)  # Reference branch (phi_r in the paper).
        self.phi_c = ConvBlockSame(channels)
        self.in_ll = nn.InstanceNorm2d(channels, affine=False, eps=config.instance_norm_eps)
        self.C1 = nn.Conv2d(channels, 1, kernel_size=1)
        nn.init.zeros_(self.C1.bias)

    def forward(
        self, x: Tensor, *, return_orthogonality: bool = False
    ) -> tuple[Tensor, Optional[Tensor]]:
        """Return the refined skip and optionally compute the loss through both LL branches."""
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"Expected a (B, {self.channels}, H, W) feature map.")
        height, width = x.shape[-2:]
        if height % 2 or width % 2 or height < 2 or width < 2 or height * width <= 4:
            raise ValueError(
                "WISER needs positive even spatial dimensions and at least two LL coefficients per channel."
            )

        ll, lh, hl, hh = self.dwt(x).unflatten(1, (self.channels, 4)).unbind(dim=2)
        ll_normalized = self.in_ll(ll)
        content = self.phi_c(ll_normalized)
        loss = None
        if return_orthogonality:
            reference = self.phi_s(ll)
            loss = orthogonality_loss(content, reference, eps=self.ortho_eps)

        # Edge Booster: normalize directional energy and suppress weak responses.
        energy = (lh.abs() + hl.abs()).mean(dim=1, keepdim=True)
        mean_energy = energy.mean(dim=(2, 3), keepdim=True).clamp_min(self.edge_energy_eps)
        normalized = (energy / mean_energy).clamp(self.edge_energy_min, self.edge_energy_max)
        effective_energy = normalized
        if self.use_adaptive_e_threshold:
            mean = normalized.mean(dim=(2, 3), keepdim=True)
            std = normalized.std(dim=(2, 3), keepdim=True, unbiased=False)  # Population standard deviation.
            threshold = mean + self.edge_threshold_beta * std
            effective_energy = normalized * (normalized >= threshold).to(normalized.dtype)
        effective_energy = effective_energy.repeat(1, self.channels, 1, 1)

        # Edge Selector: apply one content-derived gate across all channels.
        gate = self.C1(content)
        if self.use_sigmoid_selector:
            gate = gate.sigmoid()
        gate = gate.repeat(1, self.channels, 1, 1)
        scale = 1.0 + self.selector_epsilon * (2.0 * gate - 1.0)
        ll_refined = ll_normalized + content
        lh_refined = lh * scale * effective_energy
        hl_refined = hl * scale * effective_energy
        hh_refined = torch.zeros_like(hh)
        bands = torch.stack((ll_refined, lh_refined, hl_refined, hh_refined), dim=2)
        reconstructed = self.idwt(bands.flatten(1, 2))
        return self.residual_alpha * x + reconstructed, loss


WISER = StyleContentWaveletFilter
