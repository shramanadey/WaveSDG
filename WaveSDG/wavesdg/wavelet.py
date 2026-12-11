"""Fixed channel-wise Haar decomposition and reconstruction."""

from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def make_haar_kernels(
    device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build the fixed LL, LH, HL, and HH kernels in the notebook's order."""
    basis = torch.tensor(
        [
            [[0.5, 0.5], [0.5, 0.5]],
            [[-0.5, -0.5], [0.5, 0.5]],
            [[-0.5, 0.5], [-0.5, 0.5]],
            [[0.5, -0.5], [-0.5, 0.5]],
        ],
        device=device,
        dtype=dtype,
    )
    return basis.unbind(dim=0)


class _FixedHaar(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        kernels = torch.stack(make_haar_kernels()).unsqueeze(1).repeat(channels, 1, 1, 1)
        self.register_buffer("kernels", kernels, persistent=False)

    def _kernels_for(self, x: Tensor) -> Tensor:
        kernels = self.kernels
        if kernels.device != x.device or kernels.dtype != x.dtype:
            # A buffer first moved during inference must also work in a later backward pass.
            with torch.inference_mode(False):
                kernels = kernels.to(device=x.device, dtype=x.dtype)
            self.kernels = kernels
        return kernels


class FixedHaarDWT(_FixedHaar):
    """Apply the 2-D Haar basis independently to each input channel."""

    def forward(self, x: Tensor) -> Tensor:
        """Return (B, 4C, H//2, W//2), with LL, LH, HL, HH packed per channel."""
        return F.conv2d(x, self._kernels_for(x), stride=2, groups=self.channels)


class FixedHaarIDWT(_FixedHaar):
    """Reconstruct a feature map from packed channel-wise Haar coefficients."""

    def forward(self, coefficients: Tensor) -> Tensor:
        """Double the coefficient height and width using the same Haar basis."""
        kernels = self._kernels_for(coefficients)
        return F.conv_transpose2d(coefficients, kernels, stride=2, groups=self.channels)
