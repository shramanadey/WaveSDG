"""WaveSDG training objectives from manuscript Eqs. (3) and (13)–(16)."""

from typing import TYPE_CHECKING, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import DEFAULT_CONFIG, WaveSDGConfig

if TYPE_CHECKING:
    from .model import WaveSDGOutput


def orthogonality_loss(
    content: Tensor, reference: Tensor, eps: float = DEFAULT_CONFIG.ortho_eps
) -> Tensor:
    """Average squared cosine similarity of centered, globally pooled descriptors."""
    content = F.adaptive_avg_pool2d(content, 1).flatten(1)
    reference = F.adaptive_avg_pool2d(reference, 1).flatten(1)
    content = content - content.mean(dim=1, keepdim=True)
    reference = reference - reference.mean(dim=1, keepdim=True)
    content = content / content.norm(dim=1, keepdim=True).clamp_min(eps)
    reference = reference / reference.norm(dim=1, keepdim=True).clamp_min(eps)
    return (content * reference).sum(dim=1).square().mean()


ortho_loss_centered_s3_s4 = orthogonality_loss


def dice_loss(logits: Tensor, target: Tensor, smooth: float = DEFAULT_CONFIG.dice_smooth) -> Tensor:
    """Compute Eq. (13) by forming a Dice ratio for each sample and class."""
    if logits.ndim != 4:
        raise ValueError("Expected logits with shape (B, C, H, W).")
    if target.ndim == 4 and target.shape[1] == 1:
        target = target.squeeze(1)
    if target.shape != (logits.shape[0], *logits.shape[-2:]):
        raise ValueError("Expected class IDs with shape (B, H, W) or (B, 1, H, W) matching logits.")

    # Large masks can overflow a float16 spatial sum even though probabilities are bounded.
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    probabilities = logits.softmax(dim=1)
    one_hot = torch.zeros(logits.shape, device=target.device, dtype=torch.float32)
    one_hot.scatter_(1, target.unsqueeze(1), 1.0)
    intersection = (one_hot * probabilities).sum(dim=(2, 3))
    denominator = one_hot.sum(dim=(2, 3)) + probabilities.sum(dim=(2, 3))
    per_class_loss = 1.0 - (2.0 * intersection + smooth) / (denominator + smooth)
    return per_class_loss.mean()


def dice_loss_ds(logits: Tensor, target: Tensor, *, smooth: float = DEFAULT_CONFIG.dice_smooth) -> Tensor:
    """Resize auxiliary logits to the mask resolution and apply Dice loss."""
    if logits.shape[-2:] != target.shape[-2:]:
        logits = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
    return dice_loss(logits, target, smooth=smooth)


def deep_supervision_loss(
    ds_logits: dict[str, Tensor],
    target: Tensor,
    weights: tuple[float, float, float] = DEFAULT_CONFIG.auxiliary_weights,
    *,
    smooth: float = DEFAULT_CONFIG.dice_smooth,
) -> Tensor:
    """Sum the resized stage 2, 3, and 4 Dice losses with their respective weights."""
    w2, w3, w4 = weights
    loss = ds_logits["ds2"].new_zeros(())
    # Preserve the notebook's accumulation order.
    for stage, weight in (("ds4", w4), ("ds3", w3), ("ds2", w2)):
        if weight:
            loss = loss + weight * dice_loss_ds(ds_logits[stage], target, smooth=smooth)
    return loss


def get_lambda_ortho(
    epoch: int,
    *,
    max_weight: float = DEFAULT_CONFIG.lambda_max,
    warmup_epochs: int = DEFAULT_CONFIG.ortho_warmup_epochs,
    ramp_epochs: int = DEFAULT_CONFIG.ortho_ramp_epochs,
) -> float:
    """Return the orthogonality weight at the given one-based epoch."""
    if epoch < 1:
        raise ValueError("epoch must start at 1.")
    elapsed = epoch - warmup_epochs
    if elapsed <= 0:
        return 0.0
    if elapsed >= ramp_epochs:
        return max_weight
    return max_weight * elapsed / ramp_epochs


class WaveSDGLoss(nn.Module):
    """Combine main Dice, auxiliary Dice, and scheduled orthogonality losses."""

    def __init__(
        self,
        *,
        config: WaveSDGConfig = DEFAULT_CONFIG,
        auxiliary_weights: Optional[tuple[float, float, float]] = None,
        max_orthogonality_weight: Optional[float] = None,
        warmup_epochs: Optional[int] = None,
        ramp_epochs: Optional[int] = None,
    ) -> None:
        super().__init__()
        auxiliary_weights = config.auxiliary_weights if auxiliary_weights is None else auxiliary_weights
        max_orthogonality_weight = (
            config.lambda_max if max_orthogonality_weight is None else max_orthogonality_weight
        )
        warmup_epochs = config.ortho_warmup_epochs if warmup_epochs is None else warmup_epochs
        ramp_epochs = config.ortho_ramp_epochs if ramp_epochs is None else ramp_epochs
        if len(auxiliary_weights) != 3 or any(weight < 0 for weight in auxiliary_weights):
            raise ValueError("Provide three nonnegative weights for decoder stages 2, 3, and 4.")
        if min(max_orthogonality_weight, warmup_epochs, ramp_epochs) < 0:
            raise ValueError("The orthogonality weight and schedule lengths must be nonnegative.")
        self.auxiliary_weights = auxiliary_weights
        self.max_orthogonality_weight = max_orthogonality_weight
        self.warmup_epochs = warmup_epochs
        self.ramp_epochs = ramp_epochs
        self.dice_smooth = config.dice_smooth
        self.use_deep_supervision = config.use_deep_supervision

    def orthogonality_weight(self, epoch: int) -> float:
        """Return the orthogonality weight at the given one-based epoch."""
        return get_lambda_ortho(
            epoch, max_weight=self.max_orthogonality_weight,
            warmup_epochs=self.warmup_epochs, ramp_epochs=self.ramp_epochs,
        )

    def forward(self, output: "WaveSDGOutput", target: Tensor, *, epoch: int) -> Tensor:
        """Return the scalar objective for integer class-ID masks (torch.long)."""
        orthogonality_weight = self.orthogonality_weight(epoch)
        main_loss = dice_loss(output.logits, target, smooth=self.dice_smooth)
        auxiliary_loss = main_loss.new_zeros(())
        if self.use_deep_supervision and output.ds_logits is not None:
            auxiliary_loss = deep_supervision_loss(
                output.ds_logits, target, self.auxiliary_weights, smooth=self.dice_smooth
            )
        return main_loss + auxiliary_loss + orthogonality_weight * output.orthogonality_loss
