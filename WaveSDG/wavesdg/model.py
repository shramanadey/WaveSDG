"""ResNet-18 U-Net with WISER-refined skips and deep supervision."""

from typing import NamedTuple, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from .config import DEFAULT_CONFIG, WaveSDGConfig
from .wiser import WISER, ConvBlockSame


class WaveSDGOutput(NamedTuple):
    """Raw segmentation logits, mean skip orthogonality loss, and optional stage logits."""

    logits: Tensor
    orthogonality_loss: Tensor
    ds_logits: Optional[dict[str, Tensor]]


class DecoderBlock(nn.Module):
    """Learned 2× upsampling followed by additive skip fusion and convolutions."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlockSame(out_channels).net

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.up(x)
        if skip.shape[-2:] != x.shape[-2:]:
            skip = F.interpolate(skip, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(x + skip)


class WaveSDG(nn.Module):
    """Segment RGB fundus images with a WISER block on each of four encoder skips."""

    def __init__(
        self,
        num_classes: Optional[int] = None,
        *,
        config: WaveSDGConfig = DEFAULT_CONFIG,
        pretrained: Optional[bool] = None,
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
        if config.encoder != "resnet18":
            raise ValueError("WaveSDG requires a ResNet-18 encoder.")
        num_classes = config.num_classes if num_classes is None else num_classes
        pretrained = config.pretrained if pretrained is None else pretrained
        self.use_deep_supervision = config.use_deep_supervision
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        # The source registers both paths to these modules in its state dict.
        self.conv1 = self.backbone.conv1
        self.bn1 = self.backbone.bn1
        self.relu = self.backbone.relu
        self.maxpool = self.backbone.maxpool
        self.layer1 = self.backbone.layer1
        self.layer2 = self.backbone.layer2
        self.layer3 = self.backbone.layer3
        self.layer4 = self.backbone.layer4

        wiser_options = {
            "config": config,
            "residual_alpha": residual_alpha,
            "selector_epsilon": selector_epsilon,
            "edge_threshold_beta": edge_threshold_beta,
            "use_sigmoid_selector": use_sigmoid_selector,
            "ortho_eps": ortho_eps,
            "edge_energy_min": edge_energy_min,
            "edge_energy_max": edge_energy_max,
            "use_adaptive_e_threshold": use_adaptive_e_threshold,
        }
        self.filt_s1 = WISER(64, **wiser_options)
        self.filt_s2 = WISER(64, **wiser_options)
        self.filt_s3 = WISER(128, **wiser_options)
        self.filt_s4 = WISER(256, **wiser_options)

        self.bottleneck = ConvBlockSame(512).net
        self.dec4 = DecoderBlock(512, 256)
        self.dec3 = DecoderBlock(256, 128)
        self.dec2 = DecoderBlock(128, 64)
        self.dec1 = DecoderBlock(64, 64)

        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.final_conv = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, 1),
        )
        self.ds_head4 = nn.Conv2d(256, num_classes, 1)
        self.ds_head3 = nn.Conv2d(128, num_classes, 1)
        self.ds_head2 = nn.Conv2d(64, num_classes, 1)

    def forward(self, x: Tensor, *, return_ds: Optional[bool] = None) -> WaveSDGOutput:
        """Return (logits, orthogonality_loss, ds_logits), with deep supervision on in training by default."""
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected RGB images with shape (B, 3, H, W).")
        if return_ds is None:
            return_ds = self.training and self.use_deep_supervision

        s1 = self.relu(self.bn1(self.conv1(x)))
        s2 = self.layer1(self.maxpool(s1))
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        bottleneck = self.bottleneck(self.layer4(s4))

        skip1, loss1 = self.filt_s1(s1, return_orthogonality=True)
        skip2, loss2 = self.filt_s2(s2, return_orthogonality=True)
        skip3, loss3 = self.filt_s3(s3, return_orthogonality=True)
        skip4, loss4 = self.filt_s4(s4, return_orthogonality=True)

        d4 = self.dec4(bottleneck, skip4)
        d3 = self.dec3(d4, skip3)
        d2 = self.dec2(d3, skip2)
        d1 = self.dec1(d2, skip1)
        logits = self.final_conv(self.final_up(d1))

        assert loss1 is not None and loss2 is not None and loss3 is not None and loss4 is not None
        shallow_loss = torch.stack((loss1, loss2)).mean()
        deep_loss = torch.stack((loss3, loss4)).mean()
        mean_loss = 0.5 * (shallow_loss + deep_loss)
        ds_logits = None
        if return_ds:
            ds_logits = {
                "ds2": self.ds_head2(d2),
                "ds3": self.ds_head3(d3),
                "ds4": self.ds_head4(d4),
            }
        return WaveSDGOutput(logits, mean_loss, ds_logits)


ResNet18_UNet_WaveletSkips = WaveSDG
