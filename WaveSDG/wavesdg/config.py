"""Published WaveSDG architecture, objective, and experimental settings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WaveSDGConfig:
    """Defaults for the WaveSDG model and its training objective."""

    num_classes: int = 3
    encoder: str = "resnet18"
    pretrained: bool = True

    alpha: float = 0.05
    beta: float = 0.5
    epsilon: float = 1.0
    edge_E_min: float = 0.0
    edge_E_max: float = 2.0
    use_adaptive_e_threshold: bool = True
    use_sigmoid_selector: bool = True
    edge_energy_eps: float = 1e-6
    instance_norm_eps: float = 1e-5

    lambda_max: float = 0.5
    ortho_eps: float = 1e-6
    ortho_warmup_epochs: int = 5
    ortho_ramp_epochs: int = 10
    dice_smooth: float = 1e-5
    use_deep_supervision: bool = True
    ds_w2: float = 0.1
    ds_w3: float = 0.2
    ds_w4: float = 0.2

    # Published experiment settings, recorded for reference.
    img_size: int = 512
    batch_size: int = 8
    learning_rate: float = 1e-4
    optimizer: str = "Adam"
    max_epochs: int = 100

    @property
    def auxiliary_weights(self) -> tuple[float, float, float]:
        """Weights in decoder stage order (2, 3, 4)."""
        return self.ds_w2, self.ds_w3, self.ds_w4


DEFAULT_CONFIG = WaveSDGConfig()
