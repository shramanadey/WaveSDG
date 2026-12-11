# WaveSDG: Wavelet-Guided Single-Source Domain Generalization in Fundus Image Segmentation

WaveSDG is a PyTorch model for optic disc and optic cup segmentation under single-source domain generalization. It introduces **Wavelet-based Inter-band Structure Extraction and Refinement (WISER)** modules in the encoder–decoder skip connections to refine low-frequency representations and selectively modulate directional high-frequency responses.

## Architecture

- **Encoder and decoder.** An ImageNet-pretrained ResNet-18 supplies four skip features to a U-Net decoder. The decoder upsamples with transposed convolutions and adds the WISER-refined skips.
- **Haar decomposition and LL refinement.** Each WISER module applies a fixed, channel-wise 2-D Haar transform to produce LL, LH, HL, and HH. Two Conv–ReLU branches process raw LL and instance-normalized LL, respectively. The normalized LL and refinement branch output are added to form the refined LL band.
- **Edge Booster and Edge Selector.** The booster thresholds the normalized LH/HL edge energy, and the selector predicts a sigmoid gate from the LL refinement branch. Their product modulates both directional bands. WISER zeros HH, reconstructs the skip with the inverse Haar transform, and adds a weighted residual from the original skip.
- **Orthogonality and deep supervision.** Squared centered cosine similarity regularizes the globally pooled LL branch descriptors. Three auxiliary decoder heads supply bilinearly upsampled logits for deep supervision.

## Installation

Use Python 3.9 or later. Replace `<owner>` with the repository owner. The only direct dependencies are PyTorch and torchvision.

```bash
git clone "https://github.com/<owner>/WaveSDG.git"
cd WaveSDG
python -m pip install -r requirements.txt
```

## Model initialization

```python
import torch
from wavesdg import WaveSDG

model = WaveSDG(pretrained=False)

x = torch.randn(1, 3, 512, 512)

model.eval()

with torch.no_grad():
    logits, _, _ = model(x)

print(logits.shape)
```

```text
torch.Size([1, 3, 512, 512])
```

The output channels are raw logits for background, optic disc, and optic cup, in that order. `WaveSDG()` uses ImageNet-pretrained encoder weights by default.

## Published defaults

| Component | Default |
| --- | --- |
| Input and output | `512 × 512` RGB input, three segmentation classes |
| Encoder and decoder | ImageNet-pretrained ResNet-18, additive U-Net decoder |
| WISER skips | Four skips with `64`, `64`, `128`, and `256` channels |
| Edge Booster | Energy clipped to `[0, 2]`, threshold `mean + 0.5 × population std` |
| Edge Selector and residual | Sigmoid gate with `ε = 1.0`, skip residual `α = 0.05` |
| Main Dice | Softmax Dice averaged across samples and classes, including background, with smoothing `1e-5` |
| Deep supervision | Stages 2, 3, and 4 weighted `0.1`, `0.2`, and `0.2` |
| Orthogonality | Normalization epsilon `1e-6`. Weight is zero through epoch 5, rises linearly to `0.5` at epoch 15, then stays at `0.5`. |

The release uses the manuscript’s `α = 0.05`. Some notebook entry points defaulted to `0.5`. The globally pooled orthogonality loss is applied at all four skips, as in the notebook’s active model path. The Dice reduction matches the original MONAI configuration and is implemented directly in PyTorch.

## Citation

```bibtex
@misc{wavesdg,
  author = {<Author names>},
  title = {Wavelet-Guided Single-Source Domain Generalization in Fundus Image Segmentation},
  year = {<Year>},
  howpublished = {<Venue or repository, if applicable>},
  url = {<Manuscript URL, if available>}
}
```

## License

This release is derived from the supplied WaveSDG implementation in `unet_wsc_v5_7_aug.py`. PyTorch and torchvision are external dependencies used under their respective licenses. See [LICENSE](LICENSE) for the WaveSDG code’s terms.
