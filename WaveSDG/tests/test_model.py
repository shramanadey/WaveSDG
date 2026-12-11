"""CPU-only WaveSDG model tests using synthetic tensors."""

import math
import unittest
from unittest.mock import patch

import torch
from torchvision.models import ResNet18_Weights

from wavesdg import WISER, WaveSDG, WaveSDGConfig
from wavesdg.wavelet import FixedHaarDWT, FixedHaarIDWT


class WaveletTests(unittest.TestCase):
    def test_dwt_packs_four_sub_bands_per_channel(self):
        image = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]], [[2.0, 0.0], [0.0, 2.0]]]])
        coefficients = FixedHaarDWT(2)(image)
        self.assertEqual(coefficients.shape, (1, 8, 1, 1))
        expected = torch.tensor([5.0, 2.0, 1.0, 0.0, 2.0, 0.0, 0.0, 2.0])
        torch.testing.assert_close(coefficients.flatten(), expected, atol=0, rtol=0)

    def test_idwt_reconstructs_unmodified_coefficients(self):
        image = torch.randn(2, 3, 12, 16, generator=torch.Generator().manual_seed(7))
        coefficients = FixedHaarDWT(3)(image)
        self.assertEqual(coefficients.shape, (2, 12, 6, 8))
        reconstructed = FixedHaarIDWT(3)(coefficients)
        torch.testing.assert_close(reconstructed, image, atol=1e-6, rtol=1e-6)


class WISERTests(unittest.TestCase):
    def test_wiser_preserves_shape_and_trains_both_ll_branches(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            wiser = WISER(4)
            skip = torch.randn(2, 4, 12, 16)

        refined, loss = wiser(skip, return_orthogonality=True)
        self.assertEqual(refined.shape, skip.shape)
        self.assertTrue(torch.isfinite(refined).all().item())
        self.assertIsNotNone(loss)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()

        for name in ("phi_s", "phi_c"):
            branch = getattr(wiser, name)
            with self.subTest(branch=name):
                for parameter in branch.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item())
                    self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    def test_wiser_thresholds_directional_bands_and_suppresses_hh(self):
        energy = torch.tensor([[0.5, 0.5], [1.28125, 1.71875]], dtype=torch.float64)
        lh = torch.stack((0.5 * energy, -energy)).unsqueeze(0)
        hl = torch.stack((0.5 * energy, torch.zeros_like(energy))).unsqueeze(0)
        ll = torch.zeros_like(lh)
        hh = torch.ones_like(lh)
        skip = FixedHaarIDWT(2)(torch.stack((ll, lh, hl, hh), dim=2).flatten(1, 2))

        wiser = WISER(2).double()
        with torch.no_grad():
            wiser.C1.bias.fill_(math.log(3.0))  # g = 0.75 and S = 1.5.
            output, _ = wiser(skip)

        effective = torch.tensor([[0.0, 0.0], [1.28125, 1.71875]], dtype=torch.float64)
        expected = torch.stack((ll, lh * 1.5 * effective, hl * 1.5 * effective, ll), dim=2)
        bands = FixedHaarDWT(2)(output - 0.05 * skip).unflatten(1, (2, 4))
        torch.testing.assert_close(bands, expected)


class ModelTests(unittest.TestCase):
    def test_offline_rgb_forward_and_deep_supervision(self):
        with patch.object(ResNet18_Weights, "get_state_dict", side_effect=AssertionError("Unexpected pretrained weights")):
            model = WaveSDG(pretrained=False).eval()

        image = torch.randn(1, 3, 256, 256, generator=torch.Generator().manual_seed(7))
        with torch.inference_mode():
            logits, ortho_loss, ds_logits = model(image, return_ds=True)

        self.assertEqual(logits.shape, (1, 3, 256, 256))
        self.assertTrue(torch.isfinite(logits).all().item())
        self.assertEqual(ortho_loss.ndim, 0)
        self.assertTrue(torch.isfinite(ortho_loss).item())
        self.assertIsNotNone(ds_logits)
        self.assertEqual(
            {name: tensor.shape for name, tensor in ds_logits.items()},
            {"ds2": (1, 3, 64, 64), "ds3": (1, 3, 32, 32), "ds4": (1, 3, 16, 16)},
        )
        self.assertTrue(all(torch.isfinite(tensor).all().item() for tensor in ds_logits.values()))

    def test_published_input_size(self):
        self.assertEqual(WaveSDGConfig().img_size, 512)
