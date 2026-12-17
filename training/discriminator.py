"""Optional PatchGAN discriminator for adversarial fine-tuning.

A conditioned N-layer PatchGAN (70x70 receptive field, pix2pix style):
it receives concat([bw_ch0, rgb_image], dim=1) (4 channels) and judges,
per image patch, whether the colors are realistic *and* coherent with
the line drawing. Every convolution is spectrally normalized and
followed by LeakyReLU(0.2) (InstanceNorm on the hidden layers, as in
the reference design), which keeps the discriminator Lipschitz-bounded
and training stable under BF16 autocast.

Losses are hinge variants (more stable in BF16 than BCEWithLogits):
    loss_d = relu(1 - real).mean() + relu(1 + fake).mean()
    loss_g = -fake.mean()          (weighted by --adv-weight)

This module is only instantiated when --adv-weight > 0; with the default
0.0 the trainer behaves exactly as before (no discriminator, no extra
VRAM, no extra log lines) and the C++ engine is never involved.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

__all__ = [
    "PatchDiscriminator",
    "hinge_discriminator_loss",
    "hinge_generator_loss",
]


def _sn_conv(cin: int, cout: int, stride: int = 1) -> nn.Module:
    return spectral_norm(
        nn.Conv2d(cin, cout, kernel_size=4, stride=stride, padding=1)
    )


class PatchDiscriminator(nn.Module):
    """Standard NLayerDiscriminator (n_layers=3 -> 70x70 patches).

    Input: 4 channels = [grayscale sketch (1ch), RGB image (3ch)] with
    values in [-1, 1] to match the Generator input/target convention.
    Output: patch logits of shape [N, 1, H', W'] (higher = more real).
    """

    def __init__(self, in_channels: int = 4, base_channels: int = 64) -> None:
        super().__init__()
        b = base_channels
        layers: list[nn.Module] = [
            _sn_conv(in_channels, b, stride=2),
            nn.LeakyReLU(0.2, inplace=True),
            _sn_conv(b, b * 2, stride=2),
            nn.InstanceNorm2d(b * 2),
            nn.LeakyReLU(0.2, inplace=True),
            _sn_conv(b * 2, b * 4, stride=2),
            nn.InstanceNorm2d(b * 4),
            nn.LeakyReLU(0.2, inplace=True),
            _sn_conv(b * 4, b * 8, stride=1),
            nn.InstanceNorm2d(b * 8),
            nn.LeakyReLU(0.2, inplace=True),
            _sn_conv(b * 8, 1, stride=1),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def hinge_discriminator_loss(real_pred: torch.Tensor,
                             fake_pred: torch.Tensor) -> torch.Tensor:
    return F.relu(1.0 - real_pred).mean() + F.relu(1.0 + fake_pred).mean()


def hinge_generator_loss(fake_pred: torch.Tensor) -> torch.Tensor:
    return -fake_pred.mean()