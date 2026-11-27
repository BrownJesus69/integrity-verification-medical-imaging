"""Compact fully convolutional localization with a separate statistical slice score."""

import torch
from torch import nn

from medtamper.data.cache import LocalizerError


def _block(in_channels: int, out_channels: int, norm: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    for incoming in (in_channels, out_channels):
        layers.append(nn.Conv2d(incoming, out_channels, 3, padding=1, bias=False))
        if norm == "batch":
            layers.append(nn.BatchNorm2d(out_channels))
        else:
            layers.append(nn.GroupNorm(1, out_channels))
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class Localizer(nn.Module):
    """Five-level U-Net returning pixel logits and one slice logit per input."""

    def __init__(
        self,
        in_channels: int,
        features: tuple[int, ...] | list[int] = (16, 32, 64, 128, 256),
        norm: str = "batch",
    ) -> None:
        super().__init__()
        if len(features) != 5 or any(f < 1 for f in features) or norm not in ("batch", "group"):
            raise LocalizerError("Invalid model features or normalization")
        self.encoders = nn.ModuleList(
            _block(a, b, norm) for a, b in zip((in_channels, *features[:-1]), features, strict=True)
        )
        self.pool = nn.MaxPool2d(2)
        self.ups = nn.ModuleList(
            nn.ConvTranspose2d(features[i + 1], features[i], 2, stride=2) for i in range(3, -1, -1)
        )
        self.decoders = nn.ModuleList(_block(2 * f, f, norm) for f in reversed(features[:-1]))
        self.pixel = nn.Conv2d(features[0], 1, 1)
        self.slice = nn.Linear(2 * features[-1], 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict for spatial dimensions divisible by sixteen; no thresholding or proof."""
        skips = []
        for encoder in self.encoders[:-1]:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.encoders[-1](x)
        pooled = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)
        score = self.slice(pooled).squeeze(1)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips), strict=True):
            x = decoder(torch.cat((up(x), skip), dim=1))
        return self.pixel(x), score


def parameter_count(model: nn.Module) -> int:
    """Count all trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
