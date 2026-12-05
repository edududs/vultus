import torch
from torch import nn

from vultus.learning.domain import CLASS_COUNT

WIDTHS = (64, 128, 256, 512)


def _conv(channels_in: int, channels_out: int) -> list[nn.Module]:
    return [
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
    ]


class ExpressionNet(nn.Module):
    """A VGG-style CNN for 48x48 grey faces: per stage two 3x3 conv-BN-ReLU, max-pooled between stages
    (48 -> 24 -> 12 -> 6 with the default four), then global average pooling, dropout and a linear head.
    ~4.7 M parameters with the default widths."""

    def __init__(self, widths: tuple[int, ...] = WIDTHS, dropout: float = 0.4) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = 1
        for stage, width in enumerate(widths):
            layers += [*_conv(channels, width), *_conv(width, width)]
            if stage < len(widths) - 1:
                layers.append(nn.MaxPool2d(2))
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels, CLASS_COUNT)
        )

    def forward(self, faces: torch.Tensor) -> torch.Tensor:
        """Logits `(N, 7)` for normalised faces `(N, 1, 48, 48)`."""
        return self.head(self.features(faces))


class Deployable(nn.Module):
    """The exported interface (EXP-01): grey pixels `0..255` in, probabilities in `Expression` order out.
    Normalisation and softmax live inside, so no consumer can apply them differently."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, net: ExpressionNet, mean: float, std: float) -> None:
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, faces: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net((faces / 255.0 - self.mean) / self.std), dim=1)
