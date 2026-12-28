"""The big-lama network, cut down from LaMa's code (https://github.com/advimman/lama, Apache-2.0)."""

from __future__ import annotations

import torch
from torch import nn

from weights import read_tensors

LOCAL, GLOBAL = 128, 384
BLOCKS = 18

# The features' local half (_l) and global half (_g), None in the layers before the split.
Halves = tuple[torch.Tensor, torch.Tensor | None]


# Attribute names and layer order must match the keys in the model file.
class _FourierUnit(nn.Module):
    """A 1x1 convolution over the image's frequencies."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv_layer = nn.Conv2d(channels * 2, channels * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        freq = torch.view_as_real(torch.fft.rfftn(x, dim=(-2, -1), norm="ortho"))
        freq = freq.permute(0, 1, 4, 2, 3).reshape(n, c * 2, h, w // 2 + 1)
        freq = torch.relu_(self.bn(self.conv_layer(freq)))
        freq = freq.view(n, c, 2, h, w // 2 + 1).permute(0, 1, 3, 4, 2).contiguous()
        return torch.fft.irfftn(
            torch.view_as_complex(freq), s=(h, w), dim=(-2, -1), norm="ortho"
        )


class _SpectralTransform(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        half = channels // 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, half, 1, bias=False), nn.BatchNorm2d(half), nn.ReLU(True)
        )
        self.fu = _FourierUnit(half)
        self.conv2 = nn.Conv2d(half, channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        return self.conv2(x + self.fu(x))


class _FFC(nn.Module):
    """Convolutions within and between the two halves. Without a global half, the input comes padded."""

    def __init__(
        self, in_l: int, in_g: int, out_l: int, out_g: int, kernel: int, stride: int
    ) -> None:
        super().__init__()
        conv = {"kernel_size": kernel, "stride": stride, "bias": False}
        if in_g:
            conv |= {"padding": 1, "padding_mode": "reflect"}
        self.convl2l = nn.Conv2d(in_l, out_l, **conv)
        self.convl2g = nn.Conv2d(in_l, out_g, **conv) if out_g else None
        self.convg2l = nn.Conv2d(in_g, out_l, **conv) if in_g else None
        self.convg2g = _SpectralTransform(in_g) if in_g else None

    def forward(self, halves: Halves) -> Halves:
        x_l, x_g = halves
        out_l = self.convl2l(x_l)
        out_g = self.convl2g(x_l) if self.convl2g else None
        if x_g is not None:
            out_l = out_l + self.convg2l(x_g)
            out_g = out_g + self.convg2g(x_g)
        return out_l, out_g


class _FFCLayer(nn.Module):
    """_FFC, then batch norm and ReLU on each half."""

    def __init__(
        self, in_l: int, in_g: int, out_l: int, out_g: int, kernel: int = 3, stride: int = 1
    ) -> None:
        super().__init__()
        self.ffc = _FFC(in_l, in_g, out_l, out_g, kernel, stride)
        self.bn_l = nn.BatchNorm2d(out_l)
        self.bn_g = nn.BatchNorm2d(out_g) if out_g else None

    def forward(self, halves: Halves) -> Halves:
        x_l, x_g = self.ffc(halves)
        x_l = torch.relu_(self.bn_l(x_l))
        if self.bn_g:
            return x_l, torch.relu_(self.bn_g(x_g))
        # The next layer's padding: done there, x_l would stay in memory next to its padded copy.
        return nn.functional.pad(x_l, (1, 1, 1, 1), mode="reflect"), None


class _ResidualBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = _FFCLayer(LOCAL, GLOBAL, LOCAL, GLOBAL)
        self.conv2 = _FFCLayer(LOCAL, GLOBAL, LOCAL, GLOBAL)

    def forward(self, halves: Halves) -> Halves:
        d_l, d_g = self.conv2(self.conv1(halves))
        return halves[0] + d_l, halves[1] + d_g


class _Split(nn.ReflectionPad2d):
    def forward(self, x: torch.Tensor) -> Halves:
        return super().forward(x), None


class _Join(nn.Module):
    def forward(self, halves: Halves) -> torch.Tensor:
        return torch.cat(halves, 1)


def _upsample(channels: int) -> list[nn.Module]:
    half = channels // 2
    return [
        nn.ConvTranspose2d(channels, half, 3, 2, 1, output_padding=1),
        nn.BatchNorm2d(half),
        nn.ReLU(True),
    ]


class _Generator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Sequential(
            _Split(3),
            _FFCLayer(4, 0, 64, 0, kernel=7),
            _FFCLayer(64, 0, 128, 0, stride=2),
            _FFCLayer(128, 0, 256, 0, stride=2),
            _FFCLayer(256, 0, LOCAL, GLOBAL, stride=2),
            *(_ResidualBlock() for _ in range(BLOCKS)),
            _Join(),
            *_upsample(512),
            *_upsample(256),
            *_upsample(128),
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 3, 7),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class BigLama(nn.Module):
    """Fills ``mask`` (1 = hole) in ``image``; both are N x C x H x W in [0, 1]."""

    def __init__(self) -> None:
        super().__init__()
        self.generator = _Generator()

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        fill = self.generator(torch.cat([image * (1 - mask), mask], 1))
        return mask * fill + (1 - mask) * image


def load(path: str, device: torch.device) -> BigLama:
    """The network with the weights in ``path``; raises unless they fit it exactly."""
    state = {name: torch.from_numpy(t) for name, t in read_tensors(path).items()}
    # On meta, no memory or time goes into weights that assign=True replaces.
    with torch.device("meta"):
        model = BigLama()
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval()
