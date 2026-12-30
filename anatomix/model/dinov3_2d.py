"""2D anatomix: a DINOv3 ViT-L/16 encoder with a DPT decoder."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import LayerNorm2d


def _conv(cin, cout, k=3, stride=1):
    return nn.Conv2d(cin, cout, k, stride, k // 2, padding_mode="replicate")


class _ResidualConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1, self.conv2 = _conv(dim, dim), _conv(dim, dim)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class _Fusion(nn.Module):
    """Merge a coarse map into the next finer one."""

    def __init__(self, dim):
        super().__init__()
        self.lateral, self.refine = _ResidualConv(dim), _ResidualConv(dim)

    def forward(self, coarse, fine):
        h, w = fine.shape[-2:]
        coarse = F.interpolate(coarse, scale_factor=2, mode="bilinear")
        return self.refine((coarse[..., :h, :w] + self.lateral(fine)) * 0.5**0.5)


class DinoV3DPT(nn.Module):
    """Map (B, 1, H, W) slices in [0, 1] to (B, output_nc, H, W) features.

    H and W must be multiples of 16. The encoder takes one channel directly:
    the ImageNet normalization is folded into its patch embedding weights.
    With `image_stem`, convolutional features of the input slice at full and
    half resolution enter the head through skip connections.
    """

    def __init__(
        self, output_nc=32, dim=128, taps=(5, 11, 17, 23), image_stem=True,
    ):
        super().__init__()
        self.taps = list(taps)
        self.image_stem = image_stem
        self.encoder = timm.create_model(
            "vit_large_patch16_dinov3", in_chans=1, num_classes=0,
        )
        c = self.encoder.embed_dim
        # Bring the four tapped token maps to strides 4, 8, 16, and 32.
        self.reassemble = nn.ModuleList(
            nn.Sequential(_conv(c, w, 1), resample, _conv(w, dim))
            for w, resample in (
                (dim // 2, nn.ConvTranspose2d(dim // 2, dim // 2, 4, 4)),
                (dim, nn.ConvTranspose2d(dim, dim, 2, 2)),
                (2 * dim, nn.Identity()),
                (2 * dim, _conv(2 * dim, 2 * dim, stride=2)),
            )
        )
        self.coarsest = _ResidualConv(dim)
        self.fuse = nn.ModuleList(_Fusion(dim) for _ in range(3))
        self.head = nn.Sequential(
            _conv(dim, 64), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear"),
            _conv(128 if image_stem else 64, 64), nn.ReLU(),
            _conv(64, 64), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear"),
            _conv(96 if image_stem else 64, 32), nn.ReLU(),
            _conv(32, 32), nn.ReLU(),
            nn.Conv2d(32, output_nc, 1),
        )
        if image_stem:
            self.stem_full = nn.Sequential(
                _conv(1, 32), nn.ReLU(), _conv(32, 32), nn.ReLU(),
            )
            self.stem_half = nn.Sequential(
                _conv(32, 64, stride=2), nn.ReLU(), _conv(64, 64), nn.ReLU(),
            )
            self.norm_full, self.norm_half = (
                LayerNorm2d(32, eps=1e-5), LayerNorm2d(64, eps=1e-5)
            )

    def forward(self, image):
        tokens = self.encoder.forward_intermediates(
            image, indices=self.taps, norm=True, intermediates_only=True,
        )
        *levels, x = [f(t) for f, t in zip(self.reassemble, tokens)]
        x = self.coarsest(x)
        for fuse, level in zip(self.fuse, reversed(levels)):
            x = fuse(x, level)
        if not self.image_stem:
            return self.head(x)
        full = self.stem_full(image)
        half = self.stem_half(full)
        # The head upsamples by 2 before modules 3 and 8.
        x = torch.cat([self.head[:3](x), self.norm_half(half)], dim=1)
        x = torch.cat([self.head[3:8](x), self.norm_full(full)], dim=1)
        return self.head[8:](x)
