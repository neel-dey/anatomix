"""2D anatomix: a DINOv3 ViT-L/16 encoder with a DPT decoder."""
import timm
import torch.nn as nn
import torch.nn.functional as F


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
    """

    def __init__(self, output_nc=32, dim=128, taps=(5, 11, 17, 23)):
        super().__init__()
        self.taps = list(taps)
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
            _conv(64, 64), nn.ReLU(), _conv(64, 64), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear"),
            _conv(64, 32), nn.ReLU(), _conv(32, 32), nn.ReLU(),
            nn.Conv2d(32, output_nc, 1),
        )

    def forward(self, x):
        tokens = self.encoder.forward_intermediates(
            x, indices=self.taps, norm=True, intermediates_only=True,
        )
        *levels, x = [f(t) for f, t in zip(self.reassemble, tokens)]
        x = self.coarsest(x)
        for fuse, level in zip(self.fuse, reversed(levels)):
            x = fuse(x, level)
        return self.head(x)
