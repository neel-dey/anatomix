"""SkipViT: a PrimusV2-style 3D ViT whose decoder can fuse the transformer bottleneck with U-Net skips
from the convolutional tokenizer, without letting the decoder bypass the bottleneck.

The tokenizer is the upstream residual conv stack with configurable widths (``(32, 32, 64, 128)``
reproduces the PrimusV2 tokenizer). Four decoders are available:

* ``"patch"``: the upstream Primus decoder (stride-2 transposed convolutions; every output voxel
  depends on a single token, which makes the features blocky at the token size).
* ``"smooth"``: per stage, trilinear x2 upsampling, concatenation with the LayerNorm'd tokenizer
  feature of that resolution, a 3x3x3 conv and a residual block. During training all skips of a
  sample are dropped together with probability ``skip_drop``, so the decoder must also produce
  features from the bottleneck alone. A dropped skip is zeroed BEFORE its LayerNorm, so it enters
  as the learned constant ``beta`` and kept skips are never rescaled; the decoder only uses
  per-sample, per-voxel normalization, so no statistics depend on which samples were dropped.
  Optionally, shifted-window self-attention blocks refine the first (1/4-resolution) stage.
* ``"smooth_small"``: the smooth decoder with about half its compute: each stage reduces the
  channels with a 1x1 conv BEFORE upsampling, and fuses with a two-conv residual block whose
  shortcut is a 1x1 projection (same skips, skip drop and optional local attention).
* ``"patch_residual"``: the patch decoder plus the smooth decoder as a residual branch
  (``residual``), whose final 1x1 conv starts at zero, so the network starts as its patch-decoder
  counterpart (e.g. a PrimusV2 checkpoint) and the branch adds the skip-informed refinement.
"""
import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers import RotaryEmbeddingCat
from timm.models.eva import EvaBlock

from dynamic_network_architectures.architectures.primus import Primus as _Primus
from dynamic_network_architectures.building_blocks.patch_encode_decode import (
    LayerNormNd,
    PatchEmbedDeeperControlled,
)
from dynamic_network_architectures.initialization.weight_init import InitWeights_He

from .architectures import _PrimusExtensions, add_qk_norm

DECODERS = ("patch", "smooth", "smooth_small", "patch_residual")


class _ResBlock(nn.Module):
    """conv-LN-GELU-conv-LN plus the shortcut, then GELU (3x3x3 convs). The shortcut is the identity,
    or a 1x1 conv when the block changes the width."""

    def __init__(self, in_channels, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(in_channels, channels, 3, padding=1), LayerNormNd(channels), nn.GELU(),
            nn.Conv3d(channels, channels, 3, padding=1), LayerNormNd(channels),
        )
        self.shortcut = nn.Identity() if in_channels == channels else nn.Conv3d(in_channels, channels, 1)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.shortcut(x) + self.body(x))


class ShiftedWindowAttention3d(nn.Module):
    """``depth`` EVA blocks over non-overlapping ``window``^3-token windows of a (B, C, D, H, W) grid.

    Every second block cyclically shifts the grid by half a window (Swin) and masks the attention so
    a token only attends to tokens from its own contiguous region of the unshifted grid. Rotary
    position embeddings use window-relative coordinates, so nothing depends on where the crop is.
    """

    def __init__(self, dim, depth, num_heads, window, init_values, scale_attn_inner, qk_norm):
        super().__init__()
        assert window % 2 == 0, f"window must be even to shift by half, got {window}"
        rope_dim = dim / num_heads / 1.5                       # the EVA convention for 3D RoPE
        assert rope_dim == int(rope_dim) and int(rope_dim) % 4 == 0, (
            f"dim/num_heads/1.5 must be an integer divisible by 4 (dim {dim}, heads {num_heads})")
        self.window = window
        self.rope = RotaryEmbeddingCat(int(rope_dim), in_pixels=False, feat_shape=(window,) * 3,
                                       ref_feat_shape=(window,) * 3)
        self.blocks = nn.ModuleList(
            EvaBlock(dim=dim, num_heads=num_heads, qkv_bias=True, qkv_fused=False, mlp_ratio=4 * 2 / 3,
                     swiglu_mlp=True, scale_mlp=True, scale_attn_inner=scale_attn_inner,
                     init_values=init_values, num_prefix_tokens=0)
            for _ in range(depth))
        # the masks below are boolean "may attend" masks, which only the fused SDPA path accepts
        assert all(b.attn.fused_attn for b in self.blocks), "fused attention is required"
        if qk_norm:
            add_qk_norm(self.blocks)

    def _partition(self, x):
        w = self.window
        return rearrange(x, "b c (d p) (h q) (k r) -> (b d h k) (p q r) c", p=w, q=w, r=w)

    def _merge(self, t, shape):
        b, _, d, h, k = shape
        w = self.window
        return rearrange(t, "(b d h k) (p q r) c -> b c (d p) (h q) (k r)",
                         b=b, d=d // w, h=h // w, k=k // w, p=w, q=w, r=w)

    def _shift_mask(self, grid, batch, device):
        """(batch * n_windows, 1, w^3, w^3) mask of the half-window-shifted grid (Swin regions)."""
        w, s = self.window, self.window // 2
        labels = []
        for n in grid:
            lab = torch.zeros(n, dtype=torch.long, device=device)
            lab[n - w:n - s] = 1
            lab[n - s:] = 2
            labels.append(lab)
        region = labels[0][:, None, None] * 9 + labels[1][None, :, None] * 3 + labels[2][None, None, :]
        ids = self._partition(region[None, None].float())[..., 0]          # (n_windows, w^3)
        return (ids[:, :, None] == ids[:, None, :])[:, None].repeat(batch, 1, 1, 1)

    def forward(self, x):
        assert all(n % self.window == 0 for n in x.shape[2:]), (
            f"grid {tuple(x.shape[2:])} is not divisible by window {self.window}")
        rope = self.rope.get_embed()
        shift = self.window // 2
        for i, block in enumerate(self.blocks):
            shifted = i % 2 == 1
            if shifted:
                x = torch.roll(x, shifts=(-shift,) * 3, dims=(2, 3, 4))
            mask = self._shift_mask(x.shape[2:], x.shape[0], x.device) if shifted else None
            x = self._merge(block(self._partition(x), rope=rope, attn_mask=mask), x.shape)
            if shifted:
                x = torch.roll(x, shifts=(shift,) * 3, dims=(2, 3, 4))
        return x


class SkipDecoder(nn.Module):
    """Decode the token grid to full resolution, fusing a (droppable) tokenizer skip at each stage.

    ``skip_channels`` and ``channels`` run from the coarsest stage (1/4 resolution) to full
    resolution; ``local_attention`` (optional) refines the first stage's output.

    A stage is reduce -> trilinear x2 -> concat skip -> fuse -> refine. Without ``reduce_first``
    ("smooth"), reduce is the identity, fuse a 3x3x3 conv to the stage width and refine a residual
    block (three 3x3x3 convs). With ``reduce_first`` ("smooth_small"), reduce is a 1x1 conv to the
    stage width at the coarse resolution (it commutes with trilinear upsampling, so it equals a 1x1
    conv after it at 1/8 of the cost), fuse the identity and refine a residual block with a 1x1
    projection shortcut (two 3x3x3 convs).
    """

    def __init__(self, embed_dim, skip_channels, channels, out_channels, reduce_first, local_attention=None):
        super().__init__()
        assert len(skip_channels) == len(channels), (skip_channels, channels)
        self.skip_norms = nn.ModuleList(LayerNormNd(c) for c in skip_channels)
        self.reduce, self.fuse, self.refine = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c_in = embed_dim
        for c_skip, c in zip(skip_channels, channels):
            if reduce_first:
                self.reduce.append(nn.Conv3d(c_in, c, 1))
                self.fuse.append(nn.Identity())
                self.refine.append(_ResBlock(c + c_skip, c))
            else:
                self.reduce.append(nn.Identity())
                self.fuse.append(nn.Sequential(nn.Conv3d(c_in + c_skip, c, 3, padding=1), LayerNormNd(c),
                                               nn.GELU()))
                self.refine.append(_ResBlock(c, c))
            c_in = c
        self.local_attention = local_attention
        self.head = nn.Conv3d(c_in, out_channels, 1)
        self.out_channels = out_channels

    def forward(self, x, skips, keep):
        """``skips`` coarse-to-fine; ``keep`` (B,) is 1 to use a sample's skips and 0 to drop them."""
        stages = zip(skips, self.skip_norms, self.reduce, self.fuse, self.refine)
        for i, (skip, norm, reduce, fuse, refine) in enumerate(stages):
            x = F.interpolate(reduce(x), scale_factor=2, mode="trilinear", align_corners=False)
            skip = norm(skip * keep.view(-1, 1, 1, 1, 1).to(skip.dtype))
            x = refine(fuse(torch.cat([x, skip], dim=1)))
            if i == 0 and self.local_attention is not None:
                x = self.local_attention(x)
        return self.head(x)


class _SkipViTBackbone(_Primus):
    """Tokenizer -> EVA -> decoder of SkipViT (the output normalization is added by SkipViT)."""

    def __init__(self, input_channels, embed_dim, num_classes, eva_depth, eva_numheads, input_shape,
                 tokenizer_channels, decoder, decoder_channels, skip_drop, local_blocks, local_window,
                 local_heads, num_register_tokens, drop_path_rate, init_values, scale_attn_inner, qk_norm,
                 in_eps, abs_pos_embed):
        assert len(tokenizer_channels) == 4, "stem + 3 stride-2 stages = 8x tokens"
        assert decoder in DECODERS, f"decoder must be one of {DECODERS}, got {decoder!r}"
        super().__init__(
            input_channels=input_channels, embed_dim=embed_dim, patch_embed_size=(8, 8, 8),
            num_classes=num_classes, eva_depth=eva_depth, eva_numheads=eva_numheads,
            input_shape=input_shape, num_register_tokens=num_register_tokens,
            drop_path_rate=drop_path_rate, init_values=init_values, scale_attn_inner=scale_attn_inner,
            use_abs_pos_embed=abs_pos_embed)
        self.down_projection = PatchEmbedDeeperControlled(
            input_channels=input_channels, embed_dim=embed_dim, depth_per_level=(1, 1, 1),
            ch_per_level=tuple(tokenizer_channels), add_skips=False, nonlin=nn.ReLU)
        for module in self.down_projection.modules():
            if isinstance(module, nn.InstanceNorm3d):
                module.eps = in_eps
        self.down_projection.apply(InitWeights_He(1e-2))
        self.decoder = decoder
        self.num_classes = num_classes
        if decoder == "patch":
            assert local_blocks == 0, "local attention is part of the smooth decoders"
        else:
            assert len(decoder_channels) == 3, decoder_channels
            assert 0.0 <= skip_drop < 1.0, f"skip_drop must be in [0, 1), got {skip_drop}"
            local = (ShiftedWindowAttention3d(decoder_channels[0], local_blocks, local_heads, local_window,
                                              init_values, scale_attn_inner, qk_norm)
                     if local_blocks > 0 else None)
            smooth = SkipDecoder(embed_dim, tuple(tokenizer_channels[2::-1]), tuple(decoder_channels), num_classes,
                                 reduce_first=decoder == "smooth_small", local_attention=local)
            smooth.apply(InitWeights_He(1e-2))
            if decoder == "patch_residual":          # the parent's patch decoder stays the up_projection
                nn.init.zeros_(smooth.head.weight)
                nn.init.zeros_(smooth.head.bias)
                self.residual = smooth
            else:
                self.up_projection = smooth
        self.skip_drop = skip_drop
        self.drop_all_skips = False          # set True to decode from the bottleneck alone

    def forward(self, x, ret_mask=False, ret_tokens=False):
        """Decoded volume; with ``ret_tokens`` also the transformer's output token grid (B, embed_dim, D/8, H/8, W/8),
        the decoder's input."""
        assert not ret_mask, "SkipViT does not use patch dropout"
        tok = self.down_projection
        feats = [tok.stem(x)]
        for stage in tok.stages:
            feats.append(stage(feats[-1]))
        tokens = tok.final_proj(feats[-1])
        b, _, d, h, w = tokens.shape
        t = rearrange(tokens, "b c d h w -> b (d h w) c")
        nreg = 0 if self.register_tokens is None else self.register_tokens.shape[1]
        if nreg:
            t = torch.cat((self.register_tokens.expand(b, -1, -1), t), dim=1)
        t, keep_indices = self.eva(t)
        assert keep_indices is None, "patch dropout is not supported"
        t = rearrange(t[:, nreg:], "b (d h w) c -> b c d h w", d=d, h=h, w=w)
        if self.decoder == "patch":
            out = self.up_projection(t)
        else:
            if self.drop_all_skips:
                keep = torch.zeros(b, device=x.device)
            elif self.training and self.skip_drop > 0:
                keep = (torch.rand(b, device=x.device) >= self.skip_drop).float()
            else:
                keep = torch.ones(b, device=x.device)
            out = (self.up_projection(t) + self.residual(t, feats[-2::-1], keep) if self.decoder == "patch_residual"
                   else self.up_projection(t, feats[-2::-1], keep))
        return (out, t) if ret_tokens else out


class SkipViT(_PrimusExtensions, _SkipViTBackbone):
    """SkipViT (see the module docstring) with the anatomix Primus extensions (qk-norm, output
    normalization, register initialization).

    Parameters
    ----------
    input_channels, num_classes : int
        Input channels and decoded feature channels.
    embed_dim, eva_depth, eva_numheads : int
        Width, depth and heads of the global EVA transformer over 8^3-voxel tokens.
    input_shape : tuple[int, int, int]
        Training crop shape (sizes the absolute position embedding).
    tokenizer_channels : tuple[int, int, int, int]
        Channels of the stem (full resolution) and of the stride-2 stages at 1/2, 1/4 and 1/8.
    decoder : {"patch", "smooth", "smooth_small"}
        Upstream transposed-conv decoder, or one of the smooth decoders with skips.
    decoder_channels : tuple[int, int, int]
        Smooth decoder widths at 1/4, 1/2 and full resolution.
    skip_drop : float
        Probability of dropping all skips of a training sample (smooth decoders).
    local_blocks, local_window, local_heads : int
        Shifted-window attention blocks at the 1/4 stage of a smooth decoder (0 disables),
        window size in tokens, and heads.
    num_register_tokens, drop_path_rate, init_values, scale_attn_inner : see :class:`Primus`.
    qk_norm, out_norm, out_norm_eps, register_init_std : see :class:`Primus`.
    in_eps : float
        Epsilon of every tokenizer InstanceNorm.
    abs_pos_embed : bool
        Add the learned absolute position embedding to the tokens (False: RoPE is the only position signal).
    """

    def __init__(self, input_channels, embed_dim, num_classes, eva_depth, eva_numheads, input_shape,
                 tokenizer_channels=(32, 32, 64, 128), decoder="patch", decoder_channels=(216, 120, 32),
                 skip_drop=0.5, local_blocks=0, local_window=8, local_heads=6, num_register_tokens=0,
                 drop_path_rate=0.0, init_values=0.1, scale_attn_inner=True, qk_norm=False,
                 out_norm="none", out_norm_eps=1e-5, register_init_std=1e-6, in_eps=1e-5, abs_pos_embed=True):
        super().__init__(input_channels, embed_dim, num_classes, eva_depth, eva_numheads, input_shape,
                         tokenizer_channels, decoder, decoder_channels, skip_drop, local_blocks,
                         local_window, local_heads, num_register_tokens, drop_path_rate, init_values,
                         scale_attn_inner, qk_norm, in_eps, abs_pos_embed)
        self._configure_extensions(qk_norm, out_norm, out_norm_eps, register_init_std)

    def _decoded_channels(self):
        return self.num_classes


def build_skipvit(opt, input_channels, num_classes):
    """Build a SkipViT from pretraining options (the ``--primus_*`` and ``--skipvit_*`` flags of
    anatomix pretraining, e.g. a parsed ``train_opt.txt``)."""
    from .architectures import PRIMUS_CONFIGS

    assert opt.primus_patch_size == 8, "SkipViT's tokenizer has three stride-2 stages (8x tokens)"
    assert opt.crop_size % 8 == 0, f"crop_size {opt.crop_size} must be divisible by 8"
    conf = PRIMUS_CONFIGS[opt.primus_config]
    return SkipViT(
        input_channels=input_channels, embed_dim=conf["embed_dim"], num_classes=num_classes,
        eva_depth=conf["eva_depth"], eva_numheads=conf["eva_numheads"],
        input_shape=(opt.crop_size,) * 3, tokenizer_channels=tuple(opt.skipvit_tokenizer_channels),
        decoder=opt.skipvit_decoder, decoder_channels=tuple(opt.skipvit_decoder_channels),
        skip_drop=opt.skipvit_skip_drop, local_blocks=opt.skipvit_local_blocks,
        local_window=opt.skipvit_local_window, local_heads=opt.skipvit_local_heads,
        num_register_tokens=opt.primus_num_register_tokens, drop_path_rate=opt.primus_drop_path_rate,
        init_values=0.1, scale_attn_inner=True, qk_norm=opt.primus_qk_norm,
        out_norm=opt.primus_out_norm, out_norm_eps=opt.primus_v2_in_eps,
        register_init_std=opt.primus_register_init_std, in_eps=opt.primus_v2_in_eps,
        abs_pos_embed=opt.skipvit_abs_pos_embed)

