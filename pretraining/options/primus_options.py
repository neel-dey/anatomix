"""Command-line options for Primus models."""
import argparse

from anatomix.model.vit3d.skipvit import DECODERS

from util import util


def primus_out_norm_mode(v):
    """Parse an output-normalization name or legacy boolean value.

    Parameters
    ----------
    v : object
        Value supplied by argparse.

    Returns
    -------
    str
        Canonical normalization mode.
    """
    s = str(v).strip().lower()
    if s in ("instance", "instancenorm", "in"):
        return "instance"
    if s in ("demean", "center"):
        return "demean"
    if s in ("layernorm", "layer", "ln"):
        return "layernorm"
    if s in ("layernorm_affine", "layernorm-affine", "ln_affine"):
        return "layernorm_affine"
    if s in ("none", "identity", "off"):
        return "none"
    if s in ("true", "t", "yes", "y", "1"):
        return "instance"
    if s in ("false", "f", "no", "n", "0"):
        return "none"
    raise argparse.ArgumentTypeError(
        "expected one of none|instance|demean|layernorm|layernorm_affine (or a bool); "
        "got %r" % v
    )


def add_primus_arguments(parser):
    """Add Primus options to an argument parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to extend.

    Returns
    -------
    argparse.ArgumentParser
        The same parser with Primus arguments registered.
    """
    parser.add_argument(
        "--primus_version",
        type=str,
        default="v1",
        choices=["v1", "v2"],
        help="v1 (single-conv patch embed) or v2 (deeper residual patch embed; "
        "v2 requires --primus_patch_size 8).",
    )
    parser.add_argument(
        "--primus_config",
        type=str,
        default="B",
        choices=["S", "B", "M", "L"],
        help="ViT scale as depth/heads/embedding width: S=12/6/396, "
        "B=12/12/792, M=16/12/864, or L=24/16/1056.",
    )
    parser.add_argument(
        "--primus_patch_size",
        type=int,
        default=8,
        help="Tokenizer patch size (isotropic); crop_size must be divisible by "
        "it. v2 requires 8.",
    )
    parser.add_argument(
        "--primus_drop_path_rate",
        type=float,
        default=0.0,
        help="Maximum probability of skipping a transformer block during "
        "training; 0 disables stochastic depth.",
    )
    parser.add_argument(
        "--primus_num_register_tokens",
        type=int,
        default=0,
        help="Number of learned tokens included in attention but discarded "
        "before decoding; 0 disables them.",
    )
    parser.add_argument(
        "--primus_v2_in_eps",
        type=float,
        default=1e-5,
        help="InstanceNorm3d eps in the v2 deeper tokenizer (v2 only; default "
        "1e-5 matches upstream). Also used as the --primus_out_norm eps.",
    )
    parser.add_argument(
        "--primus_qk_norm",
        type=util.str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Enable QK-norm (per-head LayerNorm on q,k) in the ViT attention. "
        "Adds eva.blocks.*.attn.{q,k}_norm params (changes the state_dict).",
    )
    parser.add_argument(
        "--primus_out_norm",
        type=primus_out_norm_mode,
        nargs="?",
        const="instance",
        default="none",
        choices=["none", "instance", "demean", "layernorm", "layernorm_affine"],
        help="Decoded-volume norm: instance/demean operate spatially per "
        "channel; layernorm modes operate across channels per voxel; none "
        "disables. Only layernorm_affine adds parameters. A bare flag or true "
        "selects instance; false selects none. Uses --primus_v2_in_eps.",
    )
    parser.add_argument(
        "--primus_register_init_std",
        type=float,
        default=0.02,
        help="Init std for register tokens (upstream 1e-6). Only used when "
        "--primus_num_register_tokens > 0.",
    )
    return parser


# SkipViT options (``--netG skipvit``); the Primus options above set its ViT size, registers,
# qk-norm, output norm and tokenizer InstanceNorm eps.
SKIPVIT_OPTIONS = ("skipvit_tokenizer_channels", "skipvit_decoder", "skipvit_decoder_channels",
                   "skipvit_skip_drop", "skipvit_local_blocks", "skipvit_local_window",
                   "skipvit_local_heads", "skipvit_abs_pos_embed", "skipvit_frozen_encoder", "skipvit_init_F")


def add_skipvit_arguments(parser):
    """Add SkipViT options to an argument parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to extend.

    Returns
    -------
    argparse.ArgumentParser
        The same parser with SkipViT arguments registered.
    """
    parser.add_argument(
        "--skipvit_tokenizer_channels",
        type=util.int_tuple,
        default=(32, 32, 64, 128),
        help="Tokenizer widths: stem (full res) and the stride-2 stages at 1/2, 1/4, 1/8. "
        "The default reproduces the PrimusV2 tokenizer.",
    )
    parser.add_argument(
        "--skipvit_decoder",
        type=str,
        default="patch",
        choices=DECODERS,
        help="patch: upstream transposed-conv decoder (no skips); smooth: trilinear upsampling + "
        "3x3x3 convs fusing U-Net skips from the tokenizer; smooth_small: the smooth decoder with "
        "1x1 channel reduction before upsampling and two (instead of three) 3x3x3 convs per stage; "
        "patch_residual: the patch decoder plus the smooth decoder as a zero-initialized residual branch.",
    )
    parser.add_argument(
        "--skipvit_decoder_channels",
        type=util.int_tuple,
        default=(216, 120, 32),
        help="Smooth decoder widths at 1/4, 1/2 and full resolution (default = the upstream "
        "decoder's widths for ViT-S with 32 output channels).",
    )
    parser.add_argument(
        "--skipvit_skip_drop",
        type=float,
        default=0.5,
        help="Probability of dropping ALL skips of a training sample (smooth decoder); dropped "
        "skips are zeroed before their LayerNorm, kept skips are not rescaled.",
    )
    parser.add_argument(
        "--skipvit_local_blocks",
        type=int,
        default=0,
        help="Shifted-window self-attention blocks at the smooth decoder's 1/4 stage (0 disables).",
    )
    parser.add_argument(
        "--skipvit_local_window",
        type=int,
        default=8,
        help="Window size (tokens per axis) of the decoder's local attention.",
    )
    parser.add_argument(
        "--skipvit_local_heads",
        type=int,
        default=6,
        help="Attention heads of the decoder's local attention.",
    )
    parser.add_argument(
        "--skipvit_abs_pos_embed",
        type=util.str2bool,
        nargs="?",
        const=True,
        default=True,
        help="Add the learned absolute position embedding to the tokens; False leaves RoPE as the only "
        "position signal.",
    )
    parser.add_argument(
        "--skipvit_frozen_encoder",
        type=str,
        default="",
        help="Checkpoint (a {step}_net_G.pth) loaded into and frozen for every netG entry except the decoder's "
        "trainable part (pretraining_networks.SKIPVIT_TRAINABLE): the whole decoder (up_projection, out_norm) for the "
        "smooth decoders, the residual branch for patch_residual (whose patch decoder is loaded and frozen too). It "
        "must match those entries one for one, e.g. a PrimusV2 run with the same tokenizer widths. Empty: the whole "
        "network trains.",
    )
    parser.add_argument(
        "--skipvit_init_F",
        type=str,
        default="",
        help="Checkpoint (a {step}_net_F.pth) loaded into netF (strictly) once it is created at the first batch, "
        "e.g. the netF of the run --skipvit_frozen_encoder comes from. Empty: netF starts from its random init.",
    )
    return parser

