"""Optimizer options shared by the training options and the pretraining launcher."""
from util import util

# Option names, so the launcher can forward them without redeclaring each one.
OPTIM_OPTIONS = ("weight_decay_F", "wd_exclude_nonmatrix", "wd_lr_scaled", "conv_lr_mult", "agc_clip",
                 "lr_warmup_iters", "lr_total_iters", "lr_min_ratio")


def add_optim_arguments(parser):
    """Add weight-decay grouping, per-module learning rate, adaptive gradient clipping and
    per-iteration learning-rate schedule options to an argument parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to extend.

    Returns
    -------
    argparse.ArgumentParser
        The same parser with the optimizer arguments registered.
    """
    parser.add_argument(
        "--weight_decay_F",
        type=float,
        required=True,
        help="AdamW weight decay of the patch MLP (netF); --weight_decay applies to netG.",
    )
    parser.add_argument(
        "--wd_exclude_nonmatrix",
        type=util.str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Exempt vectors and scalars (norms, biases, LayerScale, gates), position embeddings "
        "and register tokens from weight decay.",
    )
    parser.add_argument(
        "--wd_lr_scaled",
        type=util.str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Scale the weight decay of the decayed parameters by the learning-rate schedule "
        "(weight_decay * lr_t / lr_peak, on top of AdamW's own lr factor), so normalized "
        "weights stop shrinking as the learning rate decays.",
    )
    parser.add_argument(
        "--conv_lr_mult",
        type=float,
        default=1.0,
        help="Learning-rate multiplier for the parameters of every Conv3d / ConvTranspose3d.",
    )
    parser.add_argument(
        "--agc_clip",
        type=float,
        default=0.0,
        help="Adaptive gradient clipping factor (unit-wise gradient norm <= agc_clip * unit "
        "weight norm, NFNets); 0 disables. Replaces --clip_grad.",
    )
    parser.add_argument(
        "--lr_warmup_iters",
        type=int,
        default=0,
        help="Linear warmup length in training iterations (--lr_policy warmup_cosine).",
    )
    parser.add_argument(
        "--lr_total_iters",
        type=int,
        default=0,
        help="Iteration at which the cosine decay ends (--lr_policy warmup_cosine).",
    )
    parser.add_argument(
        "--lr_min_ratio",
        type=float,
        default=0.0,
        help="Final learning rate as a fraction of the peak (--lr_policy warmup_cosine).",
    )
    return parser
