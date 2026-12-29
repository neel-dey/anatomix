from .base_options import BaseOptions
from .optim_options import add_optim_arguments
from util import util


class TrainOptions(BaseOptions):
    """This class includes training options.

    It also includes shared options defined in BaseOptions.
    """

    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        # HTML visualization parameters
        parser.add_argument(
            "--display_freq",
            type=int,
            default=200,
            help="frequency of showing training results on screen",
        )
        parser.add_argument(
            "--display_ncols",
            type=int,
            default=1,
            help="if positive, display all images in a single web panel with certain number of images per row.",
        )
        parser.add_argument(
            "--display_id",
            type=int,
            default=None,
            help="window id of the web display. Default is random window id",
        )
        parser.add_argument(
            "--display_slice",
            type=int,
            default=80,
            help="the slice index to display if inputs are 3D volumes ",
        )
        parser.add_argument(
            "--print_freq",
            type=int,
            default=100,
            help="frequency of showing training results on console",
        )
        # network saving and loading parameters
        parser.add_argument(
            "--save_latest_freq",
            type=int,
            default=5000,
            help="frequency of saving the latest results",
        )
        parser.add_argument(
            "--save_freq",
            type=int,
            default=5,
            help="frequency of saving checkpoints at the end of iterationss",
        )
        parser.add_argument(
            "--evaluation_freq", type=int, default=5000, help="evaluation freq"
        )
        parser.add_argument(
            "--save_by_iter",
            action="store_true",
            help="whether saves model by iteration",
        )
        parser.add_argument(
            "--continue_train",
            type=util.str2bool,
            nargs="?",
            const=True,
            default=False,
            help="continue training: load the latest model",
        )
        parser.add_argument(
            "--epoch_count",
            type=int,
            default=0,
            help="the starting epoch count, we save the model by <epoch_count>, <epoch_count>+<save_latest_freq>, ...",
        )
        parser.add_argument(
            "--phase", type=str, default="train", help="train, val, test, etc"
        )
        parser.add_argument(
            "--pretrained_name",
            type=str,
            default=None,
            help="resume training from another checkpoint",
        )
        parser.add_argument(
            "--pretrained_G_only_ckpt",
            type=str,
            default=None,
            help="warm-start only the base network (netG/UNet) from a specific "
            ".pth file; the MLP head (netF) stays randomly initialized. The "
            "checkpoint must match the configured netG architecture.",
        )

        # training parameters
        parser.add_argument(
            "--n_epochs",
            type=int,
            default=100,
            help="number of epochs with the initial learning rate",
        )
        parser.add_argument(
            "--n_epochs_decay",
            type=int,
            default=200,
            help="number of epochs to linearly decay learning rate to zero",
        )
        parser.add_argument(
            "--stop_epoch",
            type=int,
            default=99999999,
            help="number of epochs to stop training",
        )
        parser.add_argument(
            "--partial_train",
            type=str,
            default="1",
            help="only use partial training samples (0-1)",
        )
        parser.add_argument(
            "--max_iters",
            type=int,
            default=100000,
            help="maximum iterations. Training will stop after that.",
        )
        parser.add_argument(
            "--beta1", type=float, default=0.9, help="momentum term of adam"
        )  # was 0.5 in the paper experiments
        parser.add_argument(
            "--beta2", type=float, default=0.999, help="momentum term of adam"
        )
        parser.add_argument(
            "--eps",
            type=float,
            default=1e-8,
            help="denominator for Adam for stability",
        )
        parser.add_argument(
            "--weight_decay", type=float, default=1e-5, help="weight decay in Adam"
        )  # was 0 in paper
        parser.add_argument(
            "--clip_grad",
            type=util.str2bool,
            nargs="?",
            const=True,
            default=False,
            help="whether to clip gradient",
        )
        parser.add_argument(
            "--max_norm_G", type=float, default=2.0,
            help="gradient clip norm max for base network (netG)",
        )
        parser.add_argument(
            "--max_norm_F", type=float, default=2.0,
            help="gradient clip norm max for MLP head (netF)",
        )
        parser.add_argument(
            "--grad_accum_iters",
            type=int,
            default=1,
            help="number of iters to accumulate gradient",
        )
        parser.add_argument(
            "--lr",
            type=float,
            default=0.0002,
            help="initial learning rate for adam",
        )
        parser.add_argument(
            "--pool_size",
            type=int,
            default=50,
            help="the size of image buffer that stores previously generated images",
        )
        parser.add_argument(
            "--lr_policy",
            type=str,
            default="linear",
            help="learning rate policy. [const_linear | linear | step | plateau | cosine | warmup_cosine]; warmup_cosine is stepped every optimizer step (see --lr_warmup_iters).",
        )
        parser.add_argument(
            "--lr_decay_iters",
            type=int,
            default=50,
            help="multiply by a gamma every lr_decay_iters iterations",
        )
        parser.add_argument(
            "--n_val_during_train",
            type=int,
            default=999,
            help="number of samples for validation during training",
        )
        parser = add_optim_arguments(parser)
        self.isTrain = True
        return parser
