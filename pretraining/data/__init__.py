"""This package includes all the modules related to data loading and preprocessing

 To add a custom dataset class called 'dummy', you need to add a file called 'dummy_dataset.py' and define a subclass 'DummyDataset' inherited from BaseDataset.
 You need to implement four functions:
    -- <__init__>:                      initialize the class, first call BaseDataset.__init__(self, opt).
    -- <__len__>:                       return the size of dataset.
    -- <__getitem__>:                   get a data point from data loader.
    -- <modify_commandline_options>:    (optionally) add dataset-specific options and set default options.

Now you can use the dataset class by specifying flag '--dataset_mode dummy'.
See our template dataset class 'template_dataset.py' for more details.
"""

import importlib
import torch.utils.data
from data.base_dataset import BaseDataset
import numpy as np
import random


def find_dataset_using_name(dataset_name):
    """Import the module "data/[dataset_name]_dataset.py".

    In the file, the class called DatasetNameDataset() will
    be instantiated. It has to be a subclass of BaseDataset,
    and it is case-insensitive.
    """
    dataset_filename = "data." + dataset_name + "_dataset"
    datasetlib = importlib.import_module(dataset_filename)

    dataset = None
    target_dataset_name = dataset_name.replace("_", "") + "dataset"
    for name, cls in datasetlib.__dict__.items():
        if name.lower() == target_dataset_name.lower() and issubclass(
            cls, BaseDataset
        ):
            dataset = cls

    if dataset is None:
        raise NotImplementedError(
            "In %s.py, there should be a subclass of BaseDataset with class name that matches %s in lowercase."
            % (dataset_filename, target_dataset_name)
        )

    return dataset


def get_option_setter(dataset_name):
    """Return the static method <modify_commandline_options> of the dataset class."""
    dataset_class = find_dataset_using_name(dataset_name)
    return dataset_class.modify_commandline_options


def create_dataset(opt):
    """Create a dataset given the option.

    This function wraps the class CustomDatasetDataLoader.
        This is the main interface between this package and 'train.py'/'test.py'

    Example:
        >>> from data import create_dataset
        >>> dataset = create_dataset(opt)
    """
    data_loader = CustomDatasetDataLoader(opt)
    dataset = data_loader.load_data()
    return dataset


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def derive_seed(*keys):
    """A 32-bit seed determined by the integers ``keys`` (e.g. run seed, epoch, iteration)."""
    return int(np.random.SeedSequence(list(keys)).generate_state(1)[0])


class EpochPermutation(torch.utils.data.Sampler):
    """Shuffled dataset indices whose order in each epoch is drawn from (seed, epoch) alone, independent of the
    global RNG, so a resumed run rebuilds the permutation of the epoch it stopped in and continues it from
    ``start`` instead of replaying the epoch from its first sample."""

    def __init__(self, n, seed):
        self.n, self.seed = n, seed
        self.epoch, self.start = 0, 0

    def set_epoch(self, epoch, start):
        assert 0 <= start < self.n, (start, self.n)
        self.epoch, self.start = epoch, start

    def __iter__(self):
        g = torch.Generator().manual_seed(derive_seed(self.seed, self.epoch))
        return iter(torch.randperm(self.n, generator=g)[self.start:].tolist())

    def __len__(self):
        return self.n - self.start


class CustomDatasetDataLoader:
    """Wrapper class of Dataset class that performs multi-threaded data loading"""

    def __init__(self, opt):
        """Initialize this class

        Step 1: create a dataset instance given the name [dataset_mode]
        Step 2: create a multi-threaded data loader.
        """
        self.opt = opt
        dataset_class = find_dataset_using_name(opt.dataset_mode)
        self.dataset = dataset_class(opt)
        print("dataset [%s] was created" % type(self.dataset).__name__)

        # Training shuffles with EpochPermutation, and the workers' seeds come from self.generator, which
        # set_epoch seeds from (seed, epoch, start): neither depends on the global RNG.
        self.sampler = EpochPermutation(len(self.dataset), opt.seed) if opt.isTrain else None
        self.generator = torch.Generator() if opt.isTrain else None
        self.dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=opt.batch_size,
            sampler=self.sampler,
            generator=self.generator,
            num_workers=int(opt.num_threads),
            worker_init_fn=seed_worker,
            drop_last=True if opt.isTrain else False,
            pin_memory=True,
        )

    def set_epoch(self, epoch, start=0):
        """Shuffle for ``epoch`` and begin it at sample ``start`` (nonzero for the epoch a resumed run stopped in)."""
        self.dataset.current_epoch = epoch
        self.sampler.set_epoch(epoch, start)
        self.generator.manual_seed(derive_seed(self.opt.seed, epoch, start))

    def load_data(self):
        return self

    def __len__(self):
        """Return the number of data in the dataset"""
        return len(self.dataset)

    def __iter__(self):
        """Return a batch of data"""
        for i, data in enumerate(self.dataloader):
            yield data
