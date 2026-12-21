# SPDX-License-Identifier: Apache-2.0
"""Map-style datasets and deterministic, single-process minibatches."""

from collections.abc import Mapping
from itertools import accumulate
import random

from boros_run.records import require
from .. import _layout
from ..data import integer
from ..tensor import Tensor, _RNG, stack


class Dataset:
    """Define __len__ and __getitem__ to supply indexed samples."""

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __getitem__(self, index):
        raise NotImplementedError("provide a sample at the requested index")

    def __len__(self):
        raise NotImplementedError("provide the number of samples")


def _batch(t, indices):
    if t.requires_grad:
        return t[indices]
    # A detached dataset can be much larger than a training step. Materialize
    # the selected rows only, keeping the full dataset off the reverse tape.
    raw = memoryview(t._node.read())
    size = len(raw) // len(t)
    shape = _layout.shape((len(indices), *t.shape[1:]))
    return Tensor._leaf(shape, b"".join(raw[i*size:(i+1)*size] for i in indices))


class TensorDataset(Dataset):
    def __init__(self, *tensors):
        require(tensors and all(isinstance(t, Tensor) and t.ndim for t in tensors),
                "expected tensors with a sample dimension")
        require(all(len(t) == len(tensors[0]) for t in tensors), "inconsistent sample counts")
        self.tensors = tensors

    def __len__(self):
        return len(self.tensors[0])

    def __getitem__(self, index):
        return tuple(t[index] for t in self.tensors)

    def _batch(self, indices):
        return tuple(_batch(t, indices) for t in self.tensors)


class Subset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        n = len(dataset)
        self.indices = tuple(integer("sample index", i, 0, n-1) for i in indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]

    def _batch(self, indices):
        return _fetch(self.dataset, [self.indices[i] for i in indices], default_collate)


def _seed(seed):
    require(seed is None or type(seed) is int, "expected an integer random seed")
    return seed if seed is not None else _RNG.getrandbits(64)


def random_split(dataset, lengths, *, seed=None):
    """Partition the indices without replacement using integer split sizes."""
    n = len(dataset)
    lengths = tuple(integer("split size", s, 0, n) for s in lengths)
    require(sum(lengths) == n, "split sizes must sum to dataset size")
    order = list(range(n))
    random.Random(_seed(seed)).shuffle(order)
    return [Subset(dataset, order[end-size:end])
            for end, size in zip(accumulate(lengths), lengths, strict=True)]


def default_collate(samples):
    """Stack matching tensors and numeric leaves, preserving sample structure."""
    require(samples, "empty batch")
    first = samples[0]
    if isinstance(first, Tensor):
        require(all(isinstance(t, Tensor) and t.shape == first.shape for t in samples),
                "batch tensors must have the same shape")
        if any(t.requires_grad for t in samples):
            return stack(samples)
        shape = _layout.shape((len(samples), *first.shape))
        return Tensor._leaf(shape, b"".join(t._node.read() for t in samples))
    if isinstance(first, Mapping):
        require(all(isinstance(v, Mapping) and v.keys() == first.keys() for v in samples),
                "inconsistent mapping keys in batch")
        return {k: default_collate([v[k] for v in samples]) for k in first}
    if isinstance(first, (tuple, list)):
        require(all(type(v) is type(first) and len(v) == len(first) for v in samples),
                "inconsistent sample structure")
        columns = [default_collate(col) for col in zip(*samples, strict=True)]
        if hasattr(first, "_fields"):
            return type(first)(*columns)
        return type(first)(columns)
    if isinstance(first, (str, bytes)):
        return list(samples)
    return Tensor(samples)


def _fetch(dataset, indices, collate):
    if collate is default_collate and type(dataset) in (TensorDataset, Subset):
        return dataset._batch(indices)
    return collate([dataset[i] for i in indices])


class DataLoader:
    """Iterate batches. iter_epoch(epoch, start_batch=...) restarts a saved cursor."""

    def __init__(self, dataset, batch_size=1, shuffle=False, *, seed=None, drop_last=False,
                 collate_fn=None, num_workers=0):
        require(type(num_workers) is int and num_workers == 0, "only num_workers=0 is supported")
        require(type(shuffle) is bool and type(drop_last) is bool, "expected boolean batch options")
        require(collate_fn is None or callable(collate_fn), "expected a callable collate_fn")
        self.dataset = dataset
        self.batch_size = integer("batch size", batch_size, 1, 4096)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = _seed(seed) if shuffle or seed is not None else 0
        self.collate_fn = default_collate if collate_fn is None else collate_fn
        self.epoch = 0

    def __len__(self):
        count, rest = divmod(len(self.dataset), self.batch_size)
        return count + int(not self.drop_last and bool(rest))

    def __iter__(self):
        batches = self.iter_epoch(self.epoch)
        self.epoch += 1
        return batches

    def iter_epoch(self, epoch, *, start_batch=0):
        """Return an independent iterator. Epoch and batch numbers are zero-based."""
        require(type(epoch) is int and epoch >= 0, "expected a nonnegative epoch")
        batches = len(self)
        integer("batch cursor", start_batch, 0, batches)
        order = range(len(self.dataset))
        if self.shuffle:
            order = list(order)
            random.Random(f"{self.seed}:{epoch}").shuffle(order)
        size = self.batch_size
        return (_fetch(self.dataset, list(order[i*size:(i+1)*size]), self.collate_fn)
                for i in range(start_batch, batches))
