# SPDX-License-Identifier: Apache-2.0
"""Small, dependency-free dataset readers for Boros."""

from gzip import GzipFile
from io import BytesIO
from pathlib import Path
import struct
from urllib.error import URLError
from urllib.request import urlopen

from boros_run.records import digest, require, unique_write
from boros_run._resources import read


MNIST = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
_MIRRORS = ("https://ossci-datasets.s3.amazonaws.com/mnist/",
            "https://storage.googleapis.com/cvdf-datasets/mnist/")
_LIMIT = 12 << 20


def _archive(root, name, download):
    path = root / name
    if not path.exists() and download:
        root.mkdir(exist_ok=True, parents=True)
        for mirror in _MIRRORS:
            try:
                with urlopen(mirror + name, timeout=60) as stream:
                    data = stream.read(_LIMIT+1)
            except (URLError, OSError):
                continue
            if len(data) <= _LIMIT and digest(data) == MNIST[name]:
                try:
                    unique_write(path, data)
                except FileExistsError:
                    pass  # A concurrent reader may have installed the archive.
                break
        else:
            raise ValueError(f"no mirror returned the pinned {name} archive")
    raw = read(path, _LIMIT)
    require(digest(raw) == MNIST[name], f"unexpected digest for {name}")
    return raw


def _idx(raw, count, images):
    header = struct.pack(">4I", 2051, count, 28, 28) if images else struct.pack(">2I", 2049, count)
    size = count * (784 if images else 1)
    with GzipFile(fileobj=BytesIO(raw)) as stream:
        require(stream.read(len(header)) == header, "unexpected MNIST dimensions or split")
        payload = stream.read(size+1)
        require(len(payload) == size, "unexpected MNIST payload size")
    if images:
        return memoryview(payload).cast("B", (count, 784))
    require(max(payload) < 10, "invalid MNIST label")
    return memoryview(payload)


def mnist(root, *, train=True, download=False):
    """Read the pinned training or test split as read-only unsigned-byte buffers.

    Return (images, labels) shaped (N, 784) and (N,). Use scale=255 on the
    model. An existing file with an unexpected digest is never overwritten.
    """
    require(type(train) is bool and type(download) is bool, "train and download must be booleans")
    split, count = ("train", 60000) if train else ("t10k", 10000)
    features = _archive(Path(root), split+"-images-idx3-ubyte.gz", download)
    targets = _archive(Path(root), split+"-labels-idx1-ubyte.gz", download)
    return _idx(features, count, True), _idx(targets, count, False)
