# SPDX-License-Identifier: Apache-2.0
"""Make a portable, source-only project runner from an explicit file list."""

import io
from pathlib import Path
from zipfile import ZipFile, ZipInfo
from zipimport import zipimporter

# The kit and wheel use this list too. Keep user files, datasets, compiled
# binaries, machine-specific paths and interpreter caches out of the zip.
MODULES = (
    "boros/_bundle.py", "boros/_version.py", "boros/__init__.py", "boros/data.py",
    "boros/network.py", "boros/runtime.py", "boros/project.py", "boros/_starter.py",
    "boros/_tabular.py", "boros/portable.py", "boros/_transport.py", "boros/_layout.py",
    "boros/_reductions.py", "boros/_session.py", "boros/_mask.py", "boros/_graph.py", "boros/tensor.py", "boros/autograd.py",
    "boros/nn/__init__.py", "boros/nn/functional.py", "boros/nn/_spatial.py",
    "boros/nn/_attention.py", "boros/nn/_transformer.py", "boros/nn/_recurrent.py",
    "boros/nn/init.py", "boros/nn/utils/__init__.py", "boros/nn/utils/rnn.py",
    "boros/utils/__init__.py", "boros/utils/data.py", "boros/safetensors.py",
    "boros/checkpoints.py", "boros/graph_run.py", "boros/classification.py",
    "boros/optim.py", "boros/lr_scheduler.py", "boros/wide.py", "boros_run/__init__.py", "boros_run/_resources.py",
    "boros_run/_programs.py", "boros_run/records.py", "verify/__init__.py",
    "verify/packet.py", "verify/differences.py",
)
MAIN = b"""from boros.project import entrypoint
entrypoint()
"""


def source(name):
    from boros_run._resources import INSTALLED, ROOT
    if isinstance(__loader__, zipimporter):
        with ZipFile(__loader__.archive) as z:
            return z.read(name)
    if name in ("LICENSE", "NOTICE") and INSTALLED:
        from importlib.metadata import distribution
        return distribution("boros-rattle").read_text("licenses/" + name).encode("utf-8")
    if name.startswith(("boros/", "boros_run/")):
        return (Path(__file__).resolve().parents[1] / name).read_bytes()
    return (ROOT / name).read_bytes()


def build():
    from boros_run._programs import TARGETS
    pins = tuple(path + "/verdict.sha256" for path in TARGETS.values())
    output = io.BytesIO()
    with ZipFile(output, "w") as z:
        for name in sorted((*MODULES, *pins, "LICENSE", "NOTICE", "__main__.py")):
            entry = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, MAIN if name == "__main__.py" else source(name))
    return output.getvalue()
