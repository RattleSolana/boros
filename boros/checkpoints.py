# SPDX-License-Identifier: Apache-2.0
"""Portable update-boundary snapshots, including the host initialization/dropout RNG."""

from dataclasses import asdict
import math
import random

from boros_run.records import (
    decode_record, digest, encode, fields, require, unhex, unique_write,
)
from . import optim
from .data import integer
from .network import _signature_tools
from .safetensors import _deserialize, _metadata, _read, _serialize
from .tensor import _RNG

_FORMAT = "BOROS-GRAPH-1"
_GROUPED = "BOROS-GRAPH-2"
_KIND = "graph-checkpoint"


def _random_state():
    version, words, spare = _RNG.getstate()
    return {"version": version, "words": list(words),
            "gauss": None if spare is None else spare.hex()}


def _checked_rng(record):
    fields(record, "version", "words", "gauss")
    require(type(record["version"]) is int and record["version"] == 3, "unsupported RNG version")
    words = record["words"]
    require(type(words) is list and len(words) == 625, "invalid RNG state length")
    for word in words[:-1]:
        integer("generator word", word, 0, 2**32-1)
    integer("generator index", words[-1], 0, 624)
    spare = record["gauss"]
    if spare is not None:
        require(type(spare) is str and len(spare) <= 48, "invalid cached Gaussian")
        try:
            spare = float.fromhex(spare)
        except (ValueError, OverflowError) as exc:
            raise ValueError("invalid cached Gaussian") from exc
        require(math.isfinite(spare) and spare.hex() == record["gauss"], "invalid cached Gaussian")
    state = (3, tuple(words), spare)
    # Validate on a private instance before changing the live generator.
    random.Random(0).setstate(state)
    return state


def _binding(tensors):
    # Names, shapes and the exact bits of every parameter, persistent buffer
    # and optimizer slot are bound even when two tensors have the same extent.
    return digest(encode({k: [list(v.shape), digest(v._node.read())] for k, v in tensors.items()}))


def _structure(model):
    """Bind child aliases and the settings of built-in modules without storing code."""
    names = {id(module): name for name, module in model.named_modules()}
    nodes = []
    for name, module in model.named_modules():
        kind = type(module)
        settings = {}
        if kind.__module__ in ("boros.nn", "boros.nn._transformer", "boros.nn._recurrent"):
            for key in ("in_features", "out_features", "normalized_shape", "dim",
                        "p", "eps", "approximate", "start_dim", "end_dim", "reduction", "beta", "delta",
                        "label_smoothing", "num_embeddings", "embedding_dim", "padding_idx",
                        "in_channels", "out_channels", "kernel_size", "stride", "padding",
                        "padding_mode", "dilation", "groups", "ceil_mode", "return_indices",
                        "count_include_pad", "divisor_override", "output_size", "num_features",
                        "momentum", "track_running_stats", "affine", "num_groups", "num_channels",
                        "embed_dim", "num_heads", "kdim", "vdim", "dropout", "batch_first",
                        "add_zero_attn", "norm_first", "activation_name", "num_layers",
                        "d_model", "nhead", "ignore_index", "input_size", "hidden_size",
                        "nonlinearity", "bidirectional", "proj_size"):
                if hasattr(module, key):
                    value = getattr(module, key)
                    # Older Conv2d snapshots always implied zero padding.
                    if key == "padding_mode" and value == "zeros" and kind.__name__ == "Conv2d":
                        continue
                    if key == "ignore_index" and value == -100:
                        continue
                    if key == "dropout" and type(value) is not float:
                        continue
                    settings[key] = value.hex() if type(value) is float else value
        if kind.__module__ == "boros.nn._recurrent":
            settings["bias"] = module.bias
        children = [(key, names[id(child)]) for key, child in module.named_children()]
        nodes.append((name, kind.__name__, settings, children))
    return digest(encode(nodes))


def _parameters(model, optimizer):
    names = {p: name for name, p in model.named_parameters()}
    require(all(p in names for p in optimizer._params), "optimizer refers to a different model")
    return [names[p] for p in optimizer._params]


def save_checkpoint(path, model, optimizer, *, metadata=None, sign_with=None):
    """Write a new SafeTensors training snapshot. Return its external SHA-256 head."""
    require(isinstance(optimizer, optim.Optimizer), "expected a bound optimizer")
    require(sign_with is not None or not getattr(model, "_signed_snapshot", False),
            "use sign_with when continuing a signed snapshot")
    metadata = {} if metadata is None else metadata
    _metadata(metadata)
    tensors = {"model." + name: value for name, value in model.state_dict().items()}
    counts = [0]*len(optimizer._params)
    configs = optimizer._settings()
    if len(configs) == 1:
        # Preserve the exact v1 payload, including signed checkpoint heads.
        settings = optim.describe(configs[0])
    else:
        settings = [{"params": ids, "settings": optim.describe(config)}
                    for config, ids in zip(configs, optimizer._indices(), strict=True)]
    for i, state in optimizer.state_dict()["state"].items():
        counts[i] = state["step"]
        for name in optim._names(configs[0]):
            tensors[f"optimizer.{i}.{name}"] = state[name]
    body = {
        "format": _FORMAT if len(configs) == 1 else _GROUPED,
        "structure": _structure(model),
        "binding": _binding(tensors),
        "optimizer": settings,
        "parameters": _parameters(model, optimizer),
        "steps": counts,
        "training": {k: m.training for k, m in model.named_modules()},
        "trainable": {k: p.requires_grad for k, p in model.named_parameters()},
        "random": _random_state(),
        "metadata": metadata,
    }
    record = {"body": body}
    if sign_with is not None:
        signing = _signature_tools()
        record = signing.sign(signing.private_key(sign_with), _KIND, body)
    data = _serialize(tensors, {"boros_training": encode(record).decode("ascii")})
    unique_write(path, data)
    return digest(data)


def _restore_optimizer(optimizer, body, tensors):
    records = body["optimizer"]
    if body["format"] == _FORMAT:
        records = [{"params": list(range(len(optimizer._params))), "settings": records}]
    require(type(records) is list and len(records) == len(optimizer._groups),
            "optimizer group count mismatch")
    configs = []
    for record in records:
        fields(record, "params", "settings")
        config = optim.restore(record["settings"])
        require(type(config) is type(optimizer._configs[0]), "optimizer type mismatch")
        configs.append(config)
    optim._check_slots(configs)
    groups = [dict(asdict(config), params=record["params"])
              for config, record in zip(configs, records, strict=True)]
    counts = body["steps"]
    require(type(counts) is list and len(counts) == len(optimizer._params),
            "invalid optimizer step counts")
    state = {}
    for i, count in enumerate(counts):
        integer("step", count, 0, optim.MAX_UPDATES)
        if count:
            state[i] = {"step": count}
            for name in optim._names(configs[0]):
                key = f"optimizer.{i}.{name}"
                require(key in tensors, f"missing optimizer buffer {key}")
                state[i][name] = tensors.pop(key)
    return optimizer._checked_state({"state": state, "param_groups": groups})


def _flags(values, target):
    require(type(values) is dict and set(values) == set(target)
            and all(type(v) is bool for v in values.values()), "snapshot module tree differs")


def load_checkpoint(path, model, optimizer, *, expect=None, owner=None, restore_rng=True):
    """Restore into an existing architecture. Validate the whole snapshot before mutation."""
    require(isinstance(optimizer, optim.Optimizer), "expected a bound optimizer")
    require(type(restore_rng) is bool, "restore_rng must be boolean")
    tensors, meta = _deserialize(_read(path, expect), exact=True)
    fields(meta, "boros_training")
    record = decode_record(meta["boros_training"].encode("utf-8"))
    signed = owner is not None or "signature" in record
    if signed:
        require(owner is not None and expect is not None,
                "signed snapshots require a trusted owner key and a pinned head")
        signing = _signature_tools()
        body = signing.authenticate(record, _KIND, signing.public_id(owner))
    else:
        fields(record, "body")
        body = record["body"]
    fields(body, "format", "structure", "binding", "optimizer", "parameters", "steps", "training",
           "trainable", "random", "metadata")
    expected = _FORMAT if len(optimizer._groups) == 1 else _GROUPED
    require(body["format"] == expected, "unsupported graph snapshot or optimizer group count")
    require(body["structure"] == _structure(model), "model structure or settings differ")
    unhex(body["binding"], 32)
    require(body["binding"] == _binding(tensors), "tensor data differs from snapshot")
    require(body["parameters"] == _parameters(model, optimizer), "optimizer parameter order mismatch")
    modules = dict(model.named_modules())
    params = dict(model.named_parameters())
    _flags(body["training"], modules)
    _flags(body["trainable"], params)
    _metadata(body["metadata"])
    rng = _checked_rng(body["random"])
    prepared = _restore_optimizer(optimizer, body, tensors)
    require(all(k.startswith("model.") for k in tensors), "unexpected snapshot tensor")
    changes, _ = model._checked_state({k[6:]: v for k, v in tensors.items()}, True)
    trainable = {p: body["trainable"][name] for name, p in params.items()}
    for dest, raw in changes:
        dest._replace(raw, trainable.get(dest))
        dest.grad = None
    for name, child in modules.items():
        child.training = body["training"][name]
    optimizer._configs, optimizer._states, optimizer.param_groups = prepared
    model._signed_snapshot = signed
    if restore_rng:
        _RNG.setstate(rng)
    return body["metadata"]
