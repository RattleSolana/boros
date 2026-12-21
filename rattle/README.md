# Rattle libraries

Each library keeps its implementation in `src/`, its mathematical contracts in `specs/` and its AnTT proofs in `proofs/`. The build checks these together. Start with the [training walkthrough](../docs/walkthrough.md), [public API](../docs/api.md) or [verification scope](../docs/verification.md).

| Area | Libraries |
| --- | --- |
| Tensors and arithmetic | [boros](boros/src/lib.rt), [linalg](linalg/src/lib.rt), [parallel](parallel/src/lib.rt), [batched](batched/src/lib.rt) |
| Gradients and graphs | [backward](backward/src/lib.rt), [graph_math](graph_math/src/lib.rt), [routing](routing/src/lib.rt), [attention](attention/src/lib.rt), [tape](tape/src/lib.rt) |
| Training | [sequential](sequential/src/lib.rt), [dense](dense/src/lib.rt), [optim](optim/src/lib.rt), [momentum](momentum/src/lib.rt), [objective](objective/src/lib.rt), [classification](classification/src/lib.rt) |
| Checkpoints and requests | [checkpoint](checkpoint/src/lib.rt), [dense_codec](dense_codec/src/lib.rt), [graph_packet](graph_packet/src/lib.rt), [optim_packet](optim_packet/src/lib.rt), [graph_steps](graph_steps/src/lib.rt) |

The [kernel](kernel/src/lib.rt) and [nn](nn/src/lib.rt) libraries support earlier experimental programs built with proofs disabled. The [Python neural network API](../boros/nn/) uses the checked graph runtime.

Internal Bazel targets live under `//rattle/`, for example `//rattle/linalg`. Existing external projects can keep the [`@boros//boros` dependency](../boros/BUILD.bazel) and `use boros::{Tensor, Linear};`. The upstream compiler is a separate checkout linked under `third_party/rattle`.
