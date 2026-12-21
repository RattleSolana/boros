# Choosing a framework

Boros is a CPU alpha for people who need to hand a small training run to someone else and check exactly how it changed a model. Start with the [working examples](../examples/README.md). For a new project, first check that the model fits the [graph limits](autograd.md#scope-and-limits).

## Where each framework fits

| Requirement | What you can do with Boros | Where the alternatives help |
| --- | --- | --- |
| Train from Python | Build modules, call `backward()`, update parameters, or record a [closed training run](autograd.md#replay-custom-training). Boros uses its own lazy graph and a subset of familiar names. | [PyTorch](https://docs.pytorch.org/docs/stable/nn.html) has a larger model and operator library. [Candle](https://docs.rs/candle-nn/latest/candle_nn/) gives Rust programs native layers, losses and optimizers. |
| Choose a device or precision | Use binary64 on x86-64 Linux with AVX2 for the checked runtime. The [portable starter](starter.md) can run a small model in Python without Rattle. | [PyTorch tensors](https://docs.pytorch.org/docs/stable/tensor_attributes) and [Candle tensors](https://docs.rs/candle-core/latest/candle_core/enum.DType.html) support other precisions including F32 and BF16. Both [PyTorch](https://docs.pytorch.org/docs/stable/cuda.html) and [Candle](https://github.com/huggingface/candle#features) have CUDA backends. |
| Compute gradients | Use seeded first-order reverse mode, shared parameters and gradient accumulation. | [PyTorch autograd](https://docs.pytorch.org/docs/2.16/generated/torch.autograd.grad.html) can also differentiate through the gradient computation. |
| Read a large dataset | Stream batches from [NumPy memory maps](autograd.md#train-in-batches). Restart at a known epoch and batch. | [PyTorch DataLoader](https://docs.pytorch.org/docs/2.16/utils/data.html) can use multiple worker processes. Boros loads in one process. |
| Run a sequence model | Use [recurrent networks](recurrent.md) or [attention and Transformers](autograd.md#multi-head-attention-and-transformers). For variable lengths, [pack the valid rows](recurrent.md#pack-variable-length-batches) of an RNN, GRU or LSTM batch. The packed row limit is 4,096. | [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html) accepts packed sequences with integer size and index metadata. Boros exposes these as detached binary64 tensors. |
| Share weights or continue training | [Import SafeTensors](weights.md) with F16, BF16, F32 or F64 weights. Boros widens them to F64. Use a Boros training snapshot to restore the optimizer and host generator. | Use the [interchange test](../check/interop.py) to check matching names, orientations, gradients and updates in PyTorch and Candle. A model definition still needs to exist in each framework. |
| Work across machines | Use [signed assignments](submissions.md) and replay. Each recipient recomputes a supplied result. | For synchronous distributed training, [PyTorch distributed](https://docs.pytorch.org/docs/2.16/distributed.html) provides collectives and [Candle](https://github.com/huggingface/candle#features) supports multi-GPU communication with NCCL. |

Boros records the bytes needed to recompute a numerical claim. A trusted starting checkpoint and independent request or digest identify the assignment. A matching replay establishes consistency with that assignment. It cannot establish where a model ran, whether the data were collected fairly or how well the model generalizes. The [verification guide](verification.md) explains which operations are checked in Rattle and which decisions stay in Python.

## Compare a workload

- **Dense classification.** [MNIST](../benchmark/mnist/README.md) measures a complete 469-update training epoch. Compare prepared inputs and full data preparation separately. Zero pixels benefit the sparse matrix path. On the same network with [fully dense synthetic inputs](../benchmark/density/README.md), both PyTorch implementations led.
- **Custom training.** The [regression benchmark](../benchmark/mlp/README.md) compares individual updates, a warm worker and two replayable schedules. Repeating a loss is useful when the data and masks are fixed. For different batches pass a sequence of losses. See the [eight-batch AdamW benchmark](../benchmark/models/README.md) for the cost of CNN and Transformer training.
- **Many small matrices.** [Batched products](../benchmark/graph/README.md) measure forward evaluation and both seeded gradients. The checked runtime also transfers its inputs and results. A [session](autograd.md#reuse-a-worker) keeps a graph worker alive across calls.
- **Training replay.** The [one-bit experiment](../examples/graph_train/README.md) shows why an unchanged prediction can hide a changed training state. Replay time is an additional cost.

Use matching shapes, dtypes, batch order and initial values. State which work is inside the timer, pin thread counts and compare enough rounds to see variability. A 1.5× throughput target means finishing the same work in at most two thirds of the comparison time. See [the benchmark index](../benchmark/overview.md) for raw samples and limitations.
