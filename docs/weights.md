# Move weights and resume a custom network

Choose a file based on what the receiver needs.

| File | Contents | Receiver |
|---|---|---|
| Plain SafeTensors | Named parameters and persistent buffers | Boros, PyTorch or Candle with the same layout |
| Boros graph snapshot in SafeTensors | Model tensors, optimizer state, step counters, module modes, trainable flags, generator state and caller metadata | An existing Boros module and optimizer |
| [Graph run](../examples/graph_train/README.md) | Initial tensors and slots, training inputs, graphs, update coefficients, loss log and final state | Replay on a second machine with `GraphRun.load` |
| [Dense checkpoint](runtime.md#dense-v2) | Architecture, parameters, slots, initialization and training schedule | `boros.Sequential.load` and the independent replay tools |

Boros writes new files and returns the SHA-256 of the exact bytes. A previous file is never overwritten. Keep the expected digest separately if you need to detect a changed or older file.

## Exchange weights

```python
import boros as b
from boros import nn, safetensors

model = nn.Sequential(nn.Linear(3, 7), nn.Tanh(), nn.Linear(7, 2))
head = safetensors.save_model(model, "weights.safetensors")
copy = nn.Sequential(nn.Linear(3, 7), nn.Tanh(), nn.Linear(7, 2))
safetensors.load_model(copy, "weights.safetensors", expect=head)
```

Boros reads dense F64, F32, F16 and BF16 tensors from [SafeTensors](https://github.com/safetensors/safetensors#format). It widens each value to binary64 and writes F64. All values must be finite and within the Boros numerical bounds. There is a limit of 4 MiB for the header, 256 MiB for the expanded tensors and 16,384 tensors per file. Reading and writing use the Python standard library.

```python
from safetensors.torch import load_file, save_file
import torch

net = torch.nn.Sequential(torch.nn.Linear(3, 7), torch.nn.Tanh(), torch.nn.Linear(7, 2)).double()
net.load_state_dict(load_file("weights.safetensors"))
save_file(net.state_dict(), "from-torch.safetensors")
```

Load `from-torch.safetensors` with `boros.safetensors.load_model`. For individual tensors, use `save_file(mapping, path)` and `load_file(path)`. Match parameter names, shapes, orientation and semantics. Boros lists tied parameters once. The weight file does not reconstruct your class, training code or aliases.

## Resume between updates

Save after `step()`. Recreate the same module and pass its parameters to the same optimizer type in the same order. For [parameter groups](parameter-groups.md), preserve the group boundaries as well. The checkpoint checks each parameter name in order. Loading restores the saved hyperparameters, momentum or moments and per-parameter step counts. Supply any dataset cursor as text metadata.

```python
import boros as b
from boros import nn, optim

def build():
    net = nn.Sequential(nn.Linear(3, 7), nn.Dropout(0.2), nn.Linear(7, 2))
    return net, optim.AdamW(net.parameters(), lr=0.01)

b.manual_seed(42)
net, rule = build()
x = b.tensor([[1, 2, 3], [3, 2, 1]])
loss = nn.functional.cross_entropy(net(x), [1, 0])
loss.backward()
rule.step()
head = b.save_checkpoint("step-1.safetensors", net, rule, metadata={"cursor": "1"})

restored, next_rule = build()
meta = b.load_checkpoint("step-1.safetensors", restored, next_rule, expect=head)
assert meta["cursor"] == "1"
next_rule.zero_grad()
nn.functional.cross_entropy(restored(x), [1, 0]).backward()
next_rule.step()
```

Load clears gradients. Save at an update boundary because partially accumulated gradients and live graphs are omitted. The snapshot restores the Boros generator used by initialization and dropout, including a cached normal draw. Use `restore_rng=False` to keep the current generator. Other libraries, data loaders and user code may have independent state. A structural fingerprint checks module names, child aliases and built-in settings. The caller must supply equivalent custom code, dataset and batch order.

## Sign a snapshot

Install the signing extra and create a key with `boros-run keygen signer`. Use `sign_with="signer"` on save. The receiver supplies both `owner="signer/public.hex"` and `expect=head` on load. Obtain them from trusted channels. To save a continuation loaded from a signed file, supply a signing key again.

The signature binds the serialized metadata and a digest covering every tensor name, shape and byte. The external digest selects one exact file. A signer can still sign incorrect work. The snapshot supports continuation and authentication. It carries no evidence that earlier custom Python steps executed as claimed. Use [the recorded dense trainer](runtime.md#what-replay-checks) for independent history checks.

## Reproduce the tests

From the source tree after building the CPU programs, run the following. The final two commands require PyTorch and the upstream `safetensors` package. The Rust example shares the benchmark's pinned Candle dependencies.

```sh
python3 -B check/checkpoints.py
python3 -B check/runtime.py --receiver-python /path/to/another/python3
cargo build --release --locked --jobs 2 --example interop --manifest-path benchmark/mnist/candle/Cargo.toml
python3 -B check/interop.py
python3 -B check/interop.py --candle benchmark/mnist/candle/target/release/examples/interop
```

The runtime test moves a snapshot between two separate installations, comparing the complete file after nine plus seven AdamW updates with dropout. The interchange test starts from PyTorch weights, transfers them through Boros and checks a shared-weight model's prediction, mean squared error, input gradient, parameter gradients and SGD update.

On the x86-64 CPU run with SafeTensors 0.8.0, all four source dtypes widened exactly, including negative zero. PyTorch read the updated Boros model and Boros loaded the Candle result. The table reports absolute differences from the same PyTorch 2.16.0+cpu binary64 calculation. It measures numerical agreement on one update.

| File exchange | Values compared | Maximum absolute difference |
|---|---:|---:|
| Boros → PyTorch | 1,680 | 2.78 × 10⁻¹⁶ |
| Candle 0.11.1 → Boros | 1,680 | 2.22 × 10⁻¹⁶ |

The Rust reference uses [Candle's SafeTensors reader and writer](https://docs.rs/candle-core/latest/candle_core/safetensors/index.html) and the Python reference uses [the upstream PyTorch bindings](https://huggingface.co/docs/safetensors/api/torch). Run [the test](../check/interop.py) and inspect [the Candle step](../benchmark/mnist/candle/examples/interop.rs).
