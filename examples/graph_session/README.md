# Reuse a graph worker

One context can run many [graph and optimizer](../graph/README.md) requests without paying for process startup and executable hashing at every call. On x86-64 Linux with the [Boros runtime](../../docs/runtime.md), run the following example.

```python
import boros as b

p = b.nn.Parameter(3.)
opt = b.optim.SGD([p], lr=0.25)
with b.session():
    for _ in range(2):
        opt.zero_grad()
        (p*p).backward()
        opt.step()
assert p.item() == 0.75
```

The block owns a private local process, with no network listener. Opening a session is lazy. Nested blocks in the same context share the worker. A different thread or forked child can start its own session. Only a complete response of the expected length is accepted. A failed exchange closes the worker without retrying the operation. Leaving the outer block closes the worker and waits for it to exit.

## What is checked

The [AnTT contract](specs/Lib.antt) relates the histories of bytes read on descriptor 0 and written on descriptor 1. Each complete pair must satisfy the same [evaluation relation](../../rattle/graph_packet/specs/Lib.antt) as the isolated graph program. The [proof](proofs/Lib.antt) composes these relations in order. While sending a response, the observed bytes must be a prefix of the checked transcript. A successful exit also requires an empty closing request.

Each message starts with its byte count as an unsigned little-endian 64-bit integer. A request carries exactly one GRF1 or OPT1 payload of up to 512 MiB. A zero request length ends the session without a response. An empty **response** is legal for a graph with no requested outputs. EOF during a frame, including the closing header, is an error. The worker stops at the closing frame and reads nothing after it.

The [Python client](../../boros/_session.py) owns process selection, the size it expects, local socket transport, a 300-second deadline per exchange and cleanup. Inputs, model parameters and optimizer slots are still supplied on each call. The scope does not roll back completed steps or authenticate their history. Use [training replay](../graph_train/README.md) for a linked sequence of updates.

[Protocol and lifetime tests](../../check/session.py) cover mixed response sizes, truncated requests and replies, numerical rejection, scoped reuse, cancellation, concurrent callers, process isolation, timeouts and byte-identical checkpoint continuation.
