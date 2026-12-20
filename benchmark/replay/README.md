# Replaying 7,200 Optdigits updates

The indexed verifier replayed the complete training run in **618.417 ms** at the median. Expanded batches took **1,128.408 ms**. Indexed replay finished first in all 12 pairs on one logical Intel Core i5-14400 CPU.

| Replay path | Input to Rattle | Processes | Median |
| --- | ---: | ---: | ---: |
| [IVR1](../../examples/indexed_verify_net/README.md) | 3,329,756 bytes | 1 | 618.417 ms |
| FIT1 followed by SEQ1 | 272,365,456 bytes | 17 | 1,128.408 ms |

The input shrank by **98.78%** and median time fell by **45.2%**. Both paths check all 38,500 parameter bytes, reuse the same numerical step, and recompute every update from the initial weights. Indexed replay sends each observation once. Expanded replay sends a new copy on every visit and passes the current model between invocations.

[Raw observations](results.json) · [Measurement code](measure.py) · [Audit](audit.py) · [Training comparison](../permutation/README.md)

## Method

Each timer covers a call to `model.verify(x, y)` with in-memory rows, including preparation, the ordered data digest, initialization, shuffling, runtime checks, subprocess overhead, training and the final comparison. CSV loading, the original fit, signing and compilation are excluded. An instrumented warm-up per path records every input length and digest outside the timers. The order alternates each pair. The output is checked against the [published Optdigits checkpoint](../../examples/classify/README.md) before timing. These results describe this CPU and fixture. They measure replay, a separate operation from training.

## Reproduce

Audit the recorded manifest, calls, timings and six negative controls with `python3 -B benchmark/replay/audit.py`. An offline audit cannot establish the origin of a time measurement. To make a new measurement, use the pinned Rattle compiler on Linux x86-64 with AVX2.

```sh
sh scripts/build-runtime.sh "$RATTLE"
work=$(mktemp -d)
python3 -B -m boros digits --out "$work/demo"
python3 -B benchmark/replay/measure.py "$work/demo/train.csv" "$work/results.json" --cpu 0
```

The [UCI Optdigits dataset](https://doi.org/10.24432/C50P49) is by E. Alpaydin and C. Kaynak (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The results contain timings and digests only.
