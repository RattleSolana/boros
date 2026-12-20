# Train and verify MNIST

Boros trained a **784 → 128 → 10** network on 60,000 handwritten digits. It classified **9,800 of 10,000** official test images correctly. The [recorded run](evidence.json) includes all dataset and executable hashes, checkpoint digests, the score digest and a deliberate one-bit difference.

## Run from a checkout

Use a [verified CPU build](../../docs/runtime.md#build-once). No Python numerical packages are required.

```sh
run=$(mktemp -d)
python3 -B -m boros mnist --data "$run/data" --out "$run/output" --download
python3 -B check/mnist.py --data "$run/data" --run "$run/output"
```

Omit `--download` to use an existing directory with the four pinned gzip files. A [portable kit](../../docs/runtime.md#build-once) can run the first command as `bin/boros mnist` with the same flags. Choose a new output directory. The example runs training several times to test replay.

## Use the model

```python
from boros import Sequential, load, optim
from boros.datasets import mnist
from boros.classification import assess

train = mnist("data", download=True)
test = mnist("data", train=False, download=True)
net = Sequential(784, 128, 10, scale=255, classifier=True, loss="cross_entropy",
                 optimizer=optim.SGD(lr=0.05, momentum=0.9))
trained = net.fit(*train, epochs=12, batch_size=128, shuffle_seed=1709)
head = trained.save("digits.bnet")
restored = load("digits.bnet", expect=head)
assert restored.verify(*train)
print(assess(restored, *test))
print(restored.predict_proba(test[0][:1])[0])
```

Use the same encoded images when replaying. Each image is 784 unsigned bytes. Rattle divides each pixel by 255 in binary64. The hidden layer uses ReLU and the output layer produces ten logits. The seed is 12345. Every epoch visits each row once. Each of the 12 epochs has 468 full batches of 128 and a final batch of 96.

## What the experiment tests

1. Save after four epochs. Reload, replay and resume for eight more.
2. Train again from the same seed for twelve uninterrupted epochs. All 101,770 parameters and their velocities must match across the two paths, a total of 1,628,320 bytes.
3. Load the final checkpoint and replay its 5,628 updates. Score the separate test images with [checked class decisions](../dense_net/README.md). The optional audit independently selects labels on the host from the raw scores.
4. Flip bit 0 in the last velocity, attached to the output bias for digit 9. Recompute the unsigned checksums and reload. All 100,000 scores must remain byte-identical. A verifier must reject this state and the difference mask must identify exactly the changed bit.

The edit is in optimizer state, which affects future training and is unused during prediction. This explains the identical scores. The deliberately wrong file is a test fixture. Keep it separate from accepted checkpoints.

The accuracy is a measurement for this seed and recipe. Rattle checks the executable's specified arithmetic and I/O. It does not prove statistical generalization, independence of the test data or the identity of the person performing the work. The host chooses the data and constructs the schedule.

## Data

The MNIST database is by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. See the [dataset description](https://www.tensorflow.org/datasets/catalog/mnist) and [TorchVision loader](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py). [Boros](../../boros/datasets.py) checks SHA-256 before decompressing and validates each IDX header and exact payload length. Existing corrupt files are left untouched. The repository contains the loader and measurements only.
