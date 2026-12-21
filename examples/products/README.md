# Products and tensor updates

This [proof-enabled program](src/main.rt) computes a dot product and a row-major matrix product. The first entry is the same scalar in both calculations.

```text
[1, 2] · [3, 4] = 11
[1, 2] × [[3, 5], [4, 6]] = [11, 17]
```

It also checks a 17-column SIMD result with a scalar tail, a four-column product and an empty inner dimension. The [lane proof](../../rattle/linalg/proofs/Lanes.antt) shows that a block of adjacent columns preserves the same binary64 multiplication and addition order as the scalar calculation.

The example also exercises invalid shapes, magnitudes beyond 2^500, broadcast, transpose, ReLU, sum, pointwise arithmetic and SGD. It uses both functions with explicit caller obligations and checked functions accepting raw slices.

From the project root with the [pinned tools](../../README.md), run

```sh
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/products
./bazel-bin/examples/products/products && echo 'products passed'
```

An exit status of zero is part of the theorem. See [regression](../regression/README.md) for the training workflow and [verification status](../../docs/verification.md) for assumptions.
