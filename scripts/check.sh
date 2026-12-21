#!/bin/sh
# Release check. All compilation and execution take place on x86-64 Linux.
set -eu
case $# in
    1|2) ;;
    *) echo "usage: $0 RATTLE_ROOT [NEW_ARTIFACT_DIRECTORY]" >&2; exit 2 ;;
esac
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)
rattle=$(CDPATH='' cd -- "$1" && pwd -P)
export PYTHONDONTWRITEBYTECODE=1
export PYTHONOPTIMIZE=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BOROS_STRICT_TOOLCHAIN=1
# Some negative tests deliberately abort the experimental executables.
ulimit -c 0
sh "$root/scripts/check-rattle.sh" "$rattle"
if [ "$#" -eq 2 ]; then
    mkdir -- "$2"
    out=$(CDPATH='' cd -- "$2" && pwd -P)
else
    out=$(mktemp -d "${TMPDIR:-/tmp}/boros-check.XXXXXXXX")
    trap 'rm -rf -- "$out"' EXIT
    trap 'exit 1' HUP INT TERM
fi

cd "$root"
echo "=== Python reference models ==="
python3 -B check/repository.py
python3 -B check/agent_skill.py
python3 check/reference.py
python3 -B check/mnist.py
echo "=== Proof-enabled builds, executions and negative controls ==="
python3 check/proof.py "$rattle" --artifacts "$out/verified"
python3 check/verify.py "$out/verified/verify"
python3 check/wide.py --verified "$out/verified"
python3 -B check/graph.py "$out/verified/graph"
python3 check/linear_fit.py "$out/verified/linear_fit" "$out/verified/verify"
python3 check/sequential.py "$rattle" --replay "$out/verified/verify_net" \
    --train "$out/verified/train_net"
python3 check/predict_net.py "$out/verified/predict_net"
python3 -B check/classify_net.py "$out/verified/classify_net"
python3 check/diff_net.py "$out/verified/diff_net"
python3 -B examples/indexed_fit/check.py --binary "$out/verified/indexed_fit" \
    --fit1 "$out/verified/train_net" --verify "$out/verified/indexed_verify_net" --limit
python3 -B examples/permutation/check.py --binary "$out/verified/permutation"
echo "=== Python interface and portable runtime ==="
BOROS_BIN_DIR="$out/verified" python3 -B check/network.py
BOROS_BIN_DIR="$out/verified" python3 -B check/starter.py
BOROS_BIN_DIR="$out/verified" python3 -B check/dense.py
BOROS_BIN_DIR="$out/verified" python3 -B check/graph_api.py
BOROS_BIN_DIR="$out/verified" python3 -B check/graph_run.py
BOROS_BIN_DIR="$out/verified" python3 -B check/schedulers.py
BOROS_BIN_DIR="$out/verified" python3 -B check/param_groups.py
BOROS_BIN_DIR="$out/verified" python3 -B check/initialization.py
BOROS_BIN_DIR="$out/verified" python3 -B check/robust.py
BOROS_BIN_DIR="$out/verified" python3 -B check/where.py
BOROS_BIN_DIR="$out/verified" python3 -B check/reductions.py
BOROS_BIN_DIR="$out/verified" python3 -B check/graph_demo.py
BOROS_BIN_DIR="$out/verified" python3 -B check/vision.py
BOROS_BIN_DIR="$out/verified" python3 -B check/conv1d.py
BOROS_BIN_DIR="$out/verified" python3 -B check/attention.py
BOROS_BIN_DIR="$out/verified" python3 -B check/transformer.py
BOROS_BIN_DIR="$out/verified" python3 -B check/recurrent.py
BOROS_BIN_DIR="$out/verified" python3 -B check/packed.py
BOROS_BIN_DIR="$out/verified" python3 -B check/transport.py
BOROS_BIN_DIR="$out/verified" python3 -B check/dense_data.py
BOROS_BIN_DIR="$out/verified" python3 -B check/session.py
BOROS_BIN_DIR="$out/verified" python3 -B check/checkpoints.py
BOROS_BIN_DIR="$out/verified" python3 -B examples/graph/spirals.py
if python3 -c 'import numpy' 2>/dev/null; then
    BOROS_BIN_DIR="$out/verified" python3 -B check/arrays.py
fi
if python3 -c 'import torch' 2>/dev/null; then
    BOROS_BIN_DIR="$out/verified" python3 -B check/dense_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/graph_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/schedulers_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/param_groups_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/initialization_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/robust_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/where_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/reductions_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/layout_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/vision_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/conv1d_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/attention_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/transformer_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/recurrent_torch.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/packed_torch.py
    if python3 -c 'import safetensors.torch' 2>/dev/null; then
        BOROS_BIN_DIR="$out/verified" python3 -B check/interop.py
    fi
fi
python3 -B check/runtime.py --verified "$out/verified"
python3 -I -B scripts/boros_wheel.py "$out/dist" --verified "$out/verified"
if python3 -I -m pip --help 2>/dev/null | grep -q -- '--python'; then
    python3 -B check/wheel.py --verified "$out/verified"
else
    echo "Offline wheel built. Install pip 22.3+ to include the clean install test."
fi
echo "=== Unproved example executables ==="
sh scripts/build-unproved.sh "$rattle" "$out/unproved"
python3 check/binaries.py "$out/unproved"
python3 check/csv_cli.py "$out/unproved/boros"
python3 check/classify.py "$out/unproved/classify"
if python3 -c 'import cryptography' 2>/dev/null; then
    echo "=== Signed assignments, per-worker replay and checkpoint transfer ==="
    python3 check/signed.py "$out/verified/linear_fit" "$out/verified/verify" --checked
    python3 check/signed.py "$out/unproved/boros" "$out/verified/verify"
    BOROS_BIN_DIR="$out/verified" python3 -B examples/handoff/check.py
    BOROS_BIN_DIR="$out/verified" python3 -B check/submission.py
else
    echo "Skipping signed run tests. Install boros_run/requirements.txt to include them."
fi
echo "=== Unproved compiled differential, guard and persistence tests ==="
for test in matmul_differential tensor_bounds model_errors linear_errors linear_grad checkpoint linear_persistence adam fit autodiff backward threads momentum models; do
    python3 "check/$test.py" "$rattle"
done
(
    cd "$out"
    sha256sum verified/* unproved/* dist/*.whl > SHA256SUMS
    sha256sum --check SHA256SUMS
)
echo "Boros release checks passed"
