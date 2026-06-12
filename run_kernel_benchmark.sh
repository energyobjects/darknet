#!/bin/bash
# A/B kernel benchmark: baseline commit vs current branch.
# Usage: ./run_kernel_benchmark.sh [baseline-ref]   (default d17e3525)
set -e

BASELINE=${1:-d17e3525}
CURRENT=$(git rev-parse --abbrev-ref HEAD)
JOBS=$(nproc)

if ! git diff --quiet src-lib/; then
	echo "src-lib/ has uncommitted changes; commit or stash first." >&2
	exit 1
fi

echo "== compiling benchmark =="
nvcc -O2 -o /tmp/bench_cuda benchmark_cuda_kernels.cu -Lbuild/src-lib -ldarknet -Xlinker -rpath -Xlinker "$PWD/build/src-lib"

echo "== baseline: $BASELINE =="
git checkout -q "$BASELINE"
cmake --build build -j"$JOBS" >/dev/null
/tmp/bench_cuda | tee /tmp/bench_baseline.txt

echo "== optimized: $CURRENT =="
git checkout -q "$CURRENT"
cmake --build build -j"$JOBS" >/dev/null
/tmp/bench_cuda | tee /tmp/bench_optimized.txt

echo
echo "== side by side (baseline | optimized) =="
paste /tmp/bench_baseline.txt /tmp/bench_optimized.txt | column -t -s$'\t'
