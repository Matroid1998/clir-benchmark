#!/bin/bash
# Use the staged project, with the immutable input campaign's dependencies.
set -eo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
base="${SCRATCH:?}/clir-benchmark"
source "$base/env.sh"
set -u
campaign=${1:?Campaign path required}
stage=${2:?Stage required}
shift 2
export PYTHONPATH="$project/src:$campaign/python-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ -n ${SLURM_TMPDIR:-} ]]; then export SQLITE_TMPDIR="$SLURM_TMPDIR"; fi
cd "$project"
case "$stage" in
    benchmark) exec "$base/venv/bin/python" scripts/benchmark_bm25_workers.py "$@" ;;
    rollout) exec "$base/venv/bin/python" scripts/rollout_bm25_workers.py "$@" ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
