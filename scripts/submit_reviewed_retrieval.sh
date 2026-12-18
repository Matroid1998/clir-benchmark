#!/usr/bin/env bash
# Narval environment shared by the submitter and its offline compute jobs.
set -eo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
base=${SCRATCH:?}/clir-benchmark
source "$base/env.sh"
export PYTHONPATH="$project/src:$base/runs/narval-20261119-shared-indexes/python-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
threads=${SLURM_CPUS_PER_TASK:-1}
if [[ ${CLIR_BM25_PARALLEL:-0} == 1 ]]; then threads=1; fi
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
if [[ -n ${SLURM_TMPDIR:-} ]]; then export SQLITE_TMPDIR="$SLURM_TMPDIR"; fi
cd "$project"
exec "$base/venv/bin/python" "$project/scripts/submit_reviewed_retrieval.py" "$@"
