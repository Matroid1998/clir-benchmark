#!/bin/bash
# CPU gates and aggregation for the reviewed December campaign.
set -eo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
run=$(dirname "$project")
base=${SCRATCH:?}/clir-benchmark
source "$base/env.sh"
set -u
export PYTHONPATH="$project/src:$run/python-deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ -n ${SLURM_TMPDIR:-} ]]; then export SQLITE_TMPDIR="$SLURM_TMPDIR"; fi
cd "$project"
exec "$base/venv/bin/python" scripts/reviewed_campaign.py "$@"
