#!/bin/bash
# Train one model on LeCarnet as a PBS job. Submit from the repo root on the cluster:
#   qsub -v MODEL=ar    scripts/pbs_lecarnet.sh
#   qsub -v MODEL=block scripts/pbs_lecarnet.sh   # block_size 16
#   qsub -v MODEL=set   scripts/pbs_lecarnet.sh
# Extra train flags can go in EXTRA, e.g. -v MODEL=ar,EXTRA="--epochs 5".
# The token stream is prepared once with:
#   python src/prepare_data.py --dataset MaxLSB/LeCarnet --tokenizer lightonai/pagnol-small --out data/lecarnet
#PBS -N dlm_lecarnet
#PBS -q gpu
#PBS -l walltime=6:00:00
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_80:gpu_mem=40gb:mem=16gb:scratch_local=20gb
#PBS -m ae

set -eo pipefail
: "${MODEL:?set MODEL=ar|block|set (qsub -v MODEL=...)}"
REPO=${PBS_O_WORKDIR}
RESULTS=${REPO}/checkpoints_lecarnet/${MODEL}

# clean scratch on exit; metrics/checkpoint/log are written under REPO
trap 'clean_scratch 2>/dev/null || rm -rf "${SCRATCHDIR:?}"/*' EXIT

# the environment lives in the shared home (built once with `uv sync`); data is copied to fast scratch
mkdir -p "${RESULTS}"
cp -r "${REPO}/data/lecarnet" "${SCRATCHDIR}/data"
cd "${REPO}"
export PATH="${PBS_O_HOME:-$HOME}/.local/bin:$PATH"
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi -L || true

BLOCK_ARGS=()
if [[ "${MODEL}" == "block" ]]; then
  BLOCK_ARGS=(--block-size 16)
fi

uv run --frozen python -m train --model "${MODEL}" --data "${SCRATCHDIR}/data" \
    --out "${RESULTS}" --workers 4 \
    --amp --batch-size 64 --lr 3e-4 --epochs 20 --steps-per-epoch 1000 \
    --val-batches 100 --seq-len 512 --tokenizer "lightonai/pagnol-small" \
    --d-model 256 --heads 8 --layers 8 "${BLOCK_ARGS[@]}" ${EXTRA:-} \
    2>&1 | tee "${RESULTS}/train.log"
