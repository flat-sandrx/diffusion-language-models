#!/bin/bash
# Train one model on BUT-LCC (streamed) as a PBS job. Submit from the repo root:
#   qsub -v MODEL=ar    scripts/pbs_train_cz.sh
#   qsub -v MODEL=block scripts/pbs_train_cz.sh
#   qsub -v MODEL=set   scripts/pbs_train_cz.sh
# Extra train.py flags can go in EXTRA, e.g. -v MODEL=ar,EXTRA="--epochs 5".
#PBS -N dlm_train_cz
#PBS -q gpu
#PBS -l walltime=10:00:00
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_89:mem=16gb:scratch_local=20gb
#PBS -m ae

set -eo pipefail
: "${MODEL:?set MODEL=ar|block|set (qsub -v MODEL=...)}"
REPO=${PBS_O_WORKDIR}
RESULTS=${REPO}/checkpoints/cz-${MODEL}

# clean scratch on exit; metrics/checkpoint/log are written under REPO
trap 'clean_scratch 2>/dev/null || rm -rf "${SCRATCHDIR:?}"/*' EXIT

# the environment lives in the shared home (built once with `uv sync`); dataset is streamed
mkdir -p "${RESULTS}"
cd "${REPO}"
export PATH="${PBS_O_HOME:-$HOME}/.local/bin:$PATH"
nvidia-smi -L || true

uv run --frozen python src/train.py --model "${MODEL}" \
    --stream-dataset --dataset BUT-FIT/BUT-LCC --val-split test --workers 0 \
    --out "${RESULTS}" \
    --amp --batch-size 32 --lr 3e-4 --epochs 100 \
    --seq-len 512 --d-model 512 --heads 8 --layers 8 \
    --tokenizer "BUT-FIT/Czech-GPT-2-XL-133k" --steps-per-epoch 1000 --val-batches 100 ${EXTRA:-} \
    2>&1 | tee "${RESULTS}/train.log"
