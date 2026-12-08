#!/bin/bash
# Train one model on BUT-LCC as a PBS job. Documents are streamed and packed
# into --seq-len windows (EOS between documents, no padding). Submit from the repo root:
#   qsub -v MODEL=ar,HF_TOKEN="$HF_TOKEN"    scripts/pbs_train_cz.sh
#   qsub -v MODEL=block,HF_TOKEN="$HF_TOKEN" scripts/pbs_train_cz.sh
#   qsub -v MODEL=set,HF_TOKEN="$HF_TOKEN"   scripts/pbs_train_cz.sh
# Extra train flags can go in EXTRA, e.g. -v MODEL=ar,EXTRA="--epochs 5".
#PBS -N dlm_train_cz
#PBS -q gpu
#PBS -l walltime=24:00:00
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_89:gpu_mem=40gb:mem=16gb:scratch_local=20gb
#PBS -m ae

set -eo pipefail
: "${MODEL:?set MODEL=ar|block|set (qsub -v MODEL=...)}"
# load_dataset and the tokenizer read this from the environment
HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
: "${HF_TOKEN:?set HF_TOKEN (qsub -v MODEL=...,HF_TOKEN=\$HF_TOKEN)}"
export HF_TOKEN
REPO=${PBS_O_WORKDIR}
RESULTS=${REPO}/checkpoints_cz/${MODEL}

# clean scratch on exit; metrics/checkpoint/log are written under REPO
trap 'clean_scratch 2>/dev/null || rm -rf "${SCRATCHDIR:?}"/*' EXIT

# the environment lives in the shared home (built once with `uv sync`); dataset is streamed
mkdir -p "${RESULTS}"
cd "${REPO}"
export PATH="${PBS_O_HOME:-$HOME}/.local/bin:$PATH"
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi -L || true

uv run --frozen python -m train --model "${MODEL}" \
    --stream-dataset --dataset BUT-FIT/BUT-LCC \
    --val-split test --workers 0 \
    --out "${RESULTS}" \
    --amp --batch-size 32 --lr 3e-4 --epochs 60 \
    --seq-len 512 --d-model 768 --heads 12 --layers 20 \
    --tokenizer "BUT-FIT/Czech-GPT-2-XL-133k" \
    --steps-per-epoch 5000 --val-batches 200 ${EXTRA:-} \
    2>&1 | tee "${RESULTS}/train.log"

