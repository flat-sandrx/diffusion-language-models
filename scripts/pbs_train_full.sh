#!/bin/bash
# Train one model on TinyStories (mapped HF documents) as a PBS job.
# Submit from the repo root on the cluster:
#   qsub -v MODEL=ar    scripts/pbs_train_full.sh
#   qsub -v MODEL=block scripts/pbs_train_full.sh
#   qsub -v MODEL=set   scripts/pbs_train_full.sh
# Extra train.py flags can go in EXTRA, e.g. -v MODEL=ar,EXTRA="--epochs 5".
#PBS -N dlm_train_full
#PBS -q gpu
#PBS -l walltime=10:00:00
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_89:mem=16gb:scratch_local=20gb
#PBS -m ae

set -eo pipefail
: "${MODEL:?set MODEL=ar|block|set (qsub -v MODEL=...)}"
REPO=${PBS_O_WORKDIR}
RESULTS=${REPO}/checkpoints_full/${MODEL}
DATA_SRC="${REPO}/data/TinyStories"
DATA_DST="${SCRATCHDIR}/data/TinyStories"

# clean scratch on exit; metrics/checkpoint/log are written under REPO
trap 'clean_scratch 2>/dev/null || rm -rf "${SCRATCHDIR:?}"/*' EXIT

# the environment lives in the shared home (built once with `uv sync`); data is copied to fast scratch
mkdir -p "${RESULTS}" "${SCRATCHDIR}/data"
if [[ -f "${DATA_SRC}/dataset_dict.json" ]]; then
  cp -r "${DATA_SRC}" "${DATA_DST}"
else
  echo "no local HF save at ${DATA_SRC}; train.py will download to ${DATA_DST}" >&2
fi
cd "${REPO}"
export PATH="${PBS_O_HOME:-$HOME}/.local/bin:$PATH"
nvidia-smi -L || true

uv run --frozen python src/train.py --model "${MODEL}" --data "${DATA_DST}" \
    --dataset roneneldan/TinyStories --val-split validation \
    --out "${RESULTS}" --workers 4 \
    --amp --batch-size 128 --lr 3e-4 --epochs 20 \
    --seq-len 256 --d-model 256 --heads 4 --layers 8 ${EXTRA:-} \
    2>&1 | tee "${RESULTS}/train.log"
