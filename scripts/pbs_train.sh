#!/bin/bash
# Train one model on TinyStories as a PBS job. Submit from the repo root on the cluster:
#   qsub -v MODEL=ar    scripts/pbs_train.sh
#   qsub -v MODEL=block scripts/pbs_train.sh
#   qsub -v MODEL=set   scripts/pbs_train.sh
# Extra train.py flags can go in EXTRA, e.g. -v MODEL=ar,EXTRA="--epochs 5".
#PBS -N dlm_train
#PBS -q gpu
#PBS -l walltime=6:00:00
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_89:mem=16gb:scratch_local=20gb
#PBS -m ae

set -eo pipefail
: "${MODEL:?set MODEL=ar|block|set (qsub -v MODEL=...)}"
REPO=${PBS_O_WORKDIR}
RESULTS=${REPO}/checkpoints/${MODEL}

# always copy results out of scratch, even if the job is killed at the walltime
trap 'mkdir -p "${RESULTS}"; cp -r "${SCRATCHDIR}/out/." "${RESULTS}/" || true; clean_scratch 2>/dev/null || rm -rf "${SCRATCHDIR:?}"/*' EXIT

# the environment lives in the shared home (built once with `uv sync`); data is copied to fast scratch
mkdir -p "${SCRATCHDIR}/out"
cp -r "${REPO}/data/tinystories" "${SCRATCHDIR}/data"
cd "${REPO}"
export PATH="${PBS_O_HOME:-$HOME}/.local/bin:$PATH"
nvidia-smi -L || true

uv run --frozen python src/train.py --model "${MODEL}" --data "${SCRATCHDIR}/data" \
    --out "${SCRATCHDIR}/out" --workers 4 \
    --amp --batch-size 64 --lr 3e-4 --epochs 90 --steps-per-epoch 500 \
    --d-model 640 --heads 10 --layers 10 ${EXTRA:-}
