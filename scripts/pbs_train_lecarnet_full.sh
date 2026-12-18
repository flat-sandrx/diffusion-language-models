#!/bin/bash
# Train one model on LeCarnet (mapped HF documents) as a PBS job.
# --dataset is the Hub id. The save lives at dataset/LeCarnet, copied to
# scratch for the run and written back to the repo when this job downloads it.
# Submit from the repo root on the cluster:
#   qsub -v MODEL=ar    scripts/pbs_train_lecarnet.sh
#   qsub -v MODEL=block scripts/pbs_train_lecarnet.sh
#   qsub -v MODEL=set   scripts/pbs_train_lecarnet.sh
# Extra train flags can go in EXTRA, e.g. -v MODEL=ar,EXTRA="--epochs 5".
#PBS -N dlm_lecarnet_full
#PBS -q gpu
#PBS -l walltime=24:00:00
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_89:gpu_mem=40gb:mem=16gb:scratch_local=20gb
#PBS -m ae

set -eo pipefail
: "${MODEL:?set MODEL=ar|block|set (qsub -v MODEL=...)}"
REPO=${PBS_O_WORKDIR}
RESULTS=${REPO}/checkpoints_lecarnet_full/${MODEL}
DATASET=MaxLSB/LeCarnet
NAME=${DATASET##*/}
DATA_SRC="${REPO}/dataset/${NAME}"
DATA_DST="${SCRATCHDIR}/dataset/${NAME}"

# keep a download made on scratch; then clean scratch. metrics/checkpoint/log stay under REPO
save_dataset() {
  if [[ ! -f "${DATA_SRC}/dataset_dict.json" && -f "${DATA_DST}/dataset_dict.json" ]]; then
    mkdir -p "${REPO}/dataset"
    cp -r "${DATA_DST}" "${DATA_SRC}"
  fi
}
trap 'save_dataset; clean_scratch 2>/dev/null || rm -rf "${SCRATCHDIR:?}"/*' EXIT

# the environment lives in the shared home (built once with `uv sync`); data is copied to fast scratch
mkdir -p "${RESULTS}" "${SCRATCHDIR}/dataset"
if [[ -f "${DATA_SRC}/dataset_dict.json" ]]; then
  cp -r "${DATA_SRC}" "${DATA_DST}"
else
  echo "no local HF save at ${DATA_SRC}; training will download to dataset/${NAME}" >&2
fi
cd "${SCRATCHDIR}"
export PATH="${PBS_O_HOME:-$HOME}/.local/bin:$PATH"
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi -L || true

# cwd is scratch, so the train module's dataset/<name> is the scratch copy
uv run --project "${REPO}" --frozen python -m train --model "${MODEL}" \
    --dataset "${DATASET}" --val-split validation \
    --out "${RESULTS}" --workers 4 \
    --amp --batch-size 32 --lr 3e-4 --epochs 20 \
    --tokenizer "lightonai/pagnol-small" \
    --seq-len 512 --d-model 256 --heads 4 --layers 8 ${EXTRA:-} \
    2>&1 | tee "${RESULTS}/train.log"
