#!/bin/bash
# Evaluate only the LeCarnet set checkpoint, with a decode window and parallel keep.
# AR and block are not run. Results go to eval/fr_set_w<N>_p<M>, not eval/fr.
# Submit from the repo root on the cluster:
#   qsub -v WINDOW=8,PARALLEL=4,CHECKPOINT=checkpoints_lecarnet/set scripts/pbs_eval_lecarnet_set.sh
#   qsub -v WINDOW=1,PARALLEL=1,CHECKPOINT=checkpoints_lecarnet/set,EXTRA="--n 64" scripts/pbs_eval_lecarnet_set.sh
#PBS -N dlm_eval_fr_set
#PBS -q gpu
#PBS -l walltime=04:00:00
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_80:gpu_mem=40gb:mem=16gb:scratch_local=20gb
#PBS -m ae

set -eo pipefail
: "${WINDOW:?set WINDOW (qsub -v WINDOW=8,PARALLEL=4,CHECKPOINT=checkpoints_lecarnet/set)}"
: "${PARALLEL:?set PARALLEL (qsub -v WINDOW=8,PARALLEL=4,CHECKPOINT=checkpoints_lecarnet/set)}"
: "${CHECKPOINT:?set CHECKPOINT (qsub -v WINDOW=8,PARALLEL=4,CHECKPOINT=checkpoints_lecarnet/set)}"
REPO=${PBS_O_WORKDIR}
OUT=${REPO}/eval/fr_set_w${WINDOW}_p${PARALLEL}
DATASET=MaxLSB/LeCarnet
NAME=${DATASET##*/}
DATA_SRC="${REPO}/dataset/${NAME}"
DATA_DST="${SCRATCHDIR}/dataset/${NAME}"
CHECKPOINT=${REPO}/${CHECKPOINT}

save_dataset() {
  if [[ ! -f "${DATA_SRC}/dataset_dict.json" && -f "${DATA_DST}/dataset_dict.json" ]]; then
    mkdir -p "${REPO}/dataset"
    cp -r "${DATA_DST}" "${DATA_SRC}"
  fi
}
trap 'save_dataset; clean_scratch 2>/dev/null || rm -rf "${SCRATCHDIR:?}"/*' EXIT

mkdir -p "${OUT}" "${SCRATCHDIR}/dataset"
if [[ ! -f "${CHECKPOINT}/model.pt" || ! -f "${CHECKPOINT}/config.json" ]]; then
  echo "missing checkpoint ${CHECKPOINT} (model.pt and config.json)" >&2
  exit 1
fi
if [[ -f "${DATA_SRC}/dataset_dict.json" ]]; then
  cp -r "${DATA_SRC}" "${DATA_DST}"
else
  echo "no local HF save at ${DATA_SRC}; eval will download to dataset/${NAME}" >&2
fi

# cwd is scratch, so load_hf_dataset reads dataset/<name> from the scratch copy
cd "${SCRATCHDIR}"
export PATH="${PBS_O_HOME:-$HOME}/.local/bin:$PATH"
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi -L || true

uv run --project "${REPO}" --frozen python -m eval run \
    --task both --language fr \
    --dataset "${DATASET}" --val-split validation --n 1024 \
    --tokens 128 --prompt-tokens 32 --span-frac 0.2 \
    --temperature 1.0 --window "${WINDOW}" --parallel "${PARALLEL}" --seed 0 --batch-size 8 \
    --scorer lightonai/pagnol-large --mauve-model camembert-base \
    --model set --checkpoint "${CHECKPOINT}" \
    --out "${OUT}" ${EXTRA:-} \
    2>&1 | tee "${OUT}/eval.log"
uv run --project "${REPO}" --frozen python -m eval summarize "${OUT}" \
    2>&1 | tee -a "${OUT}/eval.log"
