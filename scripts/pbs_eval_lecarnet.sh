#!/bin/bash
# Evaluate the LeCarnet checkpoints written by pbs_lecarnet.sh.
# Held-out stories come from dataset/LeCarnet, copied to scratch for the job.
# Submit from the repo root on the cluster:
#   qsub scripts/pbs_eval_lecarnet.sh
#   qsub -v BLOCK_SIZE=1 scripts/pbs_eval_lecarnet.sh
#   qsub -v EXTRA="--n 64" scripts/pbs_eval_lecarnet.sh
#PBS -N dlm_eval_fr
#PBS -q gpu
#PBS -l walltime=04:00:00
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_80:gpu_mem=40gb:mem=16gb:scratch_local=20gb
#PBS -m ae

set -eo pipefail
REPO=${PBS_O_WORKDIR}
OUT=${REPO}/eval/fr
# BLOCK_SIZE overrides only block diffusion decoding. Results land in eval/fr_bs<N>
# so the run at the trained block size stays in eval/fr.
if [[ -n "${BLOCK_SIZE:-}" ]]; then
  OUT=${OUT}_bs${BLOCK_SIZE}
fi
DATASET=MaxLSB/LeCarnet
NAME=${DATASET##*/}
DATA_SRC="${REPO}/dataset/${NAME}"
DATA_DST="${SCRATCHDIR}/dataset/${NAME}"
CHECKPOINTS="ar=${REPO}/checkpoints_lecarnet/ar,block=${REPO}/checkpoints_lecarnet/block,set=${REPO}/checkpoints_lecarnet/set"

save_dataset() {
  if [[ ! -f "${DATA_SRC}/dataset_dict.json" && -f "${DATA_DST}/dataset_dict.json" ]]; then
    mkdir -p "${REPO}/dataset"
    cp -r "${DATA_DST}" "${DATA_SRC}"
  fi
}
trap 'save_dataset; clean_scratch 2>/dev/null || rm -rf "${SCRATCHDIR:?}"/*' EXIT

mkdir -p "${OUT}" "${SCRATCHDIR}/dataset"
for part in ${CHECKPOINTS//,/ }; do
  path=${part#*=}
  if [[ ! -f "${path}/model.pt" || ! -f "${path}/config.json" ]]; then
    echo "missing checkpoint ${path} (model.pt and config.json)" >&2
    exit 1
  fi
done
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
    --temperature 1.0 --num-steps 10 ${BLOCK_SIZE:+--block-size "${BLOCK_SIZE}"} --seed 0 --batch-size 32 \
    --scorer lightonai/pagnol-large --mauve-model camembert-base \
    --checkpoints "${CHECKPOINTS}" \
    --out "${OUT}" ${EXTRA:-} \
    2>&1 | tee "${OUT}/eval.log"
uv run --project "${REPO}" --frozen python -m eval summarize "${OUT}" \
    2>&1 | tee -a "${OUT}/eval.log"
