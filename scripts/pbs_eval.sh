#!/bin/bash
# Evaluate one trained model (likelihood, generation, infilling, speed) as a PBS job.
# Submit from the repo root on the cluster; all three get the same GPU type (L40S, sm_89 / 46 GB):
#   qsub -v MODEL=ar    scripts/pbs_eval.sh
#   qsub -v MODEL=block scripts/pbs_eval.sh
#   qsub -v MODEL=set   scripts/pbs_eval.sh
# Optional: TASK=gen|infill|... to run one task ("all" by default), OUT=<dir> for results (default eval_results),
# e.g. qsub -v MODEL=ar,OUT=eval_results_t07,TASK=all,EXTRA="--temperature 0.7 --tasks gen infill" scripts/pbs_eval.sh
# Needs checkpoints_full/<model>, data/TinyStories_validation.parquet and an HF cache in hf_cache
# (gpt2 and gpt2-large) since jobs run offline. Extra evaluate.py flags can go in EXTRA.
# Then merge the three: uv run --frozen --extra eval python src/evaluate.py report --results eval_results
#PBS -N dlm_eval
#PBS -q gpu
#PBS -l walltime=8:00:00
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_89:gpu_mem=40gb:mem=32gb:scratch_local=10gb
#PBS -m ae

set -eo pipefail
: "${MODEL:?set MODEL=ar|block|set (qsub -v MODEL=...)}"
REPO=${PBS_O_WORKDIR}
trap 'clean_scratch 2>/dev/null || rm -rf "${SCRATCHDIR:?}"/*' EXIT

cd "${REPO}"
export PATH="${PBS_O_HOME:-$HOME}/.local/bin:$PATH"
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
export HF_HOME="${REPO}/hf_cache" HF_HUB_CACHE="${REPO}/hf_cache/hub" HF_HUB_OFFLINE=1
OUT=${OUT:-eval_results}
mkdir -p "${OUT}/${MODEL}"
nvidia-smi -L || true
{
  echo "host=$(hostname) REPO=${REPO} HF_HOME=${HF_HOME}"
  ls -d "${HF_HUB_CACHE}"/models--* 2>&1
  ls "${HF_HUB_CACHE}"/models--gpt2/snapshots/*/ 2>&1 | head -3
  env | grep -iE '^(hf_|hugging|transformers|xdg_cache)' || true
} 2>&1 | tee "${OUT}/${MODEL}/env.log"

uv run --frozen --extra eval python src/evaluate.py "${TASK:-all}" \
    --checkpoint "checkpoints_full/${MODEL}" --out "${OUT}/${MODEL}" \
    --stories data/TinyStories_validation.parquet --ext-lm gpt2-large \
    ${EXTRA:-} 2>&1 | tee "${OUT}/${MODEL}/eval.log"
