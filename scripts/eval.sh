#!/bin/bash
# Evaluate one checkpoint, or several, on any machine. Run from anywhere:
#   scripts/eval.sh run --task both --language en \
#       --checkpoints ar=checkpoints/ar,block=checkpoints/block,set=checkpoints/set \
#       --out eval/en
#   scripts/eval.sh summarize eval/en
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}src"
exec uv run --frozen python -m eval "$@"
