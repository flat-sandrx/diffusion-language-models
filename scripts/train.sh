#!/bin/bash
# Train on local machine. Run from anywhere:
#   scripts/train.sh --model ar --data data/tinystories --out checkpoints/ar
#   scripts/train.sh --model ar --dataset roneneldan/TinyStories --out checkpoints/ar
#   scripts/train.sh --model ar --stream-dataset --dataset BUT-FIT/BUT-LCC \
#       --val-split test --workers 0 --out checkpoints/cz-ar
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}src"
exec uv run --frozen python -m train "$@"
