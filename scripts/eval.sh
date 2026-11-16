#!/usr/bin/env bash
# Evaluate a checkpoint on the ShapeNet test split (paper Tables 1-2).
#
# Usage:
#   DATA_ROOT=/data/ShapeNet META=/data/ShapeNet/geohof_meta/manifest \
#       CHECKPOINT=runs/geohof/last.pt ./scripts/eval.sh
#
# The full 8,751-object test set takes several hours per GPU because each object
# needs 100k predicted points + KD-tree metrics; use MAX_OBJECTS for a quick
# estimate and the full run for the final numbers.
set -euo pipefail

CONFIG="${CONFIG:-configs/paper.yaml}"
DATA_ROOT="${DATA_ROOT:-data/ShapeNet}"
META="${META:-${DATA_ROOT}/geohof_meta/manifest}"
CHECKPOINT="${CHECKPOINT:-runs/geohof/last.pt}"
SPLIT="${SPLIT:-test}"
MAX_OBJECTS="${MAX_OBJECTS:-}"
OUTPUT="${OUTPUT:-${CHECKPOINT%.pt}_${SPLIT}_metrics.json}"

ARGS=(
  --checkpoint "${CHECKPOINT}"
  --config "${CONFIG}"
  --split "${SPLIT}"
  --output "${OUTPUT}"
  "data.root=${DATA_ROOT}"
  "data.manifest_dir=${META}"
)

if [[ -n "${MAX_OBJECTS}" ]]; then
  ARGS+=(--max-objects "${MAX_OBJECTS}")
fi

python -m geohof.evaluate "${ARGS[@]}" "$@"
