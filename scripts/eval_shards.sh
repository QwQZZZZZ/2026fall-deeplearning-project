#!/usr/bin/env bash
# Evaluate the full test split with several shards (one process per GPU).
#
# A 100k-point evaluation takes ~10-20 s per object (KD-trees dominate), so the
# 8,751-object test set needs ~1-2 days in one process.  Sharding splits the
# object list and merges the metrics afterwards.
#
# Usage:
#   DATA_ROOT=/data/ShapeNet META=/data/ShapeNet/geohof_meta/manifest \
#       CHECKPOINT=runs/geohof/last.pt NUM_SHARDS=8 ./scripts/eval_shards.sh
set -euo pipefail

CONFIG="${CONFIG:-configs/paper.yaml}"
DATA_ROOT="${DATA_ROOT:-data/ShapeNet}"
META="${META:-${DATA_ROOT}/geohof_meta/manifest}"
CHECKPOINT="${CHECKPOINT:-runs/geohof/last.pt}"
SPLIT="${SPLIT:-test}"
NUM_SHARDS="${NUM_SHARDS:-4}"
OUT_DIR="${OUT_DIR:-$(dirname "${CHECKPOINT}")/eval_${SPLIT}}"
NUM_POINTS="${NUM_POINTS:-}"

NGPU="$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)"
if [[ "${NGPU}" -lt 1 ]]; then NGPU=1; fi
mkdir -p "${OUT_DIR}"

echo "checkpoint : ${CHECKPOINT}"
echo "split      : ${SPLIT} in ${NUM_SHARDS} shards on ${NGPU} GPU(s)"
echo "output     : ${OUT_DIR}"

extra=()
if [[ -n "${NUM_POINTS}" ]]; then
  extra+=("eval.num_points=${NUM_POINTS}")
fi

pids=()
for ((shard = 0; shard < NUM_SHARDS; shard++)); do
  gpu=$((shard % NGPU))
  echo "  launching shard ${shard} on GPU ${gpu}"
  CUDA_VISIBLE_DEVICES="${gpu}" python -m geohof.evaluate \
    --checkpoint "${CHECKPOINT}" \
    --config "${CONFIG}" \
    --split "${SPLIT}" \
    --shard "${shard}" \
    --num-shards "${NUM_SHARDS}" \
    --output "${OUT_DIR}/shard_${shard}.json" \
    "data.root=${DATA_ROOT}" \
    "data.manifest_dir=${META}" \
    "${extra[@]}" \
    "$@" &
  pids+=($!)
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then status=1; fi
done
if [[ "${status}" -ne 0 ]]; then
  echo "at least one shard failed" >&2
  exit 1
fi

python scripts/merge_metrics.py \
  --inputs "${OUT_DIR}"/shard_*.json \
  --output "${OUT_DIR}/merged.json"
