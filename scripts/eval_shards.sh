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

PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-auto}"
if ! [[ "${NUM_SHARDS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_SHARDS must be a positive integer" >&2
  exit 1
fi
NGPU="$("${PYTHON}" -c 'import torch; print(max(1, torch.cuda.device_count()))')"
# Respect device masks supplied by the server scheduler.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -ra GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=()
  for ((i=0; i<NGPU; i++)); do GPU_IDS+=("${i}"); done
fi
mkdir -p "${OUT_DIR}"

echo "checkpoint : ${CHECKPOINT}"
echo "split      : ${SPLIT} in ${NUM_SHARDS} shards on ${NGPU} GPU(s)"
echo "output     : ${OUT_DIR}"

extra=()
if [[ -n "${NUM_POINTS}" ]]; then
  extra+=("eval.num_points=${NUM_POINTS}")
fi

pids=()
outputs=()
for ((shard = 0; shard < NUM_SHARDS; shard++)); do
  gpu=$((shard % NGPU))
  echo "  launching shard ${shard} on GPU ${gpu}"
  outputs+=("${OUT_DIR}/shard_${shard}.json")
  CUDA_VISIBLE_DEVICES="${GPU_IDS[${gpu}]}" "${PYTHON}" -m geohof.evaluate \
    --device "${DEVICE}" \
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

"${PYTHON}" scripts/merge_metrics.py \
  --inputs "${outputs[@]}" \
  --output "${OUT_DIR}/merged.json"
