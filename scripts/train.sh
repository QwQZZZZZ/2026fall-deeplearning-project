#!/usr/bin/env bash
# Train Geodesic-HOF on a single GPU (paper setting: batch size 1).
#
# Usage:
#   DATA_ROOT=/data/ShapeNet META=/data/ShapeNet/geohof_meta/manifest ./scripts/train.sh
#   CONFIG=configs/hof_ablation.yaml RUN_DIR=runs/hof ./scripts/train.sh
#   ./scripts/train.sh train.epochs=1 "data.synthetic.num_objects=4"
#
# Run it inside tmux/nohup on the server:
#   tmux new -s geohof 'DATA_ROOT=/data/ShapeNet ./scripts/train.sh'
#   nohup env DATA_ROOT=/data/ShapeNet ./scripts/train.sh > train.out 2>&1 &
set -euo pipefail

CONFIG="${CONFIG:-configs/paper.yaml}"
DATA_ROOT="${DATA_ROOT:-data/ShapeNet}"
META="${META:-${DATA_ROOT}/geohof_meta/manifest}"
RUN_DIR="${RUN_DIR:-runs/geohof}"

mkdir -p "${RUN_DIR}"

echo "config    : ${CONFIG}"
echo "data root : ${DATA_ROOT}"
echo "manifests : ${META}"
echo "run dir   : ${RUN_DIR}"

python -m geohof.train \
  --config "${CONFIG}" \
  --run-dir "${RUN_DIR}" \
  "data.root=${DATA_ROOT}" \
  "data.manifest_dir=${META}" \
  "$@"
