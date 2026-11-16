#!/usr/bin/env bash
# Multi-GPU training with DDP.
#
# Each rank processes a disjoint shard of objects and all 24 views of its own
# objects.  Note that this changes the effective batch size to NPROC
# (gradients are averaged across ranks); the paper used a single GPU.  For a
# faithful comparison use NPROC=1; for a fast course-project run, more GPUs
# simply shorten wall-clock time.
#
# Usage:
#   DATA_ROOT=/data/ShapeNet META=/data/ShapeNet/geohof_meta/manifest \
#       NPROC=4 ./scripts/train_ddp.sh
set -euo pipefail

CONFIG="${CONFIG:-configs/paper.yaml}"
DATA_ROOT="${DATA_ROOT:-data/ShapeNet}"
META="${META:-${DATA_ROOT}/geohof_meta/manifest}"
RUN_DIR="${RUN_DIR:-runs/geohof}"
NPROC="${NPROC:-$(nvidia-smi -L | wc -l)}"

echo "launching ${NPROC} processes on config ${CONFIG}"

torchrun --standalone --nproc_per_node="${NPROC}" -m geohof.train \
  --config "${CONFIG}" \
  --run-dir "${RUN_DIR}" \
  "run.dist=ddp" \
  "data.root=${DATA_ROOT}" \
  "data.manifest_dir=${META}" \
  "$@"
