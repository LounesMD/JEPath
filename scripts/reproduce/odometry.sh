#!/usr/bin/env bash
# Table "Accuracy of the ego-motion head" of the paper: the JEPath row, the position error after h
# chained predicted motions (h = 1, 2, 4, 6, 8, 10) over the real frames of 1,000 PADoom test clips,
# from the last of 4 context frames.
#
#   PADOOM=/data/PADoom bash scripts/reproduce/odometry.sh
#
# PADOOM is the PADoom dataset folder (its perspective_test/ is read). eval_odometry.py prints the
# row (visual_odometry, FDE@h) and writes results/odometry/jepath_pdoom/ under the current folder.
# The other rows of the table (action only, two-frame visual odometry, absolute pose) are not part
# of this release.
#
# Optional environment variable: LIMIT=<n> evaluates the first n clips only.
#
# Cost: about 2 minutes on one H100 (measured: 97 s for the 1,000 clips).
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
: "${PADOOM:?set PADOOM to the PADoom dataset folder}"
limit=()
if [ -n "${LIMIT:-}" ]; then limit=(--limit "$LIMIT"); fi

python "$repo/eval_odometry.py" --checkpoint "$repo/checkpoints/jepath_pdoom.pt" --dataset pdoom \
  "dataset.root=$PADOOM" "${limit[@]}" --out results/odometry/jepath_pdoom
