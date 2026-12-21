#!/usr/bin/env bash
# Table "Noise on the pose" of the paper: SR and SPL of JEPath on the Hard pairs of the seen PADoom
# maps when Gaussian noise is added to the true pose it reads at each replan. Noise levels: standard
# deviation of the position (world units) and of the heading (degrees).
#
#   bash scripts/reproduce/pose_noise.sh
#
# For every level and seed, eval_planning.py writes results/jepath_pose_noise_<position>_<heading>/
# pdoom/seen_hard/seed<seed>/ under the current folder (a rerun resumes it); the noise-free row is
# results/jepath/pdoom/seen_hard/, shared with planning.sh run in the same folder. Then
# scripts/score.py prints the four rows and writes them to results/scores/pose_noise/.
#
# Optional environment variables, to run a slice:
#   CHECKPOINTS  folder holding the .pt files (default: checkpoints/ of the repository), e.g.
#             the retrained models of AGENTS.md
#   SEEDS     planner seeds (default: 42 43 44)
#   MAPS      maps of the seen set, e.g. MAP001
#   PAIR_IDX  one pair of each map (with a single map in MAPS)
# A slice is scored with --allow-missing.
#
# Cost, estimated from the measured time per plan on one H100 (13.3 s), 6 plans per pair, 490
# pairs, 3 seeds: about 33 GPU-hours per row.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
ckpts=${CHECKPOINTS:-$repo/checkpoints}  # folder of the .pt files
SEEDS=${SEEDS:-"42 43 44"}
LEVELS="0:0 10:5 25:10 50:20"  # position std : heading std
slice=()  # passed last: --maps takes a list
if [ -n "${MAPS:-}" ]; then slice+=(--maps $MAPS); fi
if [ -n "${PAIR_IDX:-}" ]; then slice+=(--pair-idx "$PAIR_IDX"); fi
partial=()
if [ ${#slice[@]} -gt 0 ]; then partial=(--allow-missing); fi

runs=()
for level in $LEVELS; do
  position=${level%:*}
  heading=${level#*:}
  row=jepath_pose_noise_${position}_$heading
  noise=(name=$row options.pose_noise.position=$position options.pose_noise.yaw=$heading)
  if [ "$level" = 0:0 ]; then
    row=jepath
    noise=()
  fi
  for seed in $SEEDS; do
    python "$repo/eval_planning.py" --checkpoint "$ckpts/jepath_pdoom.pt" \
      --benchmark padoom --pairs seen_hard --seed "$seed" "${noise[@]}" "${slice[@]}"
    runs+=("results/$row/pdoom/seen_hard/seed$seed")
  done
done
python "$repo/scripts/score.py" "${runs[@]}" "${partial[@]}" --out results/scores/pose_noise
