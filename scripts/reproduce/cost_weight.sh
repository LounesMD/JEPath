#!/usr/bin/env bash
# Figure "Balancing planning costs" of the paper: SR and SPL of JEPath on the Hard pairs of the seen
# PADoom maps against the weight omega of its planning cost, (1 - omega) x image cost + omega x
# position cost, from the image cost alone (omega = 0) to the position cost alone (omega = 1, the
# JEPath row of the planning table).
#
#   bash scripts/reproduce/cost_weight.sh
#
# For every omega and seed, eval_planning.py writes results/jepath_omega_<omega>/pdoom/seen_hard/
# seed<seed>/ under the current folder (a rerun resumes it; omega = 1 is results/jepath/, shared
# with planning.sh run in the same folder); then scripts/score.py prints one row per omega and
# writes them to results/scores/cost_weight/. The image cost is the mean squared error between the
# imagined and the goal features, the position cost the distance in world units, as in the paper's
# runs.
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
# pairs, 3 seeds: about 33 GPU-hours per value of omega.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
ckpts=${CHECKPOINTS:-$repo/checkpoints}  # folder of the .pt files
SEEDS=${SEEDS:-"42 43 44"}
OMEGAS="0 0.0008 0.002 0.007 0.1 1"
slice=()  # passed last: --maps takes a list
if [ -n "${MAPS:-}" ]; then slice+=(--maps $MAPS); fi
if [ -n "${PAIR_IDX:-}" ]; then slice+=(--pair-idx "$PAIR_IDX"); fi
partial=()
if [ ${#slice[@]} -gt 0 ]; then partial=(--allow-missing); fi

runs=()
for omega in $OMEGAS; do
  row=jepath_omega_$omega
  image=$(awk "BEGIN { print 1 - $omega }")
  cost=(name=$row planning.cost.image=$image planning.cost.position=$omega)
  if [ "$omega" = 1 ]; then
    row=jepath
    cost=()
  fi
  for seed in $SEEDS; do
    python "$repo/eval_planning.py" --checkpoint "$ckpts/jepath_pdoom.pt" \
      --benchmark padoom --pairs seen_hard --seed "$seed" "${cost[@]}" "${slice[@]}"
    runs+=("results/$row/pdoom/seen_hard/seed$seed")
  done
done
python "$repo/scripts/score.py" "${runs[@]}" "${partial[@]}" --out results/scores/cost_weight
