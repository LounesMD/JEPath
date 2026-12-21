#!/usr/bin/env bash
# Blind-JEPath: JEPath planning on the Hard pairs of the seen PADoom maps with every frame it is
# shown replaced by an all-black frame (the weights are unchanged, the true pose is still read at
# each replan). It measures how much of JEPath's success comes from vision. The current version of
# the paper prints no Blind-JEPath number.
#
#   bash scripts/reproduce/black_frames.sh
#
# For every pair set and seed, eval_planning.py writes results/blind_jepath/pdoom/<set>/seed<seed>/
# under the current folder (a rerun resumes it); then scripts/score.py prints the cells and writes
# them to results/scores/black_frames/.
#
# Optional environment variables, to run a slice:
#   CHECKPOINTS  folder holding the .pt files (default: checkpoints/ of the repository), e.g.
#             the retrained models of AGENTS.md
#   SETS      pair sets (default: seen_hard)
#   SEEDS     planner seeds (default: 42 43 44)
#   MAPS      maps, e.g. MAP001
#   PAIR_IDX  one pair of each map (with a single map in MAPS)
# A slice is scored with --allow-missing.
#
# Cost, estimated from the measured time per plan on one H100 (13.2 s), 6 plans per pair, 490
# pairs, 3 seeds: about 32 GPU-hours.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
ckpts=${CHECKPOINTS:-$repo/checkpoints}  # folder of the .pt files
SETS=${SETS:-seen_hard}
SEEDS=${SEEDS:-"42 43 44"}
slice=()  # passed last: --maps takes a list
if [ -n "${MAPS:-}" ]; then slice+=(--maps $MAPS); fi
if [ -n "${PAIR_IDX:-}" ]; then slice+=(--pair-idx "$PAIR_IDX"); fi
partial=()
if [ ${#slice[@]} -gt 0 ]; then partial=(--allow-missing); fi

runs=()
for set in $SETS; do
  for seed in $SEEDS; do
    python "$repo/eval_planning.py" --checkpoint "$ckpts/jepath_pdoom.pt" \
      --benchmark padoom --pairs "$set" --seed "$seed" options.black_frames=true "${slice[@]}"
    runs+=("results/blind_jepath/pdoom/$set/seed$seed")
  done
done
python "$repo/scripts/score.py" "${runs[@]}" "${partial[@]}" --out results/scores/black_frames
