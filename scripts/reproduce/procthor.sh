#!/usr/bin/env bash
# Table "ProcTHOR evaluation" of the paper: SR and SPL of DINO-WM_prop and JEPath on the 171 routes
# of the 50 ProcTHOR houses, with the goal at three quarters of the route (Medium) or at its end
# (Long), 120 actions per episode, one seed. The JEPA-WM_prop row needs a ProcTHOR checkpoint that
# is not released.
#
#   bash scripts/reproduce/procthor.sh
#
# Needs AI2-THOR, its Unity player and Xvfb (docs/PROCTHOR.md): every run is started under
# scripts/procthor_with_xvfb.sh. For every row, pair set and seed, eval_planning.py writes
# results/<row>/procthor/<set>/seed<seed>/ under the current folder (a rerun resumes it); then
# scripts/score.py prints the cells and writes them to results/scores/procthor/.
#
# AI2-THOR's software renderer gives frames that differ by one grey level from one engine start to
# the next, which changes some plans: a rerun does not repeat the paper's trajectories, and is
# compared with it on success rates (docs/PROCTHOR.md).
#
# Optional environment variables, to run a slice:
#   CHECKPOINTS  folder holding the .pt files (default: checkpoints/ of the repository), e.g.
#             the retrained models of AGENTS.md
#   ROWS      rows (default: dino_wm_prop jepath)
#   SETS      pair sets (default: medium_length long_horizon)
#   SEEDS     planner seeds (default: 42)
#   MAPS      houses, e.g. pth_train_03338
#   PAIR_IDX  one pair of each house (with a single house in MAPS)
# A slice is scored with --allow-missing.
#
# Cost, estimated from measured times per plan on one H100, the engine executing the plan's 10
# actions included (JEPath 17.7 to 24.7 s, DINO-WM_prop 9.6 s; the software renderer runs on the
# CPU, so it depends on the CPU load), 12 plans per pair, 171 pairs, 2 sets: about 28 GPU-hours
# for JEPath and 11 for DINO-WM_prop.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
ckpts=${CHECKPOINTS:-$repo/checkpoints}  # folder of the .pt files
ROWS=${ROWS:-"dino_wm_prop jepath"}
SETS=${SETS:-"medium_length long_horizon"}
SEEDS=${SEEDS:-42}
slice=()  # passed last: --maps takes a list
if [ -n "${MAPS:-}" ]; then slice+=(--maps $MAPS); fi
if [ -n "${PAIR_IDX:-}" ]; then slice+=(--pair-idx "$PAIR_IDX"); fi
partial=()
if [ ${#slice[@]} -gt 0 ]; then partial=(--allow-missing); fi

plan() {  # plan <row> <pair set> <seed>
  local ckpt=$ckpts args
  case $1 in
    jepath) args=(--checkpoint "$ckpt/jepath_procthor.pt") ;;
    dino_wm_prop) args=(--checkpoint "$ckpt/dino_wm_procthor.pt" --planning dino_wm_prop) ;;
    *) echo "unknown row: $1" >&2; exit 2 ;;
  esac
  "$repo/scripts/procthor_with_xvfb.sh" python "$repo/eval_planning.py" "${args[@]}" \
    --benchmark procthor --pairs "$2" --seed "$3" "${slice[@]}"
}

runs=()
for row in $ROWS; do
  for set in $SETS; do
    for seed in $SEEDS; do
      plan "$row" "$set" "$seed"
      runs+=("results/$row/procthor/$set/seed$seed")
    done
  done
done
python "$repo/scripts/score.py" "${runs[@]}" "${partial[@]}" --out results/scores/procthor
