#!/usr/bin/env bash
# Table "PADoom evaluation" of the paper: SR and SPL of DINO-WM, DINO-WM_prop, TS and JEPath on the
# Hard pairs of the seen maps, with the top-down view (ADoom) and the first-person view (PDoom).
# Each view has its own checkpoints.
#
#   bash scripts/reproduce/adoom_vs_pdoom.sh
#
# For every row, view and seed, eval_planning.py writes results/<row>/<view>/seen_hard/seed<seed>/
# under the current folder (a rerun resumes it, and the PDoom runs of JEPath, DINO-WM and
# DINO-WM_prop are shared with planning.sh run in the same folder); then scripts/score.py prints the
# cells and writes them to results/scores/adoom_vs_pdoom/.
#
# Optional environment variables, to run a slice:
#   CHECKPOINTS  folder holding the .pt files (default: checkpoints/ of the repository), e.g.
#             the retrained models of AGENTS.md
#   ROWS      rows (default: dino_wm dino_wm_prop ts jepath)
#   VIEWS     views (default: adoom pdoom)
#   SEEDS     planner seeds (default: 42 43 44)
#   MAPS      maps of the seen set, e.g. MAP001
#   PAIR_IDX  one pair of each map (with a single map in MAPS)
# A slice is scored with --allow-missing.
#
# Cost, estimated from measured times per plan on one H100 (JEPath 13.3 s, DINO-WM and
# DINO-WM_prop 6.1 s, TS 5.3 s), 6 plans per pair, 490 pairs, 3 seeds: about 33 GPU-hours per
# JEPath cell, 15 per DINO-WM cell, 13 per TS cell.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
ckpts=${CHECKPOINTS:-$repo/checkpoints}  # folder of the .pt files
ROWS=${ROWS:-"dino_wm dino_wm_prop ts jepath"}
VIEWS=${VIEWS:-"adoom pdoom"}
SEEDS=${SEEDS:-"42 43 44"}
slice=()  # passed last: --maps takes a list
if [ -n "${MAPS:-}" ]; then slice+=(--maps $MAPS); fi
if [ -n "${PAIR_IDX:-}" ]; then slice+=(--pair-idx "$PAIR_IDX"); fi
partial=()
if [ ${#slice[@]} -gt 0 ]; then partial=(--allow-missing); fi

plan() {  # plan <row> <view> <seed>
  local ckpt=$ckpts args
  case $1 in
    dino_wm_prop) args=(--checkpoint "$ckpt/dino_wm_$2.pt" --planning dino_wm_prop) ;;
    jepath | dino_wm | ts) args=(--checkpoint "$ckpt/$1_$2.pt") ;;
    *) echo "unknown row: $1" >&2; exit 2 ;;
  esac
  # The paper planned the PDoom TS cell without camera bob (the other cells: the default 0.25).
  if [ "$1/$2" = ts/pdoom ]; then args+=(engine.vizdoom.view_bob=0); fi
  python "$repo/eval_planning.py" --benchmark padoom --pairs seen_hard --seed "$3" "${args[@]}" \
    "${slice[@]}"
}

runs=()
for row in $ROWS; do
  for view in $VIEWS; do
    for seed in $SEEDS; do
      plan "$row" "$view" "$seed"
      runs+=("results/$row/$view/seen_hard/seed$seed")
    done
  done
done
python "$repo/scripts/score.py" "${runs[@]}" "${partial[@]}" --out results/scores/adoom_vs_pdoom
