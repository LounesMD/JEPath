#!/usr/bin/env bash
# Table "Planning" of the paper: SR and SPL of every released model on the four PADoom pair sets
# (seen / unseen maps, Normal / Hard pairs), first-person view (PDoom).
#
#   bash scripts/reproduce/planning.sh
#
# For every pair set, row and seed, eval_planning.py writes results/<row>/pdoom/<set>/seed<seed>/
# under the current folder (a rerun resumes it); then scripts/score.py prints each pair set's
# cells and writes them to results/scores/planning/. The NWM and RAE-NWM rows are not run by
# default: the paper ran them with one planner seed. ROWS=nwm SEEDS=42 runs the released NWM;
# RAE-NWM is not released: retrained (AGENTS.md), it runs with ROWS=rae_nwm SEEDS=42 and
# rae_nwm_pdoom.pt in CHECKPOINTS.
#
# Optional environment variables, to run a slice:
#   CHECKPOINTS  folder holding the .pt files (default: checkpoints/ of the repository), e.g.
#             the retrained models of AGENTS.md
#   ROWS      rows (default: jepath jepa_wm dino_wm dino_wm_prop gciql blind_gciql gcbc; also
#             nwm, rae_nwm). blind_gciql reads blind_gciql_pdoom_s<seed>.pt, or when that file is
#             absent (a retrained GCIQL) gciql_pdoom_s<seed>.pt with options.black_frames=true
#   SETS      pair sets (default: seen_normal seen_hard unseen_normal unseen_hard)
#   SEEDS     planner seeds; for the policies, the training seeds of the checkpoints
#             (default: 42 43 44)
#   MAPS      maps, e.g. MAP001; they must belong to every set run (seen: MAP001-MAP050, unseen:
#             MAP051-MAP100)
#   PAIR_IDX  one pair of each map (with a single map in MAPS)
# A slice is scored with --allow-missing.
#
# Cost, estimated from measured times per plan on one H100 (JEPath and JEPA-WM_prop 13.3 s,
# DINO-WM 6.1 s, DINO-WM_prop 6.2 s), 6 plans per pair, 1,989 pairs, 3 seeds: about 130 GPU-hours
# for each of JEPath and JEPA-WM_prop, 60 for each DINO-WM row, 2 for the 36 policy runs (nine
# checkpoints x four pair sets).
# A world-model run reserves about 80 GB of GPU memory.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
ckpts=${CHECKPOINTS:-$repo/checkpoints}  # folder of the .pt files
ROWS=${ROWS:-"jepath jepa_wm dino_wm dino_wm_prop gciql blind_gciql gcbc"}
SETS=${SETS:-"seen_normal seen_hard unseen_normal unseen_hard"}
SEEDS=${SEEDS:-"42 43 44"}
slice=()  # passed last: --maps takes a list
if [ -n "${MAPS:-}" ]; then slice+=(--maps $MAPS); fi
if [ -n "${PAIR_IDX:-}" ]; then slice+=(--pair-idx "$PAIR_IDX"); fi
partial=()
if [ ${#slice[@]} -gt 0 ]; then partial=(--allow-missing); fi

plan() {  # plan <row> <pair set> <seed>
  local ckpt=$ckpts args
  case $1 in
    jepath) args=(--checkpoint "$ckpt/jepath_pdoom.pt" --seed "$3") ;;
    jepa_wm) args=(--checkpoint "$ckpt/jepa_wm_pdoom.pt" --seed "$3") ;;
    dino_wm) args=(--checkpoint "$ckpt/dino_wm_pdoom.pt" --seed "$3") ;;
    dino_wm_prop)
      args=(--checkpoint "$ckpt/dino_wm_pdoom.pt" --planning dino_wm_prop --seed "$3") ;;
    nwm | rae_nwm) args=(--checkpoint "$ckpt/$1_pdoom.pt" --seed "$3") ;;
    blind_gciql)
      if [ -e "$ckpt/blind_gciql_pdoom_s$3.pt" ]; then
        args=(--checkpoint "$ckpt/blind_gciql_pdoom_s$3.pt")
      else  # a retrained GCIQL run: the same network shown black frames
        args=(--checkpoint "$ckpt/gciql_pdoom_s$3.pt" options.black_frames=true)
      fi ;;
    gciql | gcbc) args=(--checkpoint "$ckpt/$1_pdoom_s$3.pt") ;;
    *) echo "unknown row: $1" >&2; exit 2 ;;
  esac
  python "$repo/eval_planning.py" "${args[@]}" --benchmark padoom --pairs "$2" "${slice[@]}"
}

for set in $SETS; do
  for row in $ROWS; do
    for seed in $SEEDS; do
      plan "$row" "$set" "$seed"
    done
  done
done

# The paper prints the sample standard deviation over the three runs of a cell, except for the
# unseen-Hard cells of DINO-WM, DINO-WM_prop and JEPA-WM_prop: population standard deviation.
for set in $SETS; do
  sample=()
  population=()
  for row in $ROWS; do
    for seed in $SEEDS; do
      case $set/$row in
        unseen_hard/dino_wm | unseen_hard/dino_wm_prop | unseen_hard/jepa_wm)
          population+=("results/$row/pdoom/$set/seed$seed") ;;
        *) sample+=("results/$row/pdoom/$set/seed$seed") ;;
      esac
    done
  done
  if [ ${#sample[@]} -gt 0 ]; then
    python "$repo/scripts/score.py" "${sample[@]}" "${partial[@]}" \
      --out "results/scores/planning/$set"
  fi
  if [ ${#population[@]} -gt 0 ]; then
    python "$repo/scripts/score.py" "${population[@]}" "${partial[@]}" --ddof 0 \
      --out "results/scores/planning/${set}_ddof0"
  fi
done
