#!/usr/bin/env bash
# Table "Planning time" of the paper: the time one plan takes (median over the plans of the 10 Hard
# pairs of MAP001, seed 42, the first plan excluded as GPU warm-up), and the time per executed
# action (one plan executes 10 actions). Rows: the released world models. The NWM, RAE-NWM and
# JEPath_small rows need weights that are not released.
#
#   bash scripts/reproduce/planning_time.sh
#
# Each row is timed in its own folder results/planning_time/<row>/, which must not exist yet (a
# resumed run would skip the pairs already done and time nothing). The times depend on the GPU and
# on what else runs on it.
#
# Optional environment variables:
#   CHECKPOINTS  folder holding the .pt files (default: checkpoints/ of the repository), e.g.
#             the retrained models of AGENTS.md
#   ROWS      rows (default: dino_wm dino_wm_prop ts jepa_wm jepath)
#   PAIR_IDX  one pair only (5 plans timed): a quick check
#
# Cost: about 1 GPU-hour on one H100 (measured times per plan: JEPath and JEPA-WM_prop 13.3 s,
# DINO-WM and DINO-WM_prop 6.1 s, TS 5.3 s).
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
ckpts=${CHECKPOINTS:-$repo/checkpoints}  # folder of the .pt files
ROWS=${ROWS:-"dino_wm dino_wm_prop ts jepa_wm jepath"}
one=()
if [ -n "${PAIR_IDX:-}" ]; then one=(--pair-idx "$PAIR_IDX"); fi

mkdir -p results/planning_time
for row in $ROWS; do
  out=results/planning_time/$row
  if [ -e "$out" ]; then
    echo "$out exists: remove it to time $row again" >&2
    exit 1
  fi
  ckpt=$ckpts
  case $row in
    jepath | jepa_wm | dino_wm) args=(--checkpoint "$ckpt/${row}_pdoom.pt") ;;
    dino_wm_prop) args=(--checkpoint "$ckpt/dino_wm_pdoom.pt" --planning dino_wm_prop) ;;
    ts) args=(--checkpoint "$ckpt/ts_pdoom.pt" engine.vizdoom.view_bob=0) ;;
    *) echo "unknown row: $row" >&2; exit 2 ;;
  esac
  python "$repo/eval_planning.py" "${args[@]}" --benchmark padoom --pairs seen_hard --seed 42 \
    --out "$out" --maps MAP001 "${one[@]}" 2>&1 | tee "$out.log"
done

echo
printf '%-14s %14s %16s\n' row "per plan (s)" "per action (s)"
for row in $ROWS; do
  seconds=$(sed -n 's/^median time per plan: \([0-9.]*\) s.*/\1/p' "results/planning_time/$row.log")
  printf '%-14s %14s %16s\n' "$row" "$seconds" "$(awk "BEGIN { printf \"%.2f\", $seconds / 10 }")"
done
