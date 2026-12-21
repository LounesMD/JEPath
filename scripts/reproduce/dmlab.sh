#!/usr/bin/env bash
# Table "DMLab evaluation" of the paper: the JEPath row, SR and SPL on the Normal and Hard pairs of
# the 50 DeepMind Lab mazes. The other rows (TS, DINO-WM_prop, JEPA-WM_prop) need DeepMind Lab
# checkpoints that are not released.
#
#   bash scripts/reproduce/dmlab.sh
#
# Needs DeepMind Lab and `zip` on PATH (docs/DMLAB.md). The engine is started with LD_LIBRARY_PATH
# unset. For every pair set and seed, eval_planning.py writes results/jepath/dmlab/<set>/seed<seed>/
# under the current folder; then scripts/score.py prints the cells and writes them to
# results/scores/dmlab/.
#
# DeepMind Lab carries state from one episode to the next. The paper ran one process per maze and
# seed, a fresh engine and the maze's pairs in file order, which is what this script does (the
# mazes of a set and seed share one run directory): an interrupted maze that is resumed, or a
# PAIR_IDX past 0, gives other episodes than the paper's.
# Whether the paper's +- for this table is the sample or the population standard deviation is
# not recorded: score.py --ddof 0 gives the latter.
#
# Optional environment variables, to run a slice:
#   CHECKPOINTS  folder holding the .pt files (default: checkpoints/ of the repository), e.g.
#             the retrained models of AGENTS.md
#   SETS      pair sets (default: normal hard)
#   SEEDS     planner seeds (default: 42 43 44)
#   MAPS      mazes, e.g. dmu9x9_01 (default: every maze of the set)
#   PAIR_IDX  one pair of each maze
# A slice is scored with --allow-missing.
#
# Cost, estimated from the measured time per plan on one H100 (13.2 s), 6 plans per pair, 884
# pairs, 3 seeds: about 58 GPU-hours, plus the start of each of the 300 processes.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
ckpts=${CHECKPOINTS:-$repo/checkpoints}  # folder of the .pt files
SETS=${SETS:-"normal hard"}
SEEDS=${SEEDS:-"42 43 44"}
pair=()
if [ -n "${PAIR_IDX:-}" ]; then pair=(--pair-idx "$PAIR_IDX"); fi
partial=()
if [ -n "${MAPS:-}${PAIR_IDX:-}" ]; then partial=(--allow-missing); fi

runs=()
for set in $SETS; do
  mazes=${MAPS:-$(ls "$repo/benchmark/dmlab/pairs/$set" | sed -n 's/\.txt$//p')}
  for seed in $SEEDS; do
    for maze in $mazes; do
      env -u LD_LIBRARY_PATH python "$repo/eval_planning.py" \
        --checkpoint "$ckpts/jepath_dmlab.pt" --benchmark dmlab --pairs "$set" \
        --seed "$seed" "${pair[@]}" --maps "$maze"
    done
    runs+=("results/jepath/dmlab/$set/seed$seed")
  done
done
python "$repo/scripts/score.py" "${runs[@]}" "${partial[@]}" --out results/scores/dmlab
