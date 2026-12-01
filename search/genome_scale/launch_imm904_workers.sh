#!/usr/bin/env bash
# Launch N MATLAB workers (one tmux window each) for the genome-scale search-cost sweep.
#
# Usage (from the repository root):
#   bash search/genome_scale/launch_imm904_workers.sh [N_WORKERS] [GEM] [RUN_NAME]
#
# Defaults: N_WORKERS=16, GEM=iMM904, RUN_NAME=leaveout.
#
# Required environment (see search/README.md):
#   GDEL_MINRN_DIR      gDel-minRN code directory (contains <GEM>.mat)
#   COBRA_TOOLBOX_DIR   COBRA Toolbox directory (or have it on the MATLAB path)
# Optional:
#   HGPRGDEL_RUNS_ROOT  runs root (default: <repository>/runs)
#   MATLAB_BIN          MATLAB executable (default: matlab)
#
# Requires tmux and a MATLAB with the Optimization Toolbox. Results and logs are written to
# <runs>/<GEM>/<RUN_NAME>/assessment/search_cost/genome_scale/.
set -euo pipefail

N_WORKERS="${1:-16}"
CBM="${2:-iMM904}"
RUN_NAME="${3:-leaveout}"
MATLAB_BIN="${MATLAB_BIN:-matlab}"

HERE="$(cd "$(dirname "$0")" && pwd)"          # search/genome_scale
SEARCH_DIR="$(dirname "$HERE")"                  # search
REPO_ROOT="$(dirname "$SEARCH_DIR")"
RUNS_ROOT="${HGPRGDEL_RUNS_ROOT:-$REPO_ROOT/runs}"
OUT="$RUNS_ROOT/$CBM/$RUN_NAME/assessment/search_cost/genome_scale"

: "${GDEL_MINRN_DIR:?GDEL_MINRN_DIR must point to the gDel-minRN code directory}"
command -v tmux >/dev/null || { echo "tmux not found" >&2; exit 1; }
command -v "$MATLAB_BIN" >/dev/null || { echo "MATLAB executable not found: $MATLAB_BIN" >&2; exit 1; }

# initCobraToolbox parses git output with English regular expressions.
export LC_MESSAGES=C LANGUAGE=C

SESSION="gdel-search-${CBM}"
mkdir -p "$OUT/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
echo "[launch] gem=$CBM run=$RUN_NAME workers=$N_WORKERS stamp=$STAMP out=$OUT"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "[launch] tmux session $SESSION already exists; refusing to start a second copy." >&2
  tmux ls
  exit 1
fi

worker_cmd() {
  local w="$1" ww
  ww=$(printf "%02d" "$w")
  printf '%s' "\"$MATLAB_BIN\" -batch \"addpath('$SEARCH_DIR'); addpath('$HERE'); run_search_cost_imm904_worker($w,$N_WORKERS,'$CBM','$RUN_NAME')\" > \"$OUT/logs/worker_${ww}_${STAMP}.out\" 2>&1"
}

tmux new-session -d -s "$SESSION" -n "w01" "$(worker_cmd 1)"
for w in $(seq 2 "$N_WORKERS"); do
  tmux new-window -t "$SESSION" -n "w$(printf "%02d" "$w")" "$(worker_cmd "$w")"
done

echo "$STAMP" > "$OUT/LAUNCH_STAMP.txt"
echo "$N_WORKERS" > "$OUT/N_WORKERS.txt"
echo "[launch] started tmux session $SESSION with $N_WORKERS windows"
tmux list-windows -t "$SESSION"
