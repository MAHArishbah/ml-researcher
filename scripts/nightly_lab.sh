#!/usr/bin/env bash
# Nightly Architecture Lab: scouts 1-2 new ML architecture papers on arXiv (or picks 1 unseen classic backlog paper),
# implements each on a git branch off the chosen target baseline, runs fair CPU A/B training inside a zero-network
# bwrap sandbox, and saves the morning summary report locally + into Residual's Researcher chat.
#
#   bash scripts/nightly_lab.sh                                      # default: nanogpt_shakespeare, 2 papers
#   bash scripts/nightly_lab.sh --target tiny_vit_cifar --max-papers 1
#   bash scripts/nightly_lab.sh --target nanogpt_shakespeare --steps 200
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$HOME/venvs/researchAgent/bin/python}"
LOG_DIR="$HOME/.ml_researcher/logs"
LOG="$LOG_DIR/nightly-lab-$(date +%F).log"
KEEP_DAYS=30

mkdir -p "$LOG_DIR"
exec >>"$LOG" 2>&1
echo "=== $(date '+%F %T') nightly architecture lab: $*"

# Only one nightly lab run at a time
exec 9>"$HOME/.ml_researcher/nightly_lab.lock"
if ! flock -n 9 || pgrep -f "python -m ml_researcher.lab" >/dev/null; then
    echo "another nightly lab run is active, skipping"
    exit 0
fi

cd "$PROJECT_DIR"
start=$SECONDS
if "$PYTHON" -m ml_researcher.lab run "$@"; then
    echo "=== finished in $(( (SECONDS - start) / 60 )) min"
else
    echo "=== FAILED (exit $?) after $(( (SECONDS - start) / 60 )) min"
fi

find "$LOG_DIR" -name 'nightly-lab-*.log' -mtime +"$KEEP_DAYS" -delete
