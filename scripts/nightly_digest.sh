#!/usr/bin/env bash
# Nightly Digest: collects the latest ML papers (arXiv + HF Daily Papers) and verified lab/blog RSS feeds,
# filters locally with BM25, triages and summarizes with <=3 model calls, and leaves a morning shortlist in
# ~/.ml_researcher/digest.sqlite, ~/.ml_researcher/digests/YYYY-MM-DD.md, and Residual's Researcher chat.
#
#   bash scripts/nightly_digest.sh
#   bash scripts/nightly_digest.sh --max-items 10
#   bash scripts/nightly_digest.sh --dry-run
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$HOME/venvs/researchAgent/bin/python}"
LOG_DIR="$HOME/.ml_researcher/logs"
LOG="$LOG_DIR/nightly-digest-$(date +%F).log"
KEEP_DAYS=30

mkdir -p "$LOG_DIR"
exec >>"$LOG" 2>&1
echo "=== $(date '+%F %T') nightly digest: $*"

# Only one nightly digest run at a time
exec 9>"$HOME/.ml_researcher/nightly_digest.lock"
if ! flock -n 9 || pgrep -f "python -m ml_researcher.digest" >/dev/null; then
    echo "another nightly digest run is active, skipping"
    exit 0
fi

cd "$PROJECT_DIR"
start=$SECONDS
if "$PYTHON" -m ml_researcher.digest run "$@"; then
    echo "=== finished in $(( SECONDS - start )) s"
else
    echo "=== FAILED (exit $?) after $(( SECONDS - start )) s"
fi

find "$LOG_DIR" -name 'nightly-digest-*.log' -mtime +"$KEEP_DAYS" -delete
