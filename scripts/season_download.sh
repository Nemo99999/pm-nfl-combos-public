#!/usr/bin/env bash
# Download raw chain shards week by week (Wed..Tue UTC, newest first) and archive each
# finished week to the repo's raw-data branch. Idempotent: finished and archived days are
# skipped, interrupted days resume from their checkpoint. Safe to re-run after a restart.
# Usage: scripts/season_download.sh [LAST_TUESDAY] [FIRST_DAY]
set -euo pipefail
cd "$(dirname "$0")/.."
LAST=${1:-2026-10-27}
FIRST=${2:-2026-09-01}
PY=.venv/bin/python
echo $$ > logs/season_download.pid
end=$LAST
while [[ "$end" > "$FIRST" || "$end" == "$FIRST" ]]; do
  start=$(date -u -d "$end -6 days" +%F)
  [[ "$start" < "$FIRST" ]] && start=$FIRST
  days=$($PY -c "from datetime import date,timedelta as t;a,b=date.fromisoformat('$start'),date.fromisoformat('$end');print(' '.join((b-t(i)).isoformat() for i in range((b-a).days+1)))")
  echo "$(date -u +%FT%TZ) week $start..$end"
  $PY -m src.ingest.chain download $days
  if $PY -m src.ingest.raw_release exists "$start" "$end"; then
    echo "$start..$end already archived"
  else
    $PY -m src.ingest.raw_release upload "$start" "$end"
  fi
  end=$(date -u -d "$start -1 day" +%F)
done
echo "$(date -u +%FT%TZ) season download complete"
rm -f logs/season_download.pid
