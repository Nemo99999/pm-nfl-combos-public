#!/usr/bin/env bash
# One command for the edge test: data -> features -> models -> market prep -> comparison.
# Honours configs/edge_test.yaml: the market comparison runs only if the Step 0 mode decision
# (reports/market_inventory/mode_decision.json) turns at least one family on.
# Needs the raw nflverse data (python -m src.ingest.nflverse) and network access to Polymarket
# and archive/dl.pendulumflow.com. Usage: scripts/edge_test.sh [UNTIL=2026-10-29T00:00:00]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
UNTIL="${1:-2026-10-29T00:00:00}"

$PY -m src.ingest.nfl_markets
$PY -m src.ingest.mirror_books --until "$UNTIL"
$PY -m src.eval.market_inventory                     # Step 0: inventory + mode decision

$PY -m src.features.team_features                    # Step 1
$PY -m src.features.player_features
$PY -m pytest -q tests/test_feature_leakage.py tests/test_player_feature_leakage.py

$PY -m src.models.win_prob                           # Step 2
$PY -m src.models.totals
$PY -m src.models.props
$PY -m src.models.inplay_wp

GAME=$($PY -c "import json; print(json.load(open('reports/market_inventory/mode_decision.json'))['game_level_comparison'])")
PROPS=$($PY -c "import json; print(json.load(open('reports/market_inventory/mode_decision.json'))['props_mode'])")
echo "mode: game-level comparison=$GAME, props mode=$PROPS"
if [ "$GAME" = "off" ] && [ "$PROPS" = "B" ]; then
  echo "No market family meets the thresholds: models built and evaluated, market comparison skipped."
  exit 0
fi
$PY -m src.edge.market_prep                          # Step 3
$PY -m src.edge.compare                              # Step 4
$PY -m src.edge.plots
echo "edge test complete: reports/edge/, docs/edge_test_report.md"
