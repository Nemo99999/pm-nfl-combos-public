#!/usr/bin/env bash
# Rebuild every processed table from data/raw and rerun all evaluations. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
steps=(
  "src.ingest.chain build" src.ingest.combo_legs src.ingest.leg_prices src.features.combo_table
  src.models.roles src.models.game_vars src.models.latent_corr src.pricing.legs src.pricing.copula
  "pytest -q" src.eval.baseline src.eval.plots src.eval.pricer_eval
  "src.backtest.shadow_maker shadow_maker shadow_maker_m2_indep shadow_maker_m2_copula"
)
for step in "${steps[@]}"; do
  echo "== $step"
  $PY -m $step
done
echo "rebuild complete"
