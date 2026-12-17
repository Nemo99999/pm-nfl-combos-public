# Milestone II (in progress): correlation-aware pricer

Started 2026-10-29. Team inputs that shaped this work are in `docs/decisions.md` (#10-#13).

## 1. What was built
| Piece | What it does | Code |
|---|---|---|
| Pregame player roles | QB1, RB1-2, WR1-3, TE1 per team per game, ranked by usage earlier in the season (last season breaks ties) | `src/models/roles.py` |
| Game variables | 62 per game: margin, total, 1H margin/total, team points/1H points/TDs, and each role player's yards, receptions, TDs, completions, attempts | `src/models/game_vars.py` |
| Latent correlations | Kendall tau -> Gaussian-copula rho over all 62 variables, 2018-2025 only, both team perspectives, repaired to a valid matrix (largest change 0.056) | `src/models/latent_corr.py` |
| Leg mapping | Each leg -> one variable + tail (e.g. "Colts ML" = home margin lower tail); 7,120 legs mapped, 129 unsupported types (quarter lines etc.) and 5 unmatched players priced as independent | `src/pricing/legs.py` |
| Copula pricer | Legs in different games independent; within a game, joint probability of the leg box under the correlation matrix; legs on the same variable combined exactly (min / interval / contradiction) | `src/pricing/copula.py` |
| Evaluation | Shrinkage lambda fitted on weeks 1-5, scored on weeks 6-7, vs market price and independence | `src/eval/pricer_eval.py` |

Tests: `tests/test_copula.py` (independence at lambda 0, analytic bivariate case, same-variable
min/interval/contradiction, unmapped legs), role lookahead test in `tests/test_no_lookahead.py`.

## 2. Key finding about the inputs: player-prop prices are unreliable
Per distinct leg at its first pregame use, game-line prices are calibrated (spreads 0.643
priced vs 0.634 won; totals 0.627 vs 0.608) but **player-prop "Over" legs are priced 0.37 and
win 60%** (1,527 legs). Prices for both sides sum to exactly 1 (book midpoints), and many props
sit at exactly 0.50, consistent with empty or very wide books. A copula cannot fix bad
marginals, so the pricer is calibrated and judged on **game-line legs only**; prop combos need
our own prop distributions (next step). This also biases the Milestone I independence values
for prop-containing combos downward.

## 3. Probability accuracy (pregame, settled; lambda chosen = 1.0 on weeks 1-5)
| Combos | Weeks | n | Market price | Independence | Copula |
|---|---|---|---|---|---|
| Same-game, game lines only | 1-5 (calibration) | 1,829 | 0.5267 | 0.5370 | **0.5123** |
| Same-game, game lines only | 6-7 (test) | 457 | 0.5219 | 0.5252 | **0.5170** |
| Same-game with player props | 6-7 (test) | 515 | **0.4536** | 0.5831 | 0.5594 |
| No two legs in one game | 6-7 (test) | 2,073 | 0.3234 | **0.3189** | 0.3189 |
Log loss (lower is better).

Copula minus market log loss, same-game game lines, day-bootstrap 95% CI:
- weeks 1-5: -0.0144 (-0.0237 .. -0.0055)
- **weeks 6-7: -0.0048 (-0.0141 .. +0.0022): better in direction, not significant out of sample**

Where it matters: "team wins + opponent covers" combos (360 trades): independence 0.274,
copula 0.111, market 0.149, realised 0.092. For the most common same-game pattern,
moneyline/spread + over/under, margin and total are uncorrelated, so copula = independence.

## 4. Shadow market maker with copula quotes (game-line combos, weeks 6-7)
| | Independence FV | Copula FV |
|---|---|---|
| Same-game, uncapped | +$18.2k, ROI +17.3% | +$19.0k, ROI +17.9% |
| Same-game, capped | +$0.7k, ROI +5.3% | +$0.6k, ROI +4.7% |
| Cross-game, uncapped | +$68.9k, ROI +8.1% | +$68.8k, ROI +8.1% |
The copula changes trading P&L very little because the most traded same-game game-line
combos have uncorrelated legs. The positive ROIs are the same season effect as in Milestone I
(popular favourites losing), over only two test weeks; they are not evidence of an edge.

## 5. Next steps
1. **Own prop distributions** (base models): player yards/receptions/TD distributions from
   nflverse history and pregame context, to replace unreliable prop prices.
2. **Win-probability and totals models** conditioned on game state (pregame first), for an
   independent check on the game-line marginals.
3. Extend the pricer to in-game requests once game state at trade time is wired in.
4. Re-evaluate as new weeks arrive (weekly task), which grows the out-of-sample test.
