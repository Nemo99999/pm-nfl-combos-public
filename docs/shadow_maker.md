# Shadow market maker

Status: **implemented** (`src/backtest/shadow_maker.py`, config `configs/shadow_maker.yaml`,
tests `tests/test_shadow_maker.py`). Team decisions (2026-10-29, Sunney): rule A with rule B as a
sensitivity; spread chosen by us; pregame requests only; run both without caps and with caps of
$500 capital at risk per request and $5,000 open per game.

## What one RFQ settlement looks like on-chain (verified on 2026-10-25, 17,336 settlements)
- The requester buys `S` YES shares (2 of 17,336 bought NO); market makers buy the NO side.
  Every settlement is a mint: requester USD + makers' USD = `S` exactly.
- 48% of settlements have 2+ maker fills, each from a different wallet, at different prices.
- Makers' shares sum to `S`, and the requester's price equals the share-weighted average of
  the makers' YES-equivalent prices `1 - q_i` (100% of settlements, to 1e-6).

So the RFQ system fills the requester from a **stack of quotes**, each covering part of the
size. We only see the part of the stack that filled: quotes priced worse than the last filled
one, and unfilled RFQs, are invisible.

## Proposed rule
Our quote on an observed RFQ: YES price `y = fair_value + spread` (we sell YES / buy NO at
`1 - y`) with size cap `Q` (from capital limits).

1. **Which maker fills we displace:** every maker fill whose YES-equivalent price `1 - q_i` is
   strictly worse for the requester than ours (`1 - q_i > y`), worst first.
2. **Our fill:** `min(Q, sum of displaced shares)` at price `y`. If no fill is worse than
   `y`, we fill nothing on that RFQ.
3. **Requester behaviour:** unchanged size `S` and still accepts. Reasonable because the blended
   price only improves for them, but it ignores that a better price could attract more size.
4. **P&L per share we fill:** `y - yes_settlement` (we hold NO bought at `1 - y`). No fee.
5. **Sensitivity:** (a) require improvement by >= 1 tick (0.001); (b) only displace whole fills;
   (c) haircut fills by a latency/last-look factor (e.g. we win 50% of the RFQs we qualify for).

## Winner's curse measurement
- **All-RFQ P&L:** P&L if we filled `min(Q, S)` on *every* observed RFQ at `y` (what our
  model "thinks" it earns).
- **Won-quote P&L:** P&L on the shares rule 1-2 says we would actually have filled.
- Winner's curse = gap between the two, per share and in total, by leg count / same-game.

## Known limits (also in `assumptions.md`)
- RFQs that filled with nobody, or that the requester declined, are unobserved: our volume is a
  lower bound, and P&L on those RFQs is unknown in sign.
- Competitors are assumed not to react to our presence.
- Quotes that lost to the filled stack are unobserved, so we cannot tell whether we would have
  been displaced by an unseen better quote. Rule 1 assumes the observed stack is the full set of
  quotes better than ours. That holds only if the RFQ fills best-price-first, which the
  docs describe ("returns the best quote") but we cannot verify from fills alone.

## Implementation choices
- **Fair value:** independence (product of leg mids >= 60 s before the trade). The
  correlation-aware fair value replaces it in Milestone II; same-game results until then are
  quoted with a fair value known to be too low for correlated legs.
- **Requests quoted:** all-NFL combos, requester buying YES (all but a handful), every leg
  pregame at trade time, every leg resolved (no survivorship).
- **Spread grid:** additive `fv + s`, s in {0, 0.25, 0.5, 1, 2, 3, 5} cents; per-leg
  `fv * (1 + m)^legs`, m in {0, 0.5, 1, 1.5, 2, 3, 5}%.
- **No lookahead in the spread choice:** the spread is picked on NFL weeks 1-4 (by P&L) and
  results are reported only on weeks 5-7. A combo's week is that of its latest leg.
- **Capital:** a won share ties up `1 - quote` (we buy NO). Exposure is held from the trade until
  the last leg's kickoff + 4 h (conservative). Peak open capital is reported overall and for the
  single worst game.
- **CIs:** 95% bootstrap of ROI on capital, resampling whole days.

## Results (test weeks 5-7, pregame, rule A)
| | Cross-game | Same-game |
|---|---|---|
| Spread chosen on weeks 1-4 | per-leg 1% | +2 cents |
| RFQs / won | 3,316 / 2,163 | 1,419 / 882 |
| Share of volume won | 84% | 54% |
| P&L | +$43,286 | +$11,321 |
| Capital deployed | $1,404,115 | $104,565 |
| ROI on capital (95% CI) | +3.1% (-2.5% .. +8.4%) | +10.8% (-4.6% .. +26.3%) |
| P&L per won share | 2.7 c | 7.7 c |
| P&L per share if we filled every RFQ | 4.5 c | 8.6 c |
| **Winner's curse** (gap) | **1.8 c/share** | 0.8 c/share |
| Worst week | -$26,805 (week 5) | +$311 |
| Peak open capital / in one game | $520,901 / $356,809 | $17,521 / $16,241 |

Sensitivity at the chosen spread:
| | Cross-game ROI (CI) | Same-game ROI (CI) |
|---|---|---|
| Rule B (beat the best quote, take all) | -1.0% (-6.2% .. +5.3%), curse 5.4 c | +9.1% (-12.9% .. +28.5%), curse 2.1 c |
| Rule A, must improve by 1 tick | +3.3% (-2.5% .. +9.4%) | +11.3% (-4.1% .. +27.4%) |

## How to read this
1. **No significant maker edge.** Every CI includes zero.
2. **The profit is mostly the season, not the quoting.** Shorting every pregame request at any
   spread in the grid (even 0) made money, because cross-game requests hit 15.8% vs 19.5%
   implied by independent leg prices (same cause as the requester losses in
   `docs/milestone1.md` #3). Weekly ROI ranges from -5% (week 5) to +16% (weeks 2-3).
3. **The winner's curse is real and larger under rule B:** the RFQs we win are worse than
   average by 1.8 c/share (rule A) and 5.4 c/share (rule B), because winning means our quote
   was the lowest, which is when our fair value is most likely too low.
4. **Same-game with an independence fair value is not a strategy:** same-game requests hit
   25.4% vs 23.1% independence (correlated legs), so the +2 c spread is doing the work. This
   is the case the correlation-aware pricer must fix.
5. **Unlimited size is a real risk:** without caps, peak capital at risk reached $521k, $357k
   of it on one game, because requesters stack the same favourites.

## With caps: $500 per request, $5,000 open per game
Capital at risk = won shares x (1 - quote). Requests are processed in time order; a position
counts in full against every game it has a leg in until its last kickoff + 4 h. The spread is
re-chosen on weeks 1-4 with the caps applied (a capped strategy is a different strategy).

| Test weeks 5-7, rule A | Cross-game | Same-game |
|---|---|---|
| Spread chosen on weeks 1-4 | +2 cents (was per-leg 1%) | +2 cents (unchanged) |
| RFQs won | 291 | 768 |
| Share of volume won | 2.3% | 27.3% |
| P&L | -$2,029 | -$2,801 |
| Capital deployed | $32,885 | $53,250 |
| ROI on capital (95% CI) | -6.2% (-17.3% .. +10.0%) | -5.3% (-18.9% .. +7.4%) |
| Worst week | -$2,870 | -$1,307 |
| Peak open capital / in one game | $13,060 / $5,000 | $6,397 / $5,000 |

Rule B and the 1-tick requirement under caps: cross-game -1.3% / -7.8%, same-game -7.3% / -4.4%
(all CIs include zero).

What the caps show:
1. **The uncapped profit was concentrated in a few large positions.** For same-game at the same
   +2 c spread, uncapped +$11.3k becomes -$2.8k: the caps drop 114 won RFQs and trim 26, mostly
   large requests whose combos lost. Positions kept under the caps hit 32%, vs 21% for the
   uncapped book.
2. **Cross-game changes partly through the spread choice:** with caps, weeks 1-4 favour +2 c,
   which wins far fewer requests and also loses uncapped (-$17.3k on weeks 5-7).
3. **Risk falls by about 40x** (peak open capital $13k vs $521k cross-game) and the worst week
   from -$26.8k to -$2.9k.
4. **First-come-first-served allocation:** the per-game cap is filled by the earliest requests
   (capital-weighted ~31 h before kickoff for cross-game), so capacity is gone before the busy
   hours near kickoff. Reserving capacity by time to kickoff is an alternative policy.
5. **The winner's-curse column is not comparable under caps:** it compares all RFQs with the
   positions we hold, and with caps the held set is also selected by arrival time, not only by
   winning the auction.

**Bottom line:** with an independence fair value there is no maker edge, capped or uncapped.
Every CI includes zero; the uncapped profit came from a handful of large positions on combos
that lost.
