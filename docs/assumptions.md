# Assumptions log

Each entry: what we assume, why, and how it could be wrong.

## Data / decoding
1. **Token layout.** `token_id = condition_id(bytes31) << 8 | outcome_index`, outcome 0 = YES
   (all legs win), 1 = NO. Verified on-chain: the requester's token and the market maker's
   token share the condition and differ only in the last byte.
2. **Requester vs market maker.** Within one `OrdersMatched` settlement, the `OrderFilled` whose
   `taker` is the ExchangeV3 contract is the requester's aggregate fill; other fills are market
   makers. Same convention as Dune's `is_taker_side`.
3. **Fees** come from the on-chain `fee` field; they match `shares x 0.05 x p(1-p)` (5 dp).
4. **Raw receipts are trimmed** at download to logs from ExchangeV3 and CombinatorialModule
   (plus tx hash/block/from/to/status). Other logs (ERC-20/1155 transfers) are not stored.
5. **Leg -> market** via Data API `/v2/tokens`; NFL = `event_slug` starts with `nfl-`.

## RFQ observability (affects every maker result)
6. Only filled RFQs are observed. The fill price is the best competing quote the requester
   accepted. Not observed: losing quotes, declined RFQs, RFQs with no quote, last-look declines.
7. Shadow maker fill rule (rule A, implemented): we displace every maker fill whose YES-equivalent
   price is worse for the requester than our quote, at our price. Sensitivities: rule B (beat
   the best maker quote, take the whole request) and a 1-tick minimum improvement. See
   `docs/shadow_maker.md`.
8. Our win count is a lower bound (unobserved RFQs could have filled at our price). Results are
   reported as "conditional on a fill".
9. Competitors' quotes are assumed unchanged by our presence.

## Findings from the 2026-10-25 test day (affect the above)
10. **Builder fees.** Taker fees exceed the protocol formula only on builder-attributed orders
    (800 of 804 mismatches; 4 unexplained, no builder). The excess is a flat share of notional
    (mostly 1%, some 0.5% / 2%). We split `fee` into `protocol_fee` (formula) and
    `builder_fee` (remainder). Taker P&L uses the total fee actually paid; our own taker
    strategy assumes protocol fee only (we would trade without a builder).
11. **Multi-maker fills.** 48% of settlements are filled by 2+ market-maker wallets at different
    prices (median spread between maker prices 0.28c). The requester's price is a size-weighted
    blend. The shadow-maker fill rule (#7) must therefore compete against a quote stack, not one
    price; to be specified before Milestone I maker results.
12. **Same-game definition.** A game's markets span several Polymarket events (game lines,
    `-player-props`, `-first-td-scorer`, ...). Game key = `nfl-<a>-<b>-<yyyy-mm-dd>` slug prefix.

## Leg prices and the independence baseline
13. **Leg price = CLOB `prices-history` point = book midpoint** (confirmed 2026-10-29 against
    PendulumFlow order books, `data_sources.md` §3/§8; the original evidence follows). Not documented by
    Polymarket. Evidence: on test-day NFL legs only 16 of 292 points equal the last trade, and
    points sit on half-cents (0.575, 0.245) on 0.001-tick markets, as a midpoint of a 1c-wide
    book would. Polymarket's displayed price convention is mid unless spread > 10c (then last
    trade), so wide-book legs may carry last-trade prices.
14. **No lookahead on leg prices:** latest point with `ts <= block_time - 60 s` (a point's
    aggregation window is undocumented). Median age at trade time on the test day: 92 s.
15. **Price window** per game: kickoff - 7 days .. kickoff + 5 h. Legs traded earlier get no
    price and their combo gets no independence FV (6 of 4,578 NFL legs on the test day).
16. **Universe for Milestone I:** all-NFL combos only. Mixed combos (NFL + other sports) need
    non-NFL leg prices and are excluded for now. Trades whose condition has no legs on-chain
    (`getLegs` empty; 4 trades on the test day, 5-share trades at 0.99/0.01) are not combos and
    are excluded.
17. **Settlement:** combo YES pays the product of the selected outcomes' final prices (Data API
    `final_price`); decided as 0 as soon as any leg resolves against the combo.
18. **NFL weeks** come from nflverse via game id (Polymarket slug `nfl-<away>-<home>-<UTC date>`).

## Reading the P&L results (finding, weeks 6-7)
19. **Effective sample size is games, not trades.** Requesters concentrate on the same
    favourites: in weeks 6-7 the Patriots, Chiefs, 49ers, Rams, Vikings and Colts moneylines each
    appear in 480-640 combos. Four heavily used favourites lost (Rams 0.86, Colts 0.75, Texans
    0.80, Ravens 0.82), which alone explains most of the -52% requester ROI. Leg prices are not
    biased: across distinct legs, mean price 0.54 vs realised 0.60; the miscalibration only
    appears when legs are weighted by how often combos reuse them.
    Consequence: P&L confidence intervals must resample at least by game day (current), and
    conclusions about requester/maker edge need many weeks; per-trade bootstraps would be far too
    narrow.

## Milestone II: correlation pricer
20. **Player-prop leg prices are not reliable probabilities.** Per distinct leg at first pregame
    use, prop "Over" legs are priced 0.37 and win 60% (1,527 legs), while game lines are
    calibrated (spreads 0.643 vs 0.634). Both sides' prices sum to 1 and many props sit at 0.50,
    consistent with empty/wide books. Consequences: independence values (Milestone I) for
    prop-containing combos are biased low; the copula is calibrated and evaluated on game-line
    legs only; prop combos need our own prop distributions.
21. **Player roles** use roster membership (statuses ACT/INA) and usage from games before
    kickoff only; game-day inactive designations (published ~90 min before kickoff) are not used.
22. **Copula:** every leg is a threshold on one latent variable; the leg's own price places the
    threshold, so only the dependence comes from the model. Legs in different games are
    independent. Unsupported leg types are independent factors. Correlations come from 2018-2025.

## Edge test (single-market models vs Polymarket), Step 0
23. **Order-book source.** pmxt's archive ends 2026-08-10, so historical books come from the
    PendulumFlow v3 capture (third party). Trusted only after independent checks: trades vs
    Polygon, mids vs Polymarket price history, books vs our own live snapshots
    (`data_sources.md` §8). Their own audit is a floor (6 hours per corpus), not a guarantee.
24. **Decision-time book state.** Top of book at t = latest best_bid_ask / price_change / book
    event with venue time <= t - 30 s (`configs/edge_test.yaml`). Only the hour of t and the hour
    before are read; a token with no event in those two hours has no quote at t.
25. **Usable book** (mode thresholds only): both sides quoted and spread <= 10 cents at
    kickoff - 1 h. Reported alongside the counts so the cut-off can be judged.
26. **Fees:** per-market taker rate from Gamma `feeSchedule.rate`, verified on-chain; taker
    rebates (paid later, tiered) ignored, which is conservative for the taker.
27. **Prop voids:** none. Per Polymarket's market text an inactive player's Over/Yes loses, so a
    prop's model probability must be P(plays) x P(stat > line | plays).
