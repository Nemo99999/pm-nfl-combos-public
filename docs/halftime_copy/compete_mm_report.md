# Halftime compete-as-market-maker proxy

This is **not** the chase-after-fill copy test. Here we simulate **posting a quote** on observed HT RFQs and filling only when that quote would have beaten part of the observed maker stack (shadow-maker rule A). Unfilled RFQs remain invisible.

- HT RFQs: 351
- Imitate-top-MM additive spread (train median): 0.0237
- Caps: $50/RFQ, $100/game

## Chosen results (val / test)

```
shape: (6, 12)
┌─────────────┬───────┬─────────────┬──────┬───┬───────────┬───────────┬─────────────┬─────────────┐
│ variant     ┆ split ┆ chosen_on_t ┆ rfqs ┆ … ┆ roi_ci_lo ┆ roi_ci_hi ┆ winners_cur ┆ pnl_per_won │
│ ---         ┆ ---   ┆ rain        ┆ ---  ┆   ┆ ---       ┆ ---       ┆ se_per_shar ┆ _share      │
│ str         ┆ str   ┆ ---         ┆ i64  ┆   ┆ f64       ┆ f64       ┆ e           ┆ ---         │
│             ┆       ┆ str         ┆      ┆   ┆           ┆           ┆ ---         ┆ f64         │
│             ┆       ┆             ┆      ┆   ┆           ┆           ┆ f64         ┆             │
╞═════════════╪═══════╪═════════════╪══════╪═══╪═══════════╪═══════════╪═════════════╪═════════════╡
│ fv_spread_a ┆ val   ┆ additive=0. ┆ 92   ┆ … ┆ -0.184532 ┆ 0.335982  ┆ 0.008968    ┆ -0.033001   │
│ ll_ht       ┆       ┆ 005         ┆      ┆   ┆           ┆           ┆             ┆             │
│ fv_spread_a ┆ test  ┆ additive=0. ┆ 141  ┆ … ┆ -0.171159 ┆ 0.123744  ┆ -0.103418   ┆ 0.022109    │
│ ll_ht       ┆       ┆ 005         ┆      ┆   ┆           ┆           ┆             ┆             │
│ fv_spread_w ┆ val   ┆ additive=0  ┆ 62   ┆ … ┆ -0.276455 ┆ 0.260582  ┆ 0.095617    ┆ -0.100095   │
│ hen_top_mm_ ┆       ┆             ┆      ┆   ┆           ┆           ┆             ┆             │
│ present     ┆       ┆             ┆      ┆   ┆           ┆           ┆             ┆             │
│ fv_spread_w ┆ test  ┆ additive=0  ┆ 107  ┆ … ┆ -0.139834 ┆ 0.14637   ┆ -0.176586   ┆ 0.04268     │
│ hen_top_mm_ ┆       ┆             ┆      ┆   ┆           ┆           ┆             ┆             │
│ present     ┆       ┆             ┆      ┆   ┆           ┆           ┆             ┆             │
│ imitate_top ┆ val   ┆ additive=0. ┆ 92   ┆ … ┆ -0.449227 ┆ 0.295893  ┆ 0.10738     ┆ -0.112721   │
│ _mm         ┆       ┆ 0236925     ┆      ┆   ┆           ┆           ┆             ┆             │
│ imitate_top ┆ test  ┆ additive=0. ┆ 141  ┆ … ┆ -0.134121 ┆ 0.711121  ┆ -0.340524   ┆ 0.277909    │
│ _mm         ┆       ┆ 0236925     ┆      ┆   ┆           ┆           ┆             ┆             │
└─────────────┴───────┴─────────────┴──────┴───┴───────────┴───────────┴─────────────┴─────────────┘
```

## Interpretation
- Positive ROI here means: *if* we had quoted into these filled HT RFQs at the tested price and displaced worse makers, settlement PnL after caps looks good.
- It does **not** prove we would win the RFQ against unseen better quotes, nor that requesters would still request the same size.
- Compare to chase-copy: that strategy acts *after* the fill; this one acts *as* a maker.

