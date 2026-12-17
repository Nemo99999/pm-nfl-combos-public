# Halftime market-maker copy research report

## Executive answer

This study uses an **executed-trade proxy** (observe maker fill → simulate same economic side after delay/slippage). Combo RFQ quotes are unavailable; same-price copy is optimistic only.

**Live deployment: not recommended.** Frozen test ROI=+5.7%; conservative delay/slip ROI=-4.2%; $10 fixed bankroll ROI=+3.8%. Results are not robust enough under conservative execution.

## Data and halftime coverage

**Universe note:** same-game all-NFL HT fills are too sparse for a filter grid (32 fills). Working analyses use **research_ht**: all-NFL maker fills where ≥1 leg's game is in a confident HT window (565 fills). Same-game remains the plan's primary definition and is reported as a sensitivity.

- Confident HT intervals: 121 / 272 REG games
- Median HT length: 868s
- Research HT maker fills (all-NFL, any-leg): 565
- Primary same-game HT maker fills: 32
- HT bucket counts (research):

  - final_5m: 201
  - first_2m: 70
  - first_5m: 119
  - middle: 175

## Are there identifiable MMs with profitable HT trades?

MM candidates (multi-game, multi-week HT maker activity — combo makers are often structurally one-sided sellers of YES): see `wallet_mm_candidates.csv`. Top HT wallets by settlement PnL:

- `0xbeef3f30…` fills=46 ht_pnl=2004.266606 roi_ht=0.2276227503400348
- `0x07db5765…` fills=29 ht_pnl=1796.844961 roi_ht=0.20524157917627622
- `0x120640a1…` fills=37 ht_pnl=621.7554059999994 roi_ht=0.03501538072691092
- `0x1eb93479…` fills=4 ht_pnl=404.93578900000045 roi_ht=0.06022300146942506
- `0x0d2d845a…` fills=57 ht_pnl=329.67376850000016 roi_ht=0.042061230170585114
- `0x80f9ecd8…` fills=6 ht_pnl=292.01709300000005 roi_ht=0.5146185469063008
- `0x6189043b…` fills=12 ht_pnl=220.0799745 roi_ht=0.20039747589187945
- `0xaa3ccfe8…` fills=9 ht_pnl=211.73297600000012 roi_ht=0.03512113877344106
- `0xee4afdd6…` fills=6 ht_pnl=177.46712299999996 roi_ht=0.14379135922024877
- `0x893575c7…` fills=4 ht_pnl=170.90165000000002 roi_ht=0.2770984445581645

## Wallet-selection horse race (validation)

- highest_roi: trades=31 ROI=-19.6%
- highest_ht_roi: trades=31 ROI=-19.6%
- highest_pnl: trades=53 ROI=-22.1%
- risk_adjusted: trades=53 ROI=-22.1%
- composite: trades=53 ROI=-22.1%
- best_recent: trades=41 ROI=-24.6%

## Adverse selection

Markouts use product of leg mids after fill (not combo quotes).

- maker: settle/share=0.0291, m1=6.2565, m5=5.8890, m15=4.7255
- taker_opposite: settle/share=-0.0291, m1=-6.2565, m5=-5.8890, m15=-4.7255

## How fast does the copy edge disappear?

See `delay_sensitivity.csv` / `.png`. Optimistic maker_px @0s vs delayed mid+slip:

- delay=0s mode=conservative_slip: ROI=-0.9% n=561
- delay=1s mode=conservative_slip: ROI=-4.2% n=559
- delay=2s mode=conservative_slip: ROI=-4.2% n=559
- delay=5s mode=conservative_slip: ROI=-4.2% n=559
- delay=10s mode=conservative_slip: ROI=-4.2% n=559
- delay=30s mode=conservative_slip: ROI=-4.2% n=559
- delay=60s mode=conservative_slip: ROI=-4.2% n=559
- delay=0s mode=maker_px: ROI=+3.3% n=561
- delay=0s mode=mid_after_delay: ROI=+3.3% n=561
- delay=1s mode=mid_after_delay: ROI=-0.5% n=559
- delay=2s mode=mid_after_delay: ROI=-0.5% n=559
- delay=5s mode=mid_after_delay: ROI=-0.5% n=559
- delay=10s mode=mid_after_delay: ROI=-0.5% n=559
- delay=30s mode=mid_after_delay: ROI=-0.5% n=559
- delay=60s mode=mid_after_delay: ROI=-0.5% n=559
- delay=0s mode=moderate_slip: ROI=+1.8% n=561
- delay=1s mode=moderate_slip: ROI=-1.8% n=559
- delay=2s mode=moderate_slip: ROI=-1.8% n=559
- delay=5s mode=moderate_slip: ROI=-1.8% n=559
- delay=10s mode=moderate_slip: ROI=-1.8% n=559
- delay=30s mode=moderate_slip: ROI=-1.8% n=559
- delay=60s mode=moderate_slip: ROI=-1.8% n=559

## Frozen policy (selected on validation)

```json
{
  "delay": 5,
  "mode": "moderate_slip",
  "cfg": {
    "name": "G_final_5m_eNone_n8",
    "mm_only": true,
    "min_hist_ht": 8,
    "min_score_ht": 0.0,
    "ht_bucket": "final_5m",
    "min_edge": null,
    "max_legs": 5,
    "min_usd": 5
  },
  "val_roi": -0.0007679636547442747
}
```

Test ROI under frozen policy: +5.7% (n=33, CI [-5.4%, +31.1%])


## Strategy variants on test (A–G)

- D_large_trades: ROI=+9.3% CI[+4.0%,+11.7%] n=91
- G_frozen_best: ROI=+5.7% CI[-5.4%,+31.1%] n=33
- B_profitable_mm: ROI=+5.7% CI[+0.3%,+18.5%] n=164
- C_ht_specific: ROI=+5.5% CI[+0.2%,+21.3%] n=153
- A_all_ht: ROI=+3.8% CI[-4.1%,+16.0%] n=268
- E_multi_agree: ROI=+2.0% CI[-12.5%,+8.7%] n=101
- F_fv_confirm: ROI=-7.8% CI[-101.4%,+179.6%] n=3

## Independent model confirmation

Independence FV (product of lagged leg mids) is the confirmation signal. Prop mid quality is poor (assumptions #20), so model confirmation may shrink trade count more than improve edge. Compare F_fv_confirm vs B_profitable_mm in variants.


## $500 bankroll (test, frozen policy, moderate slip @5s)

- fixed_5: end=$509 net=$9 ROI=+1.9% maxDD=2.9% taken=33 skipped=0
- fixed_10: end=$519 net=$19 ROI=+3.8% maxDD=5.6% taken=33 skipped=0
- fixed_15: end=$528 net=$28 ROI=+5.7% maxDD=8.2% taken=33 skipped=0
- pct_2: end=$518 net=$18 ROI=+3.6% maxDD=5.9% taken=33 skipped=0
- pct_5: end=$599 net=$99 ROI=+19.9% maxDD=14.4% taken=31 skipped=2
- frac_kelly: end=$500 net=$0 ROI=+0.0% maxDD=0.0% taken=3 skipped=30

Collateral vs max loss: stake is treated as collateral at risk; max loss per trade ≈ stake (binary prediction market). Caps: $50/combo, $100/game, $250 aggregate open, $100 daily loss.


## Direct answers

| Question | Answer |
|---|---|
| Identifiable profitable HT MMs? | Partially — leaderboard exists; OOS persistence limited (see horse race). |
| Predict which trades to copy? | Filters help on val; test +5.7%. |
| Edge decay with delay? | See delay table; conservative slip often removes optimistic edge. |
| Which wallets? | Top by shrunk HT ROI among MM candidates (`wallet_leaderboard_ht.csv`). |
| Which combos? | Prefer fewer legs, larger size, positive indep edge (frozen cfg). |
| Optimal HT interval? | Selected via grid: `final_5m`. |
| Min edge / size? | Frozen: edge none, usd>=5. |
| Model confirmation help? | No — F_fv_confirm underperforms B on test (independence FV filter mostly shrinks N; props mids are unreliable). |
| Profitable after realistic costs? | Conservative proxy: -4.2%. |
| Executable with $500? | Path ROI=+3.8%, maxDD=5.6%; fragile (val was non-positive). |
| Live deploy? | **No** — val selection fails, conservative slip ROI negative, no quote data. |

## Reproducibility

```bash
make setup && make fetch-raw

.venv/bin/python -m src.ingest.nflverse
make processed

.venv/bin/python -m src.ingest.leg_prices
.venv/bin/python -m src.features.combo_table

make halftime-copy
```

