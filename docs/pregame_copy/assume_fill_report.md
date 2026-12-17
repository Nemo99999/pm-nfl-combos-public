# Idle-window MM follow — assume-fill proxy

## Idea

Find market makers profitable when **every NFL combo leg is idle** (pre-kickoff **or** confident halftime), then assume we fill the same size at their exact YES price **P** and settle.


## Universe

- All-NFL combo RFQs, requester YES, resolved.

- **Idle rule:** for every NFL leg, trade time is before that game’s kickoff **or** inside that game’s confident HT window. In-play non-HT legs disqualify the whole combo.

- RFQs: 13957 (all-pregame=13876, any-HT=81); maker fills: 23105; unique makers: 229.


## Wallet selection (train W1–3 only)

- Screened (any idle-window fill in train): 102

- Filters: (MM-ish: ≥10 fills & ≥2 weeks, or ≥8 fills) AND ≥5 fills AND ROI > 0; rank by PnL; top 15.

- Selected: **15**

| Wallet | Train fills | Train PnL | Train capital | Train ROI |
|--------|-------------|-----------|---------------|-----------|
| `0xee88371850…` | 306 | $+121794.1 | $741117.4 | +16.4% |
| `0x1109da0415…` | 238 | $+101586.1 | $367400.1 | +27.7% |
| `0x231699490d…` | 265 | $+12878.4 | $341239.0 | +3.8% |
| `0xc30341f6cd…` | 221 | $+11928.9 | $67580.3 | +17.7% |
| `0x7a0da16a12…` | 940 | $+11083.2 | $88644.8 | +12.5% |
| `0x696e42b701…` | 155 | $+10803.3 | $29292.9 | +36.9% |
| `0x2f29f29314…` | 162 | $+10726.8 | $82443.1 | +13.0% |
| `0x1eb93479b3…` | 531 | $+8983.9 | $104179.4 | +8.6% |
| `0x583582716c…` | 300 | $+8030.0 | $50261.2 | +16.0% |
| `0xfd103be7f6…` | 179 | $+7715.5 | $67653.7 | +11.4% |
| `0x26cf4a41eb…` | 92 | $+6202.4 | $42308.7 | +14.7% |
| `0xbeef3f30b4…` | 135 | $+6099.6 | $25720.2 | +23.7% |
| `0xd1ed12197b…` | 257 | $+5864.9 | $54408.5 | +10.8% |
| `0x07db5765be…` | 158 | $+4953.3 | $94383.2 | +5.2% |
| `0x80f9ecd8fa…` | 111 | $+3292.3 | $22880.6 | +14.4% |

## Assume-fill results

- **train**: n=4050, makers=15, PnL=$+331942.6, capital=$2179512.9, ROI=+15.2% CI[+6.2%, +21.7%], avg/signal=$+81.96
- **test**: n=4481, makers=14, PnL=$+133449.1, capital=$2301580.7, ROI=+5.8% CI[+1.3%, +10.1%], avg/signal=$+29.78
- **all**: n=8531, makers=15, PnL=$+465391.7, capital=$4481093.6, ROI=+10.4% CI[+5.3%, +15.1%], avg/signal=$+54.55

## Interpretation

- This answers whether idle-window profitable-MM prices look good if you always got the same fill (optimistic on fill rate; honest on settlement).

- Train selects wallets; test (W4–8) uses the frozen list with the same rule.

- We still lack resting quotes / unfilled RFQs.

