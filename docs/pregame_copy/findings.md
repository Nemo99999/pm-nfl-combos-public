# Idle / pregame MM-follow — findings

## Universe

Every NFL combo leg at trade time must be either:

- **before kickoff**, or
- inside a **confident halftime** window

If any leg is in-play but not HT (Q1 / Q3 / Q4), the whole combo is dropped.

Coverage: ~13.9k RFQs, ~23k maker fills, 229 makers (almost all all-pregame; only ~81 RFQs involve any HT under this rule).

## Wallet selection

Train weeks **1–3** only: MM-ish activity, ≥5 fills, positive idle-window ROI; top 15 by PnL → **15 wallets** (102 screened). Test weeks **4–8** use that frozen list.

## Experiment A — Assume fill

When a selected MM fills at YES price **P**, assume we also fill the same size at **P** and settle (optimistic on fill rate).

| Split | Weeks | Signals | PnL | ROI | ROI 95% CI |
|-------|-------|---------|-----|-----|------------|
| Train | 1–3 | 4,050 | +$332k | +15.2% | [+6.6%, +21.9%] |
| Test | 4–8 | 4,481 | +$133k | +5.8% | [+1.4%, +10.2%] |
| All | 1–8 | 8,531 | +$465k | +10.4% | [+5.2%, +15.0%] |

Much larger sample than HT exact-repost. Test CI stays above zero under assume-fill.

## Experiment B — Evidence-based secondary fills

Only count a fill when the tape shows a **later same-combo** RFQ and shadow rule A says copied **P** would displace someone.

| Split | Signals | Later print | Would fill | Fill rate | Shares | Capital | ROI |
|-------|---------|-------------|------------|-----------|--------|---------|-----|
| Train | 4,050 | 40% | 810 | 20.0% | ~486k | ~$333k | ~+31%* |
| Test | 4,481 | 27% | 597 | 13.3% | ~290k | ~$208k | ~+23%* |
| All | 8,531 | 33% | 1,407 | **16.5%** | ~776k | ~$541k | ~+28%* |

\*ROI on capital actually deployed in shadow fills (first later opp).

So only ~**1 in 6** assume-fill signals have tape evidence of a secondary fill. Test secondary volume ≈ **290k shares / $208k capital** (~58k shares / ~$42k capital per week).

### Delay → PnL (test, filled only)

| Delay | n | PnL | ROI | Share of PnL |
|-------|--:|----:|----:|-------------:|
| <1 min | 58 | +$2.2k | +22% | 5% |
| 1–5 min | 37 | +$11.9k | +23% | 25% |
| 5–15 min | 54 | +$1.4k | +10% | 3% |
| 15 min–1 h | 73 | −$0.6k | −3% | −1% |
| 1–6 h | 180 | +$12.0k | +17% | 25% |
| 6–24 h | 108 | +$16.8k | +50% | 35% |
| >24 h | 63 | +$4.6k | +43% | 10% |

Median delay to first later print (filled) ≈ **44 minutes** overall; test filled median ≈ **2 hours**.

## Data we still lack

- Resting quotes / unfilled quotes  
- Empty RFQs  
- True queue latency between signal and our quote

## Code / reports

- `python -m src.research.pregame_copy.assume_fill`
- `python -m src.research.pregame_copy.secondary_fills`
- Details: `assume_fill_report.md`, `secondary_fills_report.md`
