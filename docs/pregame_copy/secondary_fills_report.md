# Idle-window secondary copy fills (evidence-based)

## Rule

1. Train-selected idle-window MM fills at YES price **P** → signal.

2. Find the **first later filled RFQ** on the same combo (still idle).

3. Shadow-maker rule A: if any maker in that stack has worse YES than P, we take those shares at P (capped by later RFQ size).

4. No later print → unfilled (not counted as a secondary fill).


## Coverage vs assume-fill

Assume-fill treats every signal as filled. Secondary fills only count tape evidence.

- **train**: signals=4,050, later print=1,634 (40.3%), would fill=810 (20.0% of signals), shares=576,707, PnL=$+122,938.5, capital=$395,615.6, ROI=+31.1%
- **test**: signals=4,481, later print=1,220 (27.2%), would fill=597 (13.3% of signals), shares=301,256, PnL=$+49,235.7, capital=$217,822.6, ROI=+22.6%
- **all**: signals=8,531, later print=2,854 (33.5%), would fill=1,407 (16.5% of signals), shares=877,963, PnL=$+172,174.2, capital=$613,438.3, ROI=+28.1%

## Volume on fills that clear the shadow test

| Split | Fills | Shares | Maker capital |

|-------|------:|-------:|--------------:|

| train | 740 | 486,067 | $332,871 |
| test | 573 | 290,224 | $208,322 |
| all | 1,313 | 776,290 | $541,194 |

## PnL by delay (signal → first later print), filled only


### all

| Delay | n | PnL | Capital | ROI | % of PnL |
|-------|--:|----:|--------:|----:|---------:|
| <1 min | 251 | $+6,755.7 | $29,837.8 | +22.6% | 4.5% |
| 1–5 min | 96 | $+22,797.6 | $121,401.0 | +18.8% | 15.3% |
| 5–15 min | 160 | $+15,378.9 | $75,406.0 | +20.4% | 10.3% |
| 15 min–1 h | 196 | $+37,332.1 | $99,961.1 | +37.3% | 25.0% |
| 1–6 h | 325 | $+16,718.3 | $104,018.2 | +16.1% | 11.2% |
| 6–24 h | 190 | $+45,580.3 | $95,415.0 | +47.8% | 30.6% |
| >24 h | 95 | $+4,484.6 | $15,154.8 | +29.6% | 3.0% |

### test

| Delay | n | PnL | Capital | ROI | % of PnL |
|-------|--:|----:|--------:|----:|---------:|
| <1 min | 58 | $+2,199.6 | $9,942.5 | +22.1% | 4.6% |
| 1–5 min | 37 | $+11,885.9 | $51,093.6 | +23.3% | 24.6% |
| 5–15 min | 54 | $+1,367.3 | $13,352.9 | +10.2% | 2.8% |
| 15 min–1 h | 73 | $-573.0 | $20,294.4 | -2.8% | -1.2% |
| 1–6 h | 180 | $+11,966.6 | $69,150.6 | +17.3% | 24.8% |
| 6–24 h | 108 | $+16,806.1 | $33,697.9 | +49.9% | 34.8% |
| >24 h | 63 | $+4,627.7 | $10,790.6 | +42.9% | 9.6% |

## Interpretation

- Only ~1 in 6 assume-fill signals show a competitive later fill on tape.

- Among signals with a later print, ~half would fill at the copied P.

- Secondary-fill delays are often tens of minutes to hours (not seconds).

- Still missing: resting quotes and unfilled RFQs.

