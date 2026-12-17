# Repost exact quote proxy (halftime)

## Strategy under test

1. Identify successful HT market makers (train).

2. When one fills at YES price **P** on combo **C** during HT → signal.

3. Rest / offer the **exact same** maker YES quote **P** on C.

4. Fill via shadow-maker rule A when a later stack is observed; maker fee = 0.


## Variants

- **Gated (original)**: only keep signals where the **same combo** has another filled RFQ later in that HT (second check that we get quoted again).

- **No second check — observed**: every signal; if a later same-combo RFQ exists, shadow-fill into that stack; otherwise count as **unfilled (PnL $0)**.

- **No second check — assume fill**: every signal assumes we fill `signal_shares` at exact P and settle (optimistic; no tape proof of a second quote).


## Coverage

- HT all-NFL YES RFQs: 352

- Signal fills (successful MMs): 151

- Signals with ≥1 later same-combo HT RFQ: 11 (7.3%)

- Total signal→later pairs: 18


## Results — gated (first later opportunity per signal)

- **first_later_opp_train**: n=2, filled=0 (0%), later_rfq=2, PnL=$+0.0, avg/signal=$+0.00, ROI=n/a CI[n/a], median delay=235s
- **first_later_opp_val**: n=5, filled=2 (40%), later_rfq=5, PnL=$-1.7, avg/signal=$-0.35, ROI=-0.5% CI[-100.0, +0.9], median delay=186s
- **first_later_opp_test**: n=4, filled=1 (25%), later_rfq=4, PnL=$+36.3, avg/signal=$+9.08, ROI=+77.9% CI[+0.0, +77.9], median delay=90s
- **first_later_opp_all**: n=11, filled=3 (27%), later_rfq=11, PnL=$+34.6, avg/signal=$+3.14, ROI=+8.2% CI[-100.0, +77.9], median delay=142s

## Results — no second check (observed fills only)

- **no_second_check_observed_train**: n=63, filled=0 (0%), later_rfq=2, PnL=$+0.0, avg/signal=$+0.00, ROI=n/a CI[n/a], median delay=235s
- **no_second_check_observed_val**: n=45, filled=2 (4%), later_rfq=5, PnL=$-1.7, avg/signal=$-0.04, ROI=-0.5% CI[-100.0, +0.9], median delay=186s
- **no_second_check_observed_test**: n=43, filled=1 (2%), later_rfq=4, PnL=$+36.3, avg/signal=$+0.84, ROI=+77.9% CI[+0.0, +77.9], median delay=90s
- **no_second_check_observed_all**: n=151, filled=3 (2%), later_rfq=11, PnL=$+34.6, avg/signal=$+0.23, ROI=+8.2% CI[-100.0, +77.9], median delay=142s

## Results — no second check (assume fill at P)

- **no_second_check_assume_fill_train**: n=63, filled=63 (100%), later_rfq=0, PnL=$+2387.8, avg/signal=$+37.90, ROI=+21.3% CI[+12.7, +65.1], median delay=n/a
- **no_second_check_assume_fill_val**: n=45, filled=45 (100%), later_rfq=0, PnL=$-363.5, avg/signal=$-8.08, ROI=-8.3% CI[-14.1, -6.0], median delay=n/a
- **no_second_check_assume_fill_test**: n=43, filled=43 (100%), later_rfq=0, PnL=$+2344.7, avg/signal=$+54.53, ROI=+14.7% CI[+8.2, +34.6], median delay=n/a
- **no_second_check_assume_fill_all**: n=151, filled=151 (100%), later_rfq=0, PnL=$+4369.0, avg/signal=$+28.93, ROI=+13.8% CI[+6.4, +26.2], median delay=n/a

## Delay buckets (gated first opp, all weeks)

- first_opp_delay_0_30s: n=2, fill_rate=0%, ROI=n/a, pnl=$+0.0
- first_opp_delay_30_120s: n=3, fill_rate=33%, ROI=+77.9% , pnl=$+36.3
- first_opp_delay_2_5m: n=4, fill_rate=50%, ROI=-0.5% , pnl=$-1.7
- first_opp_delay_5m_plus: n=2, fill_rate=0%, ROI=n/a, pnl=$+0.0

## Interpretation

- **Gated** overstates how often resting P gets a chance (only the rare re-quote cases).

- **No second check / observed** is the honest fill-tape view: most signals never show another HT RFQ on C, so observed fill rate collapses.

- **Assume fill** asks whether P itself was a good maker price if you somehow always got hit for the signal size; it is not evidence of fill probability.

- Do not deploy unless val and test are both clearly positive with usable sample size.

