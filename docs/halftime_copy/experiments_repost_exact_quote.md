# Halftime repost-exact-quote experiments

## Experiment 1 — Repost exact quote when the same combo prints again

### Example of what the strategy does

Suppose this is in the data:

**1:03pm (signal)**  
Combo C RFQ settles. Maker `0xSMART` sells YES at 40¢ (inferred from their fill).  
We know: wallet, price, size, time, combo id, later settlement win/lose.

**1:08pm (later print on same combo C)**  
Another RFQ on C settles. Other makers fill at e.g. 38¢ and 39¢.  
We know that later stack’s fill prices/sizes.

**What we simulated**  
“If at 1:08 we had offered the old 40¢, would we have beaten anyone in that later stack?”  
→ Usually no, because 38–39¢ already beat 40¢.

### Idea tested

Successful MM fills at price **P** on combo **C** in HT → later in HT, offer the same **P** on C.

### Sample size

- 151 successful-MM HT fills (signals)
- Only 11 had another fill on the same combo later in that HT
- So ~93% of signals were untestable in this dataset

### Outcomes on those 11

| Split | N | Would fill at P | PnL | ROI |
|-------|---|-----------------|-----|-----|
| Validation | 5 | 2/5 | −$1.7 | −0.5% |
| Test | 4 | 1/4 | +$36 | +78% (one trade) |
| All | 11 | 3/11 (27%) | +$35 | +8% (noise) |

### What usually happened

Most of the time, by the next HT print on that combo, the market was already tighter than P, so copying their exact quote would not have gotten filled.

### Verdict

Not enough repeat same-combo HT trades to validate the strategy. On the tiny sample we can see, it does not look reliably profitable.

---

## Experiment 2 — Remove the check that the quote was filled again

Assume every signal fills at exact **P** for the signal size (optimistic; no later same-combo RFQ required). Train = W1–3 (wallet pick only); test = W4–8 (same rule).

| Split | Weeks | Signals | PnL | Capital | ROI | Avg PnL / signal | ROI 95% CI |
|-------|-------|---------|-----|---------|-----|------------------|------------|
| Train | 1–3 | 63 | +$2,388 | $11,198 | +21.3% | +$37.90 | [+12.7%, +65.7%] |
| Test | 4–8 | 88 | +$1,981 | $20,381 | +9.7% | +$22.51 | [−4.4%, +26.3%] |
| All | 1–8 | 151 | +$4,369 | $31,578 | +13.8% | +$28.93 | [+6.1%, +26.1%] |

Test ROI CI crosses zero — not cleanly distinguishable from noise under this optimistic fill assumption.

---

## Data sources used

1. **Polygon combo fills (`combo_fills`)**  
   Each maker fill gives: maker wallet; side/outcome → YES sell price (maker buys NO at 60¢ ⇒ sells YES at 40¢); shares, usd, fill price; `tx_hash`, time (`block_time`); link to the settlement / combo.

2. **Combo settlements / trades (`combo_trades`)**  
   `combo_condition_id` (Combo C); requester bought YES; `yes_settlement` (0 or 1 when resolved) → PnL if we had filled; shares on the later RFQ (max we could take); NFL / same-game flags, leg count.

3. **Halftime windows (nflverse PBP)**  
   Per game: HT start / HT end; keep only fills with `block_time` inside HT (for ≥1 leg’s game).

4. **Wallet stats (from earlier HT fills)**  
   Who counts as “successful MM” on train weeks (e.g. multi-game maker with positive HT ROI).

## What we did not have in that test

- `0xSMART` posting 40¢ before 1:03  
- Anyone posting 40¢ at 1:05 and waiting  
- Quotes that never filled  
- RFQs with no trade  

(Focus later: resting / unfilled quote capture.)
