"""Copy-trading test on combo wallets: do weeks 1-5 winners keep winning in weeks 6-9?

Requesters: wallets with >= 10 trades and >= $500 staked in weeks 1-5, ranked there, scored in 6-9;
copying = $100 on each of their week 6-9 combos at their price plus the protocol fee (an upper
bound: a copier must request its own quote). Makers: per-fill P&L (makers pay no fee); copying a
maker = taking its side at its price, which in practice means quoting RFQs yourself. CIs resample
game days. Run: .venv/bin/python scripts/copy_trading_test.py
"""
import polars as pl, numpy as np
from src.eval.baseline import load_universe, pnl
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(200)
FORM, EVAL = [1,2,3,4,5], [6,7,8,9]
p = pnl(load_universe())
g = pl.read_parquet("data/processed/nfl_games.parquet").filter(pl.col("season")==2026, pl.col("game_type")=="REG").group_by("week").agg(pl.col("kickoff_utc").max().alias("last_ko"))
wk = g.with_columns((pl.col("last_ko")+pl.duration(hours=5)).alias("wk_end")).sort("wk_end").select("week","wk_end")
p = p.sort("block_time").join_asof(wk, left_on="block_time", right_on="wk_end", strategy="forward")
p = p.with_columns(pl.col("block_time").dt.date().alias("day"))

def boot(df, num, den, reps=2000, seed=1, by="day"):
    a = df.group_by(by).agg(pl.col(num).sum().alias("n"), pl.col(den).sum().alias("d"))
    n, d = a["n"].to_numpy(), a["d"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(n), (reps, len(n)))
    v = n[idx].sum(1)/d[idx].sum(1)
    return np.percentile(v, 2.5), np.percentile(v, 97.5)

# ---------- requesters
r = p.with_columns(pl.when(pl.col("week").is_in(FORM)).then(pl.lit("form")).when(pl.col("week").is_in(EVAL)).then(pl.lit("eval")).alias("period")).drop_nulls("period")
w = r.group_by("requester","period").agg(pl.len().alias("n"), pl.col("usd").sum().alias("stake"), pl.col("requester_pnl").sum().alias("pnl"))
form = w.filter(pl.col("period")=="form", pl.col("n")>=10, pl.col("stake")>=500).with_columns((pl.col("pnl")/pl.col("stake")).alias("roi_form"))
ev = w.filter(pl.col("period")=="eval").with_columns((pl.col("pnl")/pl.col("stake")).alias("roi_eval")).select("requester","roi_eval","n","stake")
both = form.join(ev, on="requester", suffix="_eval")
print(f"requester wallets qualifying in weeks 1-5: {form.height}; active again in 6-9: {both.height}")
print("rank correlation of ROI, weeks 1-5 vs 6-9:", round(both.select(pl.corr("roi_form","roi_eval",method="spearman")).item(),3))
both = both.with_columns(pl.col("roi_form").rank(descending=True).alias("rk"), pl.col("roi_form").qcut(5, labels=["q1_worst","q2","q3","q4","q5_best"]).alias("quint"))
print(both.group_by("quint").agg(pl.len().alias("wallets"), pl.col("roi_form").median().round(3).alias("median_roi_1_5"),
      (pl.col("roi_eval")*pl.col("stake_eval")).sum().truediv(pl.col("stake_eval").sum()).round(3).alias("pooled_roi_6_9"), pl.col("stake_eval").sum().round(0)).sort("quint"))
# copy strategy: $100 copies of every eval trade by the top-K formation wallets (by ROI and by P&L), at their price, protocol fee 0.05 p(1-p)/share
e = r.filter(pl.col("period")=="eval")
for label, sel in (("top 10 by ROI", form.sort("roi_form", descending=True).head(10)), ("top 25 by ROI", form.sort("roi_form", descending=True).head(25)),
                   ("top 10 by $ P&L", form.sort("pnl", descending=True).head(10)), ("top 25 by $ P&L", form.sort("pnl", descending=True).head(25)),
                   ("all qualifying wallets", form)):
    c = e.filter(pl.col("requester").is_in(sel["requester"].implode()))
    price = pl.when(pl.col("requester_outcome")==0).then(pl.col("yes_price")).otherwise(1-pl.col("yes_price"))
    pay = pl.when(pl.col("requester_outcome")==0).then(pl.col("yes_settlement")).otherwise(1-pl.col("yes_settlement"))
    c = c.with_columns(price.alias("px"), pay.alias("pay")).with_columns((100/pl.col("px")).alias("sh")).with_columns(
        (pl.col("sh")*pl.col("pay") - 100 - pl.col("sh")*0.05*pl.col("px")*(1-pl.col("px"))).alias("copy_pnl"), pl.lit(100.0).alias("copy_stake"))
    if c.height == 0:
        print(label, "no eval trades"); continue
    lo, hi = boot(c, "copy_pnl", "copy_stake")
    print(f"copy {label:24s}: {c.height:5d} trades, {c['requester'].n_unique():3d} wallets, ROI {c['copy_pnl'].sum()/c['copy_stake'].sum():+.1%} (95% CI {lo:+.1%} .. {hi:+.1%})")

# ---------- makers (per fill; makers pay no fee)
f = pl.read_parquet("data/processed/chain/combo_fills.parquet").filter(~pl.col("is_taker_side"))
f = f.join(r.select("tx_hash","settlement_idx","yes_settlement","week","period","day"), on=["tx_hash","settlement_idx"])
pay = pl.when(pl.col("outcome_index")==0).then(pl.col("yes_settlement")).otherwise(1-pl.col("yes_settlement"))
f = f.with_columns(pay.alias("pay")).with_columns(
    pl.when(pl.col("side")=="BUY").then(pl.col("shares")*pl.col("pay")-pl.col("usd")).otherwise(pl.col("usd")-pl.col("shares")*pl.col("pay")).alias("mpnl"),
    pl.when(pl.col("side")=="BUY").then(pl.col("usd")).otherwise(pl.col("shares")-pl.col("usd")).alias("risk"))
print("maker side values:", f["side"].unique().to_list())
m = f.group_by("maker","period").agg(pl.len().alias("n"), pl.col("risk").sum(), pl.col("mpnl").sum())
mf = m.filter(pl.col("period")=="form").with_columns((pl.col("mpnl")/pl.col("risk")).alias("roi_form"))
me = m.filter(pl.col("period")=="eval").with_columns((pl.col("mpnl")/pl.col("risk")).alias("roi_eval")).select("maker","roi_eval","mpnl","risk")
mb = mf.join(me, on="maker", suffix="_eval")
print(f"\nmaker wallets in weeks 1-5: {mf.height}; also in 6-9: {mb.height}; total maker P&L 1-5 ${mf['mpnl'].sum():,.0f}, 6-9 ${me['mpnl'].sum():,.0f}")
print(mb.sort("mpnl", descending=True).head(10).select("maker", pl.col("n"), pl.col("mpnl").round(0).alias("pnl_1_5"), pl.col("roi_form").round(3), pl.col("mpnl_eval").round(0).alias("pnl_6_9"), pl.col("roi_eval").round(3)))
print("maker ROI rank correlation 1-5 vs 6-9:", round(mb.select(pl.corr("roi_form","roi_eval",method="spearman")).item(),3))
# copy the top makers: take the same side as their fills in weeks 6-9 ($100 each, maker side pays no fee, same price: an upper bound)
for k in (5, 10):
    top = mf.sort("mpnl", descending=True).head(k)["maker"]
    c = f.filter(pl.col("period")=="eval", pl.col("maker").is_in(top.implode())).with_columns(
        (pl.col("usd")/pl.col("shares")).alias("px")).with_columns(((100/pl.col("px"))*pl.col("pay")-100).alias("copy_pnl"), pl.lit(100.0).alias("copy_stake"))
    lo, hi = boot(c, "copy_pnl", "copy_stake")
    print(f"copy top {k} makers by $ P&L: {c.height} fills, ROI {c['copy_pnl'].sum()/c['copy_stake'].sum():+.1%} (95% CI {lo:+.1%} .. {hi:+.1%})")
# maker share of all maker P&L
tot = me["mpnl"].sum()
print("maker concentration: top 5 makers' share of weeks 1-5 maker risk:", round(mf.sort("risk",descending=True).head(5)["risk"].sum()/mf["risk"].sum(),3))
print("\n--- baseline: copy every maker fill in weeks 6-9")
c_all = f.filter(pl.col("period")=="eval").with_columns((pl.col("usd")/pl.col("shares")).alias("px")).with_columns(((100/pl.col("px"))*pl.col("pay")-100).alias("copy_pnl"), pl.lit(100.0).alias("copy_stake"))
lo, hi = boot(c_all, "copy_pnl", "copy_stake")
print(f"all makers: {c_all.height} fills, ROI {c_all['copy_pnl'].sum()/c_all['copy_stake'].sum():+.1%} (95% CI {lo:+.1%} .. {hi:+.1%})")
top10 = mf.sort("mpnl", descending=True).head(10)["maker"]
for name, d in (("top 10", c_all.filter(pl.col("maker").is_in(top10.implode()))), ("all others", c_all.filter(~pl.col("maker").is_in(top10.implode())))):
    print(name, d.group_by("week").agg(pl.len(), (pl.col("copy_pnl").sum()/pl.col("copy_stake").sum()).round(3).alias("roi")).sort("week").to_dicts())
# difference top10 - others, day bootstrap
a = c_all.with_columns(pl.col("maker").is_in(top10.implode()).alias("top")).group_by("day").agg(
    pl.col("copy_pnl").filter(pl.col("top")).sum().alias("nt"), pl.col("copy_stake").filter(pl.col("top")).sum().alias("dt"),
    pl.col("copy_pnl").filter(~pl.col("top")).sum().alias("no"), pl.col("copy_stake").filter(~pl.col("top")).sum().alias("do"))
M = a.select("nt","dt","no","do").to_numpy(); idx = np.random.default_rng(2).integers(0, len(M), (2000, len(M)))
S = M[idx].sum(1); diffs = S[:,0]/S[:,1] - S[:,2]/S[:,3]
print("days", len(M), "top-10 minus other makers ROI, 95% CI:", np.percentile(diffs,[2.5,97.5]).round(3), "point", round(M[:,0].sum()/M[:,1].sum()-M[:,2].sum()/M[:,3].sum(),3))
