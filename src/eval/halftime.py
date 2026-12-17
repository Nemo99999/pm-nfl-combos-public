"""Halftime: market quality, taking with our in-play model, market making, copy trading, copy making.

Halftime per game = [ht_start, ht_end) from play-by-play wall-clock times (src/features/halftime.py).
Books: PendulumFlow v3 game-line rows around each halftime (`mirror_books --mode halftime`);
trades with wallets: Data API v2 (`nfl_trades`). Settlement: Gamma final prices. Fees: listed taker
rate x p(1-p) per share; makers pay none. CIs resample games.

1. quality: moneyline spread at each minute, mid moves and taker volume, late Q2 vs halftime vs
   early Q3 (equal 14-minute windows).
2. taking: the in-play LightGBM (fit on 2016-2025) at the second-half kickoff state (score and
   possession are known at halftime) vs the moneyline mid at ht_start + 2 min (book >= 30 s old);
   $100 buys walking the book when model - all-in cost > margin; held to settlement.
3. making: quote both sides of the moneyline at mid -/+ s from ht_start + 1 min to ht_end, $Q a
   side; filled by halftime taker trades at or through our price (TOUCH, an upper bound) or strictly
   through it (THROUGH); inventory marked at the mid at ht_end and, separately, held to settlement.
4. copy taking: wallets ranked by their halftime bets in weeks 1-5 (>= 5 bets, >= $500), their
   halftime bets in weeks 6-9 copied with $100 at their price (+ slippage) plus the taker fee.
5. copy making: the same for maker fills only (a copier would have to quote; an upper bound).
Outputs: reports/halftime/*.csv
Run: python -m src.eval.halftime
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from src.edge.market_prep import fill, rebuild_books
from src.eval.copy_trading_markets import bets, copy_pnl
from src.features.halftime import windows
from src.ingest.mirror_books import HT_OUT
from src.paths import PROCESSED, RAW, ROOT

REPORT = ROOT / "reports" / "halftime"
SEED = 20261105
LAG = timedelta(seconds=30)
TAKE_AT, QUOTE_AT = timedelta(minutes=2), timedelta(minutes=1)
MARGINS = [0.0, 0.02, 0.05]
SPREADS = [0.01, 0.02, 0.03]
QUOTE_USD = 500.0
FORMATION, EVALUATION = [1, 2, 3, 4, 5], [6, 7, 8, 9]


def boot(df: pl.DataFrame, num: str, den: str | None, reps: int = 2000) -> tuple[float, float]:
    a = df.group_by("game_id").agg(pl.col(num).sum().alias("n"), (pl.col(den).sum() if den else pl.len().cast(pl.Float64)).alias("d"))
    n, d = a["n"].to_numpy(), a["d"].to_numpy()
    if len(n) < 10:
        return (float("nan"), float("nan"))
    idx = np.random.default_rng(SEED).integers(0, len(n), (reps, len(n)))
    v = n[idx].sum(1) / d[idx].sum(1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def ht_files(t) -> list:
    h = t.replace(minute=0, second=0, microsecond=0)
    return [p for p in (HT_OUT / f"{x:%Y-%m-%dT%H}.parquet" for x in (h - timedelta(hours=1), h)) if p.exists()]


def moneyline() -> pl.DataFrame:
    """Both moneyline tokens per game: home flag, fee rate, settlement."""
    mk = pl.read_parquet(PROCESSED / "nfl_markets.parquet").filter(pl.col("market_type") == "moneyline", pl.col("family") == "game")
    teams = pl.read_parquet(RAW / "nflverse" / "teams.parquet").select("team_abbr", "team_nick").unique("team_abbr")
    g = pl.read_parquet(PROCESSED / "nfl_games.parquet").select("game_id", "week", "home_team", "away_team")
    return (mk.join(teams, left_on="outcome", right_on="team_nick").join(g, on="game_id")
            .with_columns((pl.col("team_abbr") == pl.col("home_team")).alias("is_home"),
                          pl.col("token_id").map_elements(lambda t: int(t).to_bytes(32, "big"), return_dtype=pl.Binary).alias("asset_id")))


def top_series(ml: pl.DataFrame, w: pl.DataFrame) -> pl.DataFrame:
    """Home-token top of book events from 20 min before halftime to 15 min after the 2H kickoff."""
    out = []
    home = ml.filter(pl.col("is_home"))
    for g in w.iter_rows(named=True):
        a = home.filter(pl.col("game_id") == g["game_id"])
        files = sorted(set(ht_files(g["ht_start"] - timedelta(minutes=20)) + ht_files(g["ht_end"] + timedelta(minutes=15))))
        if a.height == 0 or not files:
            continue
        s = (pl.scan_parquet(files).filter(pl.col("asset_id").is_in(a["asset_id"].implode()),
                                           pl.col("event_type").cast(pl.Utf8).is_in(["best_bid_ask", "price_change"]))
             .select("timestamp", pl.col("best_bid").cast(pl.Float64), pl.col("best_ask").cast(pl.Float64)).collect())
        out.append(s.with_columns(pl.lit(g["game_id"]).alias("game_id")))
    return pl.concat(out).sort("game_id", "timestamp")


def quality(top: pl.DataFrame, w: pl.DataFrame, trades: pl.DataFrame, ml: pl.DataFrame) -> pl.DataFrame:
    rows = []
    homes = ml.filter(pl.col("is_home")).select("game_id", "token_id")
    for g in w.iter_rows(named=True):
        s = top.filter(pl.col("game_id") == g["game_id"])
        if s.height == 0:
            continue
        L = g["ht_end"] - g["ht_start"]
        tok = homes.filter(pl.col("game_id") == g["game_id"])["token_id"]
        for name, a, b in (("late_q2", g["ht_start"] - L, g["ht_start"]), ("halftime", g["ht_start"], g["ht_end"]),
                           ("early_q3", g["ht_end"], g["ht_end"] + L)):
            grid = pl.DataFrame({"timestamp": pl.datetime_range(a, b, "1m", eager=True, time_zone="UTC").dt.cast_time_unit("ms")})
            q = grid.join_asof(s.select("timestamp", "best_bid", "best_ask"), on="timestamp", strategy="backward").drop_nulls()
            if q.height < 2:
                continue
            mid = (q["best_bid"] + q["best_ask"]) / 2
            tv = trades.filter(pl.col("token_id").is_in(tok.implode()), pl.col("is_taker"), pl.col("ts") >= a, pl.col("ts") < b)
            rows.append({"game_id": g["game_id"], "window": name, "median_spread": float((q["best_ask"] - q["best_bid"]).median()),
                         "abs_mid_move": float(abs(mid[-1] - mid[0])), "max_minute_move": float(mid.diff().abs().max() or 0),
                         "taker_usd": float((tv["size"] * tv["price"]).sum()), "taker_trades": tv.height})
    return pl.DataFrame(rows)


def halftime_state() -> pl.DataFrame:
    """Model P(home win) at the second-half kickoff, from an in-play model fit on 2016-2025."""
    from src.models.inplay_wp import fit, play_table
    plays = play_table()
    m = fit(plays.filter(pl.col("season") <= 2025))
    q3 = plays.filter(pl.col("season") == 2026, pl.col("qtr") == 3).sort("play_id").group_by("game_id").first()
    p = m["lgbm"](q3)
    home = (q3["pos_home"] > 0) | ((q3["pos_home"] == 0) & (q3["posteam"] == q3["home_team"]))
    return q3.select("game_id").with_columns(pl.Series("p_home", np.where(home.to_numpy(), p, 1 - p)))


def taking(w: pl.DataFrame, ml: pl.DataFrame, model: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = []
    for g in w.iter_rows(named=True):
        a = ml.filter(pl.col("game_id") == g["game_id"])
        t = g["ht_start"] + TAKE_AT
        mp = model.filter(pl.col("game_id") == g["game_id"])
        if a.height != 2 or mp.height == 0:
            continue
        book = rebuild_books(ht_files(t), a["asset_id"], t - LAG)
        for r in a.iter_rows(named=True):
            bk = book.filter(pl.col("asset_id") == r["asset_id"])
            asks = list(zip(*bk.filter(pl.col("side") == "ask").select("price", "size").to_numpy().T)) if bk.height else []
            bids = bk.filter(pl.col("side") == "bid")["price"]
            p = float(mp["p_home"][0]) if r["is_home"] else 1 - float(mp["p_home"][0])
            f = fill(asks, 100.0, r["fee_rate"] if r["fee_rate"] is not None else 0.05) if asks else None
            rows.append({"game_id": g["game_id"], "is_home": r["is_home"], "model_p": p, "final_price": r["final_price"],
                         "best_bid": float(bids.max()) if bids.len() else None,
                         "best_ask": min(x for x, _ in asks) if asks else None,
                         "fill_price": f[0] if f else None, "fill_shares": f[1] if f else None, "fill_fee": f[2] if f else None})
    q = pl.DataFrame(rows).with_columns(((pl.col("best_bid") + pl.col("best_ask")) / 2).alias("mid"))
    h = q.filter(pl.col("is_home"), pl.col("mid").is_not_null(), pl.col("final_price").is_in([0.0, 1.0]))
    y, pm, pk = h["final_price"].to_numpy(), np.clip(h["model_p"].to_numpy(), 1e-6, 1 - 1e-6), np.clip(h["mid"].to_numpy(), 1e-6, 1 - 1e-6)
    ll = lambda p: float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    acc = pl.DataFrame([{"games": h.height, "ll_model": ll(pm), "ll_mid": ll(pk),
                         "brier_model": float(np.mean((pm - y) ** 2)), "brier_mid": float(np.mean((pk - y) ** 2))}])
    trows = []
    for m in MARGINS:
        t = (q.filter(pl.col("fill_price").is_not_null())
             .with_columns((pl.col("model_p") - pl.col("fill_price") - pl.col("fill_fee") / pl.col("fill_shares")).alias("edge"))
             .filter(pl.col("edge") > m).sort("edge", descending=True).group_by("game_id").first()
             .with_columns((pl.col("fill_shares") * pl.col("final_price") - 100 - pl.col("fill_fee")).alias("pnl"), pl.lit(100.0).alias("stake")))
        if t.height:
            lo, hi = boot(t, "pnl", "stake")
            trows.append({"margin": m, "trades": t.height, "roi": float(t["pnl"].sum() / t["stake"].sum()), "roi_lo": lo, "roi_hi": hi})
    return acc, pl.DataFrame(trows)


def making(w: pl.DataFrame, ml: pl.DataFrame, top: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for g in w.iter_rows(named=True):
        a = ml.filter(pl.col("game_id") == g["game_id"])
        s = top.filter(pl.col("game_id") == g["game_id"])
        if a.height != 2 or s.height == 0:
            continue
        home = a.filter(pl.col("is_home")).row(0, named=True)
        away = a.filter(~pl.col("is_home")).row(0, named=True)
        t0, t1 = g["ht_start"] + QUOTE_AT, g["ht_end"]
        at = lambda t: s.filter(pl.col("timestamp") <= t).tail(1)
        q0, q1 = at(t0 - LAG), at(t1)
        if q0.height == 0 or q1.height == 0:
            continue
        m0 = float((q0["best_bid"][0] + q0["best_ask"][0]) / 2)
        m1 = float((q1["best_bid"][0] + q1["best_ask"][0]) / 2)
        tr = trades.filter(pl.col("is_taker"), pl.col("ts") >= t0, pl.col("ts") < t1,
                           pl.col("token_id").is_in([home["token_id"], away["token_id"]])).sort("ts")
        # express every taker trade as a home-token trade: buying away at q = selling home at 1 - q
        is_home = pl.col("token_id") == home["token_id"]
        tr = tr.with_columns(pl.when(is_home).then(pl.col("price")).otherwise(1 - pl.col("price")).alias("ph"),
                             pl.when(is_home == (pl.col("side") == "BUY")).then(pl.lit("lift")).otherwise(pl.lit("hit")).alias("dir"))
        for spr in SPREADS:
            bid, ask = np.floor((m0 - spr) * 100 + 1e-9) / 100, np.ceil((m0 + spr) * 100 - 1e-9) / 100
            for rule in ("touch", "through"):
                bought = sold = cash = 0.0
                cap_b, cap_s = QUOTE_USD / max(bid, 0.01), QUOTE_USD / max(ask, 0.01)
                for r in tr.iter_rows(named=True):
                    hit = r["ph"] <= bid if rule == "touch" else r["ph"] < bid
                    lift = r["ph"] >= ask if rule == "touch" else r["ph"] > ask
                    if r["dir"] == "hit" and hit and bought < cap_b:
                        x = min(r["size"], cap_b - bought); bought += x; cash -= x * bid
                    elif r["dir"] == "lift" and lift and sold < cap_s:
                        x = min(r["size"], cap_s - sold); sold += x; cash += x * ask
                inv = bought - sold
                rows.append({"game_id": g["game_id"], "spread": spr, "rule": rule, "filled_usd": bought * bid + sold * ask,
                             "pnl_mark_q3": cash + inv * m1, "pnl_settle": cash + inv * home["final_price"],
                             "capital": QUOTE_USD * 2, "mid_move": m1 - m0})
    return pl.DataFrame(rows)


def copy_halftime(trades: pl.DataFrame, w: pl.DataFrame, mk: pl.DataFrame, makers_only: bool) -> pl.DataFrame:
    ht = trades.join(w.select("game_id", "ht_start", "ht_end"), on="game_id").filter(
        pl.col("ts") >= pl.col("ht_start"), pl.col("ts") < pl.col("ht_end"))
    if makers_only:
        ht = ht.filter(~pl.col("is_taker"))
    week = pl.read_parquet(PROCESSED / "nfl_games.parquet").select("game_id", "week")
    b = bets(ht, mk, pregame=False).join(week, on="game_id")
    form, ev = b.filter(pl.col("week").is_in(FORMATION)), b.filter(pl.col("week").is_in(EVALUATION))
    wf = form.group_by("wallet").agg(pl.len().alias("bets"), pl.col("pnl").sum(), pl.col("capital").sum())
    q = wf.filter(pl.col("bets") >= 5, pl.col("capital") >= 500)
    rows = []
    for slip in (0.0, 0.01):
        cp = copy_pnl(ev, mk, slip)
        for name, ws in {**{f"top {k} by P&L": q.sort("pnl", descending=True).head(k)["wallet"] for k in (10, 25, 50)},
                         "all qualifying": q["wallet"], "every wallet": b["wallet"].unique()}.items():
            c = cp.filter(pl.col("wallet").is_in(ws.implode()))
            if c.height == 0:
                continue
            lo, hi = boot(c, "copy_pnl", "stake")
            rows.append({"who": "makers" if makers_only else "all fills", "group": name, "slippage": slip, "copies": c.height,
                         "wallets": c["wallet"].n_unique(), "roi": float(c["copy_pnl"].sum() / c["stake"].sum()), "roi_lo": lo, "roi_hi": hi})
    return pl.DataFrame(rows)


def run() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_width_chars(200)
    w = windows()
    ml = moneyline()
    trades = pl.read_parquet(PROCESSED / "nfl_trades.parquet")
    mk = pl.read_parquet(PROCESSED / "nfl_markets.parquet").filter(pl.col("resolved"))
    top = top_series(ml, w)

    qual = quality(top, w, trades, ml)
    qual.write_csv(REPORT / "quality_by_game.csv")
    print("1. market quality (medians across games)")
    print(qual.group_by("window").agg(pl.len().alias("games"), pl.col("median_spread").median(), pl.col("abs_mid_move").median(),
                                      pl.col("max_minute_move").median(), pl.col("taker_usd").median(), pl.col("taker_trades").median()))

    acc, take = taking(w, ml, halftime_state())
    acc.write_csv(REPORT / "taking_accuracy.csv")
    take.write_csv(REPORT / "taking_pnl.csv")
    print("2. taking with the in-play model at halftime"); print(acc); print(take)

    mm = making(w, ml, top, trades)
    mm.write_csv(REPORT / "making_by_game.csv")
    summ = []
    for (spr, rule), g in mm.group_by("spread", "rule"):
        for mark in ("pnl_mark_q3", "pnl_settle"):
            lo, hi = boot(g, mark, "capital")
            summ.append({"spread": spr, "rule": rule, "mark": mark, "games": g.height, "games_filled": int((g["filled_usd"] > 0).sum()),
                         "filled_usd": float(g["filled_usd"].sum()), "pnl": float(g[mark].sum()),
                         "return_on_quoted": float(g[mark].sum() / g["capital"].sum()), "lo": lo, "hi": hi})
    mms = pl.DataFrame(summ).sort("spread", "rule", "mark")
    mms.write_csv(REPORT / "making_summary.csv")
    print("3. market making through halftime ($500 a side)"); print(mms)

    cp = pl.concat([copy_halftime(trades, w, mk, False), copy_halftime(trades, w, mk, True)])
    cp.write_csv(REPORT / "copy_results.csv")
    print("4-5. copying halftime bets (weeks 1-5 select, 6-9 score)"); print(cp)


if __name__ == "__main__":
    run()
