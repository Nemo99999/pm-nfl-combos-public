"""Step 3: executable quotes at pregame decision times, mapped to model probabilities.

For each 2026 game played (weeks in the mirror download) and decision time t = kickoff - offset
(`configs/edge_test.yaml`), every moneyline, full-game total and supported player-prop token's
book is rebuilt from the PendulumFlow v3 events with venue time <= t - lag: the last full `book`
snapshot, then every later `price_change` (new aggregate size at a level; 0 removes it).
A $bet_usd buy walks the ask side level by level (skipped if the book holds less); the taker fee
is shares x rate x p x (1 - p) per level with the market's listed rate.

Mapping (every unmatched market is written to reports/edge/unmatched_markets.csv):
- moneyline outcome (team nickname) -> home/away -> P(team wins) from the win-prob model
- totals "Over"/"Under" at line L -> P(total > L) / P(total < L) from the totals model
- props "<Player>: <stat> ..." -> gsis id among the game's candidates (normalised name) ->
  P(Over/Yes) = P(plays) x P(stat > L | plays); Under/No = 1 - Over/Yes (DNP loses the Over)
Model probabilities are pregame (features as of kickoff - 24 h), the same at every offset.
Output: data/processed/edge_quotes.parquet (one row per token x decision time)
Run: python -m src.edge.market_prep
"""
from __future__ import annotations

import re
import unicodedata
from datetime import timedelta

import numpy as np
import polars as pl
from scipy.stats import norm

from src.eval.market_inventory import _hour_files, load_config, markets
from src.models.props import STAT_SPECS, over_prob
from src.paths import PROCESSED, RAW, ROOT

REPORT = ROOT / "reports" / "edge"
PROP_TYPES = list(STAT_SPECS)
DEFAULT_LINE = {"anytime_touchdowns": 0.5, "two_plus_touchdowns": 1.5}


def norm_name(s: str | None) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'\-]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def rebuild_books(files: list, assets: pl.Series, cutoff) -> pl.DataFrame:
    """Full book per asset at `cutoff`: rows (asset_id, side, price, size), side in {bid, ask}."""
    if not files:
        return pl.DataFrame(schema={"asset_id": pl.Binary, "side": pl.Utf8, "price": pl.Float64, "size": pl.Float64})
    lf = (pl.scan_parquet(files)
          .filter(pl.col("asset_id").is_in(assets.implode()), pl.col("timestamp") <= cutoff)
          .with_columns(pl.col("event_type").cast(pl.Utf8)))
    snaps = (lf.filter(pl.col("event_type") == "book")
             .sort("timestamp", "timestamp_received").group_by("asset_id").last()
             .select("asset_id", pl.col("timestamp").alias("book_ts"), "bids", "asks").collect())
    levels = pl.concat([
        snaps.select("asset_id", "book_ts", pl.lit(side).alias("side"), pl.col(col).alias("lv")).explode("lv")
        .drop_nulls("lv")
        .select("asset_id", pl.col("book_ts").alias("ts"), "side",
                pl.col("lv").struct.field("price").cast(pl.Float64).alias("price"),
                pl.col("lv").struct.field("size").cast(pl.Float64).alias("size"), pl.lit(0).cast(pl.UInt64).alias("seq"))
        for side, col in (("bid", "bids"), ("ask", "asks"))])
    changes = (lf.filter(pl.col("event_type") == "price_change")
               .select("asset_id", pl.col("timestamp").alias("ts"),
                       pl.when(pl.col("side") == "BUY").then(pl.lit("bid")).otherwise(pl.lit("ask")).alias("side"),
                       pl.col("price").cast(pl.Float64), pl.col("size").cast(pl.Float64),
                       pl.col("sequence").fill_null(0).alias("seq"))
               .collect()
               .join(snaps.select("asset_id", "book_ts"), on="asset_id")
               .filter(pl.col("ts") > pl.col("book_ts")).drop("book_ts"))
    book = (pl.concat([levels, changes]).sort("ts", "seq")
            .group_by("asset_id", "side", "price").last()
            .filter(pl.col("size") > 0))
    return book.select("asset_id", "side", "price", "size")


def fill(asks: list[tuple[float, float]], bet: float, rate: float) -> tuple[float, float, float] | None:
    """Walk asks (price ascending) spending `bet`: (avg price, shares, fee) or None if too thin."""
    spent = shares = fee = 0.0
    for price, size in sorted(asks):
        take = min(size, (bet - spent) / price)
        spent += take * price
        shares += take
        fee += take * rate * price * (1 - price)
        if spent >= bet - 1e-9:
            return spent / shares, shares, fee
    return None


def model_probs(mk: pl.DataFrame) -> pl.DataFrame:
    """Model probability that each token pays out."""
    cfg = load_config()["primary_models"]
    games = pl.read_parquet(PROCESSED / "nfl_games.parquet").select("game_id", "home_team", "away_team")
    teams = pl.read_parquet(RAW / "nflverse" / "teams.parquet").select("team_abbr", "team_nick").unique("team_abbr")
    wp = (pl.read_parquet(PROCESSED / "win_prob_predictions.parquet")
          .filter(pl.col("model") == cfg["win_prob"], pl.col("season") == 2026).select("game_id", "p_home"))
    ml = (mk.filter(pl.col("market_type") == "moneyline", pl.col("family") == "game")
          .join(teams, left_on="outcome", right_on="team_nick", how="left")
          .join(games, on="game_id").join(wp, on="game_id", how="left")
          .with_columns(pl.when(pl.col("team_abbr") == pl.col("home_team")).then(pl.col("p_home"))
                        .when(pl.col("team_abbr") == pl.col("away_team")).then(1 - pl.col("p_home"))
                        .otherwise(None).alias("model_p"), pl.lit(None).cast(pl.Utf8).alias("gsis_id"))
          .with_columns(pl.when(pl.col("team_abbr").is_null()).then(pl.lit("moneyline outcome not a team nickname"))
                        .otherwise(None).alias("unmatched")))
    tp = (pl.read_parquet(PROCESSED / "totals_predictions.parquet")
          .filter(pl.col("model") == cfg["totals"], pl.col("season") == 2026).select("game_id", "mu", "sd"))
    tot = (mk.filter(pl.col("market_type") == "totals", pl.col("family") == "game").join(tp, on="game_id", how="left"))
    p_over = 1 - norm.cdf((tot["line"].to_numpy() - tot["mu"].to_numpy()) / tot["sd"].to_numpy())
    tot = tot.with_columns(pl.Series("p_over", p_over)).with_columns(
        pl.when(pl.col("outcome") == "Over").then(pl.col("p_over")).when(pl.col("outcome") == "Under")
        .then(1 - pl.col("p_over")).otherwise(None).alias("model_p"),
        pl.lit(None).cast(pl.Utf8).alias("gsis_id"),
        pl.when((pl.col("line") % 1) != 0.5).then(pl.lit("integer total line (push possible)")).otherwise(None).alias("unmatched"))
    tot = tot.with_columns(pl.when(pl.col("unmatched").is_null()).then(pl.col("model_p")).alias("model_p"))
    props = _props(mk)
    cols = ["game_id", "kickoff_utc", "week", "family", "market_type", "question", "line", "player", "gsis_id",
            "condition_id", "token_id", "asset_id", "outcome", "final_price", "fee_rate", "model_p", "unmatched"]
    return pl.concat([ml.select(cols), tot.select(cols), props.select(cols)], how="diagonal_relaxed")


def _props(mk: pl.DataFrame) -> pl.DataFrame:
    pr = pl.read_parquet(PROCESSED / "prop_predictions.parquet").filter(pl.col("season") == 2026)
    cands = pl.read_parquet(PROCESSED / "player_features.parquet", columns=["game_id", "gsis_id"]).filter(
        pl.col("game_id").is_in(mk["game_id"].unique().implode()))
    names = pl.read_parquet(RAW / "nflverse" / "players.parquet", columns=["gsis_id", "display_name"])
    cands = cands.join(names, on="gsis_id").with_columns(
        pl.col("display_name").map_elements(norm_name, return_dtype=pl.Utf8).alias("key"))
    ambiguous = cands.group_by("game_id", "key").agg(pl.len().alias("n")).filter(pl.col("n") > 1)
    cands = cands.join(ambiguous, on=["game_id", "key"], how="anti")
    p = (mk.filter(pl.col("family") == "props", pl.col("market_type").is_in(PROP_TYPES))
         .with_columns(pl.col("player").map_elements(norm_name, return_dtype=pl.Utf8).alias("key"),
                       pl.coalesce("line", pl.col("market_type").replace_strict(DEFAULT_LINE, default=None)).alias("line"))
         .join(cands.select("game_id", "key", "gsis_id"), on=["game_id", "key"], how="left"))
    out = []
    for (stat, line), grp in p.filter(pl.col("gsis_id").is_not_null()).group_by("market_type", "line"):
        pred = grp.select("game_id", "gsis_id").unique().join(pr.filter(pl.col("stat") == stat), on=["game_id", "gsis_id"])
        if pred.height:
            pred = pred.with_columns(pl.Series("p_over", over_prob(pred, line)))
            out.append(grp.join(pred.select("game_id", "gsis_id", "p_over"), on=["game_id", "gsis_id"], how="left"))
        else:
            out.append(grp.with_columns(pl.lit(None).cast(pl.Float64).alias("p_over")))
    matched = pl.concat(out, how="diagonal_relaxed") if out else p.head(0)
    yes = pl.col("outcome").is_in(["Over", "Yes"])
    matched = matched.with_columns(pl.when(yes).then(pl.col("p_over")).otherwise(1 - pl.col("p_over")).alias("model_p"),
                                   pl.when(pl.col("p_over").is_null()).then(pl.lit("player not a modelled candidate"))
                                   .otherwise(None).alias("unmatched"))
    unmatched = p.filter(pl.col("gsis_id").is_null()).with_columns(
        pl.lit(None).cast(pl.Float64).alias("model_p"), pl.lit("player name not matched").alias("unmatched"))
    return pl.concat([matched, unmatched], how="diagonal_relaxed")


def quote_rows(grp: pl.DataFrame, book: pl.DataFrame, cfg: dict, offset, decision_ts) -> list[dict]:
    """One row per token: best bid/ask, ask depth and a $bet fill walking the asks of `book`."""
    bet, fallback = cfg["taker"]["bet_usd"], cfg["fees"]["fallback_rate"]
    asks = book.filter(pl.col("side") == "ask").group_by("asset_id").agg(pl.col("price"), pl.col("size"))
    bids = book.filter(pl.col("side") == "bid").group_by("asset_id").agg(pl.col("price").max().alias("best_bid"))
    g = (grp.join(asks, on="asset_id", how="left").join(bids, on="asset_id", how="left")
         .with_columns(pl.lit(offset).alias("offset_min"), pl.lit(decision_ts).alias("decision_ts")))
    rows = []
    for r in g.iter_rows(named=True):
        lv = list(zip(r["price"] or [], r["size"] or []))
        rate = r["fee_rate"] if r["fee_rate"] is not None else fallback
        f = fill(lv, bet, rate) if lv else None
        rows.append({k: r[k] for k in ("game_id", "week", "family", "market_type", "line", "player", "gsis_id",
                                       "condition_id", "token_id", "outcome", "final_price", "model_p",
                                       "offset_min", "decision_ts", "best_bid")}
                    | {"fee_rate": rate,
                       "best_ask": min(p for p, _ in lv) if lv else None,
                       "ask_depth_usd": float(sum(p * s for p, s in lv)) if lv else 0.0,
                       "fill_price": f[0] if f else None, "fill_shares": f[1] if f else None,
                       "fill_fee": f[2] if f else None})
    return rows


def finish(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(
        ((pl.col("best_bid") + pl.col("best_ask")) / 2).alias("mid"), (pl.col("best_ask") - pl.col("best_bid")).alias("spread"))


def build_quotes(games: list[str] | None = None) -> pl.DataFrame:
    """Quotes at every decision time for played, settled games (all, or `games`)."""
    cfg = load_config()
    lag = timedelta(seconds=cfg["market_data"]["lag_seconds"])
    played = pl.read_parquet(PROCESSED / "nfl_games.parquet").filter(pl.col("result").is_not_null())["game_id"]
    mk = markets().filter(pl.col("game_id").is_in(played.implode()), pl.col("resolved"))
    if games:
        mk = mk.filter(pl.col("game_id").is_in(games))
    probs = model_probs(mk)
    REPORT.mkdir(parents=True, exist_ok=True)
    if not games:
        probs.filter(pl.col("unmatched").is_not_null()).group_by("market_type", "unmatched").agg(
            pl.len().alias("tokens"), pl.col("player").unique().head(20).alias("examples")
        ).with_columns(pl.col("examples").cast(pl.List(pl.Utf8)).list.join("; ")).write_csv(REPORT / "unmatched_markets.csv")
    use = probs.filter(pl.col("model_p").is_not_null())
    rows = []
    for kickoff, grp in use.group_by("kickoff_utc"):
        for off in cfg["market_data"]["decision_offsets_minutes"]:
            t = kickoff[0] - timedelta(minutes=off)
            book = rebuild_books(_hour_files(t), grp["asset_id"], t - lag)
            print(f"{t:%Y-%m-%d %H:%M} -{off} min: {grp.height} tokens, {book.height} levels", flush=True)
            if book.height:
                rows += quote_rows(grp, book, cfg, off, t)
    return finish(rows)


def run() -> None:
    q = build_quotes()
    q.write_parquet(PROCESSED / "edge_quotes.parquet")
    bet = load_config()["taker"]["bet_usd"]
    print(f"edge_quotes: {q.height:,} token x decision rows, {q['game_id'].n_unique()} games; "
          f"fillable at ${bet}: {q['fill_price'].is_not_null().mean():.1%}")
    print(q.group_by("family", "market_type").agg(pl.len(), pl.col("fill_price").is_not_null().mean().alias("fillable"))
          .sort("len", descending=True).head(15))
    print(pl.read_csv(REPORT / "unmatched_markets.csv").select("market_type", "unmatched", "tokens"))


if __name__ == "__main__":
    run()
