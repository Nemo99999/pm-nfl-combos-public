"""Shadow market maker: replay every observed combo RFQ as one more quoter.

For each eligible RFQ (all-NFL, requester buys YES, pregame) we quote a YES price
    quote = fair value + spread        (additive)   or
    quote = fair value * (1 + m)^legs  (per_leg)
and fill against the observed maker stack (configs/shadow_maker.yaml, docs/shadow_maker.md):
  rule A: we take every maker fill whose YES-equivalent price (1 - maker NO price) is worse for
          the requester than ours by more than `min_improvement`, at our price;
  rule B: we take the whole request only if we beat the best (lowest) maker quote.
We hold the NO side: P&L per share = quote - YES settlement. Makers pay no fee on combos.

Winner's curse = P&L if we had filled the whole request on every RFQ ("all-RFQ") minus P&L on
the shares we would actually have won.

Spreads are chosen on train weeks only and reported on test weeks (no lookahead in the choice).

Run: python -m src.backtest.shadow_maker      -> reports/shadow_maker_*.csv
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import yaml

from src.eval.pricer_eval import PLAYER_PROP_TYPES
from src.paths import CONFIGS, PROCESSED, ROOT

REPORTS = ROOT / "reports"
KEY = ["tx_hash", "settlement_idx"]
N_BOOT = 2000


@dataclass(frozen=True)
class Spread:
    kind: str  # "additive" | "per_leg"
    value: float

    @property
    def label(self) -> str:
        return f"{self.kind}={self.value:g}"

    def quote(self, fv: pl.Expr, n_legs: pl.Expr) -> pl.Expr:
        q = fv + self.value if self.kind == "additive" else fv * (1 + self.value) ** n_legs
        return q.clip(0.001, 0.999)


def load_requests(cfg: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Eligible RFQs (one row each) and their maker fills (YES-equivalent prices)."""
    t = pl.read_parquet(PROCESSED / "combo_trades.parquet")
    legs = pl.read_parquet(PROCESSED / "combo_trade_legs.parquet")
    games = pl.read_parquet(PROCESSED / "nfl_games.parquet").select("game_id", "week")
    per = (
        legs.join(games, on="game_id", how="left")
        .group_by(KEY)
        .agg(pl.col("week").max(), pl.col("kickoff_utc").max().alias("last_kickoff"),
             pl.col("game_id").drop_nulls().unique().alias("game_ids"))
    )
    fv = pl.read_parquet(PROCESSED / "combo_fair_values.parquet")  # copula fair values (corr_fv_*)
    props = legs.group_by(KEY).agg(
        pl.col("sportsMarketType").is_in(PLAYER_PROP_TYPES).any().alias("has_prop_leg"))
    t = t.join(fv, on=KEY, how="left").join(props, on=KEY, how="left")
    req = t.filter(
        pl.col("nfl_class") == "all_nfl",
        pl.col("requester_outcome") == 0,          # requester buys YES (all but a handful)
        pl.col(cfg["fair_value"]).is_not_null(),
        pl.col("yes_settlement").is_not_null(),
        pl.col("all_legs_resolved"),
    )
    if cfg["pregame_only"]:
        req = req.filter(~pl.col("any_leg_in_game"))
    if cfg.get("exclude_prop_legs"):
        req = req.filter(~pl.col("has_prop_leg"))  # prop leg prices are unreliable (assumptions #20)
    req = req.join(per, on=KEY, how="left").select(
        *KEY, "block_time", "week", "last_kickoff", "game_ids", "n_legs", "same_game", "shares",
        "yes_price", pl.col(cfg["fair_value"]).alias("fv"), "yes_settlement")
    fills = pl.read_parquet(PROCESSED / "chain" / "combo_fills.parquet").filter(
        ~pl.col("is_taker_side")).join(req.select(KEY), on=KEY).select(
        *KEY, pl.col("shares").alias("fill_shares"),
        # makers buy NO at `price`: the YES price they effectively sell at is 1 - price
        (1 - pl.col("price")).alias("maker_yes"))
    return req, fills


def simulate(req: pl.DataFrame, fills: pl.DataFrame, spread: Spread, rule: str,
             min_improvement: float) -> pl.DataFrame:
    """Per-RFQ result for one spread: our quote, shares won, P&L (won and all-RFQ)."""
    q = req.with_columns(spread.quote(pl.col("fv"), pl.col("n_legs")).alias("quote"))
    f = fills.join(q.select(*KEY, "quote"), on=KEY)
    if rule == "A":
        won = f.filter(pl.col("maker_yes") > pl.col("quote") + min_improvement).group_by(KEY).agg(
            pl.col("fill_shares").sum().alias("won_shares"))
    elif rule == "B":
        best = f.group_by(KEY).agg(pl.col("maker_yes").min().alias("best"))
        won = best.join(q.select(*KEY, "shares", "quote"), on=KEY).filter(
            pl.col("best") > pl.col("quote") + min_improvement).select(
            *KEY, pl.col("shares").alias("won_shares"))
    else:
        raise ValueError(f"unknown fill rule {rule}")
    out = q.join(won, on=KEY, how="left").with_columns(pl.col("won_shares").fill_null(0.0))
    edge = pl.col("quote") - pl.col("yes_settlement")  # per share, short YES
    return out.with_columns(
        (pl.col("won_shares") * edge).alias("pnl"),
        (pl.col("won_shares") * (1 - pl.col("quote"))).alias("capital"),  # max loss = NO cost
        (pl.col("shares") * edge).alias("pnl_all"),
        (pl.col("shares") * (1 - pl.col("quote"))).alias("capital_all"),
        pl.lit(spread.label).alias("spread"),
    )


def apply_caps(res: pl.DataFrame, per_request: float | None, per_game: float | None,
               hold_hours: int) -> pl.DataFrame:
    """Scale won shares down so capital at risk (1 - quote per share) respects the caps.

    Requests are processed in time order. A position stays open until its last leg's kickoff +
    `hold_hours`; while open, its full capital counts against every game it has a leg in
    (conservative for cross-game combos). Only information up to each request is used.
    """
    if per_request is None and per_game is None:
        return res
    rows = res.with_columns((pl.col("last_kickoff") + pl.duration(hours=hold_hours)).alias("close")
                            ).with_row_index("_i").sort("block_time")
    open_pos: list[tuple] = []  # (close, games, capital)
    scaled = {}
    for r in rows.iter_rows(named=True):
        if r["won_shares"] <= 0:
            continue
        open_pos = [p for p in open_pos if p[0] > r["block_time"]]
        per_share = 1 - r["quote"]
        allowed = r["won_shares"] * per_share
        if per_request is not None:
            allowed = min(allowed, per_request)
        if per_game is not None:
            for g in r["game_ids"]:
                used = sum(c for close, games, c in open_pos if g in games)
                allowed = min(allowed, per_game - used)
        allowed = max(allowed, 0.0)
        shares = allowed / per_share if per_share > 0 else 0.0
        scaled[r["_i"]] = shares
        if allowed > 0:
            open_pos.append((r["close"], set(r["game_ids"]), allowed))
    capped = rows.with_columns(
        pl.col("_i").replace_strict(scaled, default=0.0, return_dtype=pl.Float64).alias("won_shares"))
    edge = pl.col("quote") - pl.col("yes_settlement")
    return capped.with_columns(
        (pl.col("won_shares") * edge).alias("pnl"),
        (pl.col("won_shares") * (1 - pl.col("quote"))).alias("capital"),
    ).drop("_i", "close").sort("block_time")


def max_exposure(res: pl.DataFrame, hold_hours: int) -> tuple[float, float]:
    """Peak capital at risk across open positions, overall and in the single worst game."""
    won = res.filter(pl.col("won_shares") > 0).with_columns(
        (pl.col("last_kickoff") + pl.duration(hours=hold_hours)).alias("close"))
    if won.height == 0:
        return 0.0, 0.0
    ev = pl.concat([won.select(pl.col("block_time").alias("t"), pl.col("capital").alias("d")),
                    won.select(pl.col("close").alias("t"), (-pl.col("capital")).alias("d"))])
    overall = float(ev.sort("t", "d").select(pl.col("d").cum_sum().max()).item())
    g = won.explode("game_ids").rename({"game_ids": "game_id"})
    ev_g = pl.concat([g.select("game_id", pl.col("block_time").alias("t"), pl.col("capital").alias("d")),
                      g.select("game_id", pl.col("close").alias("t"), (-pl.col("capital")).alias("d"))])
    per_game = (ev_g.sort("game_id", "t", "d")
                .with_columns(pl.col("d").cum_sum().over("game_id").alias("open"))
                .select(pl.col("open").max()).item())
    return overall, float(per_game)


def summarize(res: pl.DataFrame, hold_hours: int) -> dict:
    won = res.filter(pl.col("won_shares") > 0)
    weekly = res.group_by("week").agg(pl.col("pnl").sum())
    overall_cap, game_cap = max_exposure(res, hold_hours)
    return {
        "rfqs": res.height,
        "rfqs_won": won.height,
        "share_of_volume_won": res["won_shares"].sum() / res["shares"].sum(),
        "pnl": res["pnl"].sum(),
        "capital_deployed": res["capital"].sum(),
        "roi_on_capital": res["pnl"].sum() / max(res["capital"].sum(), 1e-9),
        "pnl_per_won_share": res["pnl"].sum() / max(res["won_shares"].sum(), 1e-9),
        "pnl_per_share_all_rfqs": res["pnl_all"].sum() / res["shares"].sum(),
        "winners_curse_per_share": (res["pnl_all"].sum() / res["shares"].sum())
        - (res["pnl"].sum() / max(res["won_shares"].sum(), 1e-9)),
        "worst_week_pnl": weekly["pnl"].min() if weekly.height else 0.0,
        "max_open_capital": overall_cap,
        "max_open_capital_one_game": game_cap,
    }


def boot_ci(res: pl.DataFrame, cluster: str = "day") -> tuple[float, float]:
    """95% CI of ROI on capital, resampling whole days (trades on a day share outcomes)."""
    g = res.with_columns(pl.col("block_time").dt.date().alias("day")).group_by(cluster).agg(
        pl.col("pnl").sum(), pl.col("capital").sum())
    n, d = g["pnl"].to_numpy(), g["capital"].to_numpy()
    if len(n) < 2 or d.sum() == 0:
        return (float("nan"), float("nan"))
    idx = np.random.default_rng(0).integers(0, len(n), size=(N_BOOT, len(n)))
    r = n[idx].sum(1) / np.maximum(d[idx].sum(1), 1e-9)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def choose_spread(train_rows: list[dict]) -> str:
    """Best spread on TRAIN weeks by total P&L (ties: higher ROI). Never sees test weeks."""
    best = max(train_rows, key=lambda r: (r["pnl"], r["roi_on_capital"]))
    return best["spread"]


def evaluate(req: pl.DataFrame, fills: pl.DataFrame, cfg: dict, caps: dict | None,
             variant: str) -> tuple[list, list, list, list]:
    """Grid on train/test, spread chosen on train, sensitivities and weekly P&L on test."""
    hold = cfg["hold_hours_after_kickoff"]
    per_req = caps.get("per_request") if caps else None
    per_game = caps.get("per_game") if caps else None
    grid = [Spread(k, v) for k, vals in cfg["spreads"].items() for v in vals]
    scopes = {"cross_game": ~pl.col("same_game"), "same_game": pl.col("same_game")}

    def sim(scope: str, sp: Spread, rule: str, tick: float) -> pl.DataFrame:
        res = simulate(req.filter(scopes[scope]), fills, sp, rule, tick)
        return apply_caps(res, per_req, per_game, hold)

    rows, results = [], {}
    for scope in scopes:
        for sp in grid:
            res = sim(scope, sp, cfg["fill_rule"], cfg["min_improvement"])
            results[(scope, sp.label)] = res
            for split in ("train", "test"):
                part = res.filter(pl.col("week").is_in(cfg[f"{split}_weeks"]))
                rows.append({"variant": variant, "scope": scope, "split": split,
                             "spread": sp.label, **summarize(part, hold)})
    chosen, sensitivity, weekly = [], [], []
    for scope in scopes:
        label = choose_spread([r for r in rows if r["scope"] == scope and r["split"] == "train"])
        test = results[(scope, label)].filter(pl.col("week").is_in(cfg["test_weeks"]))
        lo, hi = boot_ci(test)
        chosen.append({"chosen_spread": label,
                       **next(r for r in rows if r["scope"] == scope and r["split"] == "test"
                              and r["spread"] == label),
                       "roi_ci_lo": lo, "roi_ci_hi": hi})
        sp = next(g for g in grid if g.label == label)
        for rule, tick in (("B", cfg["min_improvement"]), ("A", 0.001)):
            alt = sim(scope, sp, rule, tick).filter(pl.col("week").is_in(cfg["test_weeks"]))
            lo_a, hi_a = boot_ci(alt)
            sensitivity.append({"variant": variant, "scope": scope, "spread": label,
                                "fill_rule": rule, "min_improvement": tick,
                                **summarize(alt, hold), "roi_ci_lo": lo_a, "roi_ci_hi": hi_a})
        weekly.append(test.group_by("week").agg(
            pl.len().alias("rfqs"), (pl.col("won_shares") > 0).sum().alias("won"),
            pl.col("pnl").sum(), pl.col("capital").sum()).sort("week").with_columns(
            pl.lit(variant).alias("variant"), pl.lit(scope).alias("scope")))
    return rows, chosen, sensitivity, weekly


def run(config: str = "shadow_maker") -> None:
    cfg = yaml.safe_load(open(CONFIGS / f"{config}.yaml"))
    tag = "" if config == "shadow_maker" else config.removeprefix("shadow_maker")
    req, fills = load_requests(cfg)
    variants = [("uncapped", None)] + ([("capped", cfg["caps"])] if cfg.get("caps") else [])
    rows, chosen, sensitivity, weekly = [], [], [], []
    for name, caps in variants:
        r, c, s, w = evaluate(req, fills, cfg, caps, name)
        rows += r; chosen += c; sensitivity += s; weekly += w
    REPORTS.mkdir(exist_ok=True)
    grid_tbl, chosen_tbl, sens_tbl = map(pl.DataFrame, (rows, chosen, sensitivity))
    grid_tbl.write_csv(REPORTS / f"shadow_maker{tag}_grid.csv")
    chosen_tbl.write_csv(REPORTS / f"shadow_maker{tag}_chosen.csv")
    sens_tbl.write_csv(REPORTS / f"shadow_maker{tag}_sensitivity.csv")
    pl.concat(weekly).write_csv(REPORTS / f"shadow_maker{tag}_weekly.csv")
    with pl.Config(tbl_rows=60, tbl_cols=20, float_precision=3, tbl_width_chars=240):
        print(f"[{config}] fair value {cfg['fair_value']}, fill rule {cfg['fill_rule']}, "
              f"pregame_only={cfg['pregame_only']}, exclude_prop_legs={cfg.get('exclude_prop_legs', False)}, "
              f"train weeks {cfg['train_weeks']}, test weeks {cfg['test_weeks']}, caps {cfg.get('caps')}")
        print(chosen_tbl.select("variant", "scope", "chosen_spread", "rfqs_won", "share_of_volume_won",
                                "pnl", "capital_deployed", "roi_on_capital", "roi_ci_lo", "roi_ci_hi",
                                "winners_curse_per_share", "worst_week_pnl", "max_open_capital",
                                "max_open_capital_one_game"))
        print(sens_tbl.select("variant", "scope", "spread", "fill_rule", "min_improvement", "pnl",
                              "roi_on_capital", "roi_ci_lo", "roi_ci_hi", "winners_curse_per_share"))


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:] or ["shadow_maker"]:
        run(name)
