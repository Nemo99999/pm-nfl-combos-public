"""Score a live paper trade (src/live/paper_watch.py) after its games: settle each paper fill's combo
from its legs' resolved prices and compute P&L per book.

Legs: the combo registry, else getLegs on chain. Leg results: a fresh Polymarket token lookup
(fetch_tokens, saved as data/raw/polymarket/tokens/settle_<time>.jsonl.gz); a leg pays 1 or 0 once
resolved. The requester bought YES on every leg, so the combo's YES settles 0 as soon as any leg
resolves 0, 1 when every leg resolves 1, and is open otherwise.
Sizing (config `sizing`): flat stake at risk per filled paper fill, capped by the fill's room
(won_shares x (1 - P)) and by the book's weekly cap of new risk, in time order (open fills use the
cap too). Also scored without the cap (every paper fill at the flat stake), as a larger sample. P&L = stake x (P - YES settlement) / (1 - P).
Outputs: data/live/<name>/scored_fills.csv, scored_books.csv
Run: python -m src.live.score_paper configs/paper/<name>.json --stake 50 --bankroll 10000 --week-cap 0.2
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from src.ingest.chain_decode import decode_get_legs, get_legs_calldata
from src.ingest.polymarket_markets import fetch_tokens
from src.ingest.rpc import RpcClient
from src.paths import PROCESSED, RAW, ROOT


def _legs(combos: set[str]) -> dict[str, list[str]]:
    reg = pl.read_parquet(PROCESSED / "chain" / "combo_registry.parquet", columns=["combo_condition_id", "legs"])
    known = dict(zip(reg["combo_condition_id"].to_list(), reg["legs"].to_list()))
    out = {c: known[c] for c in combos if c in known}
    need = [c for c in combos if c not in out]
    if need:
        rpc = RpcClient()
        module = rpc.cfg["contracts"]["combinatorial_module"]
        for c in need:
            out[c] = decode_get_legs(rpc.call("eth_call", [{"to": module, "data": get_legs_calldata(int(c, 16))}, "latest"]))
    return out


def _settle(legs: list[str], tok: dict[str, dict]) -> float | None:
    vals = []
    for t in legs:
        r = tok.get(t) or {}
        vals.append(float(r["final_price"]) if r.get("resolved") and r.get("final_price") is not None else None)
    if any(v is not None and v < 0.5 for v in vals):
        return 0.0
    if all(v is not None for v in vals):
        return 1.0
    return None


def run(cfg_path: str, stake: float, bankroll: float, week_cap: float) -> None:
    cfg = json.loads(Path(cfg_path).read_text())
    d = ROOT / "data" / "live" / cfg["name"]
    pf = [json.loads(l) for l in open(d / "paper_fills.jsonl")]
    filled = [f for f in pf if f["filled"]]
    combos = {f["combo"] for f in filled}
    legs = _legs(combos)
    toks = sorted({t for c in combos for t in legs[c]})
    rows = fetch_tokens(toks, RAW / "polymarket" / "tokens" / f"settle_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl.gz")
    tok = {r["token_id"]: r for r in rows}
    kick = pl.read_parquet(PROCESSED / "nfl_markets.parquet", columns=["condition_id", "kickoff_utc"]).unique("condition_id")
    kick = dict(zip(kick["condition_id"].to_list(), kick["kickoff_utc"].to_list()))
    recs = []
    for f in filled:
        lg = legs[f["combo"]]
        ks = [kick.get((tok.get(t) or {}).get("condition_id")) for t in lg]
        recs.append({"time": f["time"], "later_time": f["later_time"], "label": f["label"], "books": f["books"], "maker": f["maker"],
                     "combo": f["combo"], "n_legs": len(lg), "P": f["P"], "room": f["risk"], "yes": _settle(lg, tok),
                     "last_kickoff": max((k for k in ks if k is not None), default=None), "games": ",".join(f["games"])})
    books = ["every_maker", *[b for b in cfg["wallets"] if isinstance(cfg["wallets"][b], list)], *cfg.get("rule_books", {})]
    books = list(dict.fromkeys(books))
    out, summ = [], []
    for capped, b in [(c, b) for c in (True, False) for b in books]:
        budget = week_cap * bankroll if capped else float("inf")
        for r in sorted((r for r in recs if b in r["books"] or b == "every_maker"), key=lambda r: r["later_time"]):
            s = min(stake, r["room"], budget)
            if s <= 0:
                continue
            budget -= s
            pnl = None if r["yes"] is None else s * (r["P"] - r["yes"]) / (1 - r["P"])
            out.append({"book": b, "capped": capped, **{k: v for k, v in r.items() if k != "books"}, "stake": round(s, 2),
                        "pnl": None if pnl is None else round(pnl, 2)})
    sf = pl.DataFrame(out, infer_schema_length=None)
    for (b, capped), g in sf.group_by("book", "capped", maintain_order=True):
        for lab in ("all", "pregame", "halftime"):
            x = g if lab == "all" else g.filter(pl.col("label") == lab)
            st = x.filter(pl.col("pnl").is_not_null())
            summ.append({"book": b, "weekly_cap": capped, "window": lab, "paper_fills": x.height, "settled": st.height, "open": x.height - st.height,
                         "staked_settled": round(float(st["stake"].sum()), 2), "pnl": round(float(st["pnl"].sum()), 2),
                         "ret_per_risk": float(st["pnl"].sum() / st["stake"].sum()) if st.height else None,
                         "won": int((st["pnl"] > 0).sum()), "staked_open": round(float(x.filter(pl.col("pnl").is_null())["stake"].sum()), 2)})
    sf.write_csv(d / "scored_fills.csv")
    sm = pl.DataFrame(summ)
    sm.write_csv(d / "scored_books.csv")
    pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(200)
    print(sm.filter(pl.col("paper_fills") > 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--stake", type=float, default=50)
    ap.add_argument("--bankroll", type=float, default=10_000)
    ap.add_argument("--week-cap", type=float, default=0.2)
    a = ap.parse_args()
    run(a.config, a.stake, a.bankroll, a.week_cap)
