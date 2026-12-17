"""Rebuild a live paper trade's paper fills from its request log, in block-time order.

paper_watch.py handled the requests of each polling batch in transaction-hash order, not block order
(fixed in the watcher on 2026-11-24). Within a batch, a request could therefore be matched as the
"later" request of a signal that actually came after it (negative delay_s in paper_fills.jsonl). Live
batches cover about a minute, so few fills were affected; catch-up batches after a restart cover hours,
so many were.

This replays requests.jsonl (every NFL request the watcher saw, with its makers) sorted by block time,
with the watcher's own rules: a tradable request first paper-fills the open signals on its combo (the
shares of its makers who sold YES above the signal's price P, capped at the request's size; first later
request only, filled or not), then its own maker fills become new signals. A request in the same second
as a signal (same block, order unknown) is not counted as later; it is skipped for that signal and
reported as a tie.

Output: data/live/<name>/paper_fills_ordered.jsonl (same fields as paper_fills.jsonl)
Run: python -m src.live.rebuild_fills configs/paper/<name>.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from src.paths import ROOT


def _t(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def rebuild(cfg_path: str) -> tuple[list[dict], int]:
    cfg = json.loads(Path(cfg_path).read_text())
    d = ROOT / "data" / "live" / cfg["name"]
    books = {b: set(ws) for b, ws in cfg["wallets"].items() if isinstance(ws, list)}
    rule_books = cfg.get("rule_books", {})
    reqs = [json.loads(l) for l in open(d / "requests.jsonl")]
    reqs = list({(r["tx_hash"], r["settlement_idx"]): r for r in reqs}.values())  # a restart can re-log a request
    reqs.sort(key=lambda r: (r["block_time"], r["tx_hash"], r["settlement_idx"]))
    open_sig: dict[str, list[dict]] = {}
    out, ties = [], 0
    for r in reqs:
        if not r["tradable"]:
            continue
        cond, t = r["combo"], r["block_time"]
        keep = []
        for s in open_sig.get(cond, []):
            if s["time"] == t:
                ties += 1
                keep.append(s)
                continue
            worse = sum(m["shares"] for m in r["makers"] if m["maker_yes"] > s["P"])
            won = min(worse, r["shares"])
            out.append({**s, "later_tx": r["tx_hash"], "later_settlement_idx": r["settlement_idx"], "later_time": t,
                        "delay_s": (_t(t) - _t(s["time"])).total_seconds(), "won_shares": won, "filled": won > 0,
                        "risk": won * (1 - s["P"])})
        open_sig[cond] = keep
        for m in r["makers"]:
            risk = m["shares"] * (1 - m["maker_yes"])
            bs = [b for b, ws in books.items() if m["maker"] in ws]
            bs += [b for b, rb in rule_books.items()
                   if m["maker_yes"] < rb.get("max_P", 2) and m["maker_yes"] >= rb.get("min_P", -1)
                   and r["n_legs"] >= rb.get("min_legs", 0) and risk >= rb.get("min_risk", 0) and risk < rb.get("max_risk", float("inf"))]
            open_sig.setdefault(cond, []).append({"time": t, "seen_at": r["seen_at"], "tx_hash": r["tx_hash"], "settlement_idx": r["settlement_idx"],
                                                  "combo": cond, "maker": m["maker"], "books": bs, "P": m["maker_yes"], "shares": m["shares"],
                                                  "risk": round(risk, 4), "n_legs": r["n_legs"], "label": r["label"], "games": r["games"]})
    with open(d / "paper_fills_ordered.jsonl", "w") as f:
        for x in out:
            f.write(json.dumps(x) + "\n")
    return out, ties


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    out, ties = rebuild(ap.parse_args().config)
    print(f"{len(out)} paper fills ({sum(x['filled'] for x in out)} filled); {ties} same-second ties skipped")
