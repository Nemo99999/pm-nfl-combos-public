"""Live paper trade of the frozen copy rule (configs/paper/<name>.json) during an NFL game.

Every POLL_S seconds: read new Polygon blocks, list combo-exchange transfers (as src/ingest/chain),
decode the receipts, look up legs of unseen combos (getLegs) and their markets (Polymarket token
lookup), and label every request by its legs' game state at its block time:
  pregame   the leg's game has not kicked off (kickoffs from nfl_markets)
  halftime  Polymarket's game feed (Gamma event `period`) reports halftime for that game
  live      any other state after kickoff
A request is tradable when every leg is NFL, the requester buys YES, every leg is pregame or at
halftime, and the last leg kicks off within 14 days. A fill on a tradable request by a watched
maker is a signal (logged for every maker too, as a baseline). A signal becomes a paper fill on the
first later tradable request on the same combo, for the shares of makers there who sold YES above
the signal's price (capped at that request's size). Nothing is ever sent to Polymarket.

Outputs (append-only, one JSON per line) in data/live/<name>/:
  requests.jsonl   every all-NFL request seen: time, combo, label, legs' states, latency
  signals.jsonl    maker fills on tradable requests (watched flag per book)
  paper_fills.jsonl paper fills: signal, later request, shares, price, delay
  game_state.jsonl  each poll of the game feed (period, score, live)
  status.json      last block, lag, counts (rewritten each poll)
Run: python -m src.live.paper_watch configs/paper/paper_2026-11-12_WAS_NYG.json
"""
from __future__ import annotations

import gzip
import json
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import requests

from src.ingest.chain import _list_transfers, _trim_receipt
from src.ingest.chain_decode import decode_get_legs, decode_receipt, get_legs_calldata
from src.ingest.polymarket_markets import fetch_tokens
from src.ingest.rpc import RpcClient
from src.paths import PROCESSED, RAW, ROOT

POLL_S = 60
GAME_POLL_S = 30
# catch-up after a restart is read in chunks of at most this many blocks (~1 h of Polygon), saving state after
# each, so a run stopped mid catch-up keeps its progress (before 2026-11-26 a whole gap was one batch)
MAX_BLOCKS_PER_TICK = 1800
CONFIRMATIONS = 2
STATE_MAX_AGE_S = 180
GAMMA = "https://gamma-api.polymarket.com/events"
HALFTIME = {"HT", "HALFTIME", "HALF", "HALF TIME", "H"}
UA = {"User-Agent": "pm-nfl-combos research (course project)"}


def now() -> datetime:
    return datetime.now(timezone.utc)


def iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


class Watcher:
    def __init__(self, cfg_path: str) -> None:
        self.cfg = json.loads(Path(cfg_path).read_text())
        self.out = ROOT / "data" / "live" / self.cfg["name"]
        self.out.mkdir(parents=True, exist_ok=True)
        self.rpc = RpcClient()
        c = self.rpc.cfg["contracts"]
        self.exchange, self.module = c["exchange_v3"], c["combinatorial_module"]
        self.keep = {self.exchange.lower(), self.module.lower()}
        self.books = {k: set(v) for k, v in self.cfg["wallets"].items() if isinstance(v, list)}
        # books defined by the trade, not the wallet: {name: {max_P, min_P, min_legs, min_risk, max_risk}}
        self.rule_books = self.cfg.get("rule_books", {})
        self.start, self.end = [datetime.fromisoformat(x.replace("Z", "+00:00")) for x in self.cfg["watch_window_utc"]]
        self.max_days = self.cfg["universe"]["max_days_to_last_kickoff"]
        state = self.out / "state.json"
        st = json.loads(state.read_text()) if state.exists() else {}
        self.last_block = st.get("last_block")
        self.open_signals: dict[str, list[dict]] = st.get("open_signals", {})
        self.counts = st.get("counts", {"requests": 0, "nfl_requests": 0, "tradable": 0, "signals": 0, "watched_signals": 0, "paper_fills": 0})
        self.legs = self._known_legs()
        self.tokens = self._known_tokens()
        self.kick: dict[str, datetime] = {}
        self.game_of: dict[str, str] = {}
        self.slug_of_game: dict[str, str] = {}
        self._load_markets()
        self.state_by_game: dict[str, dict] = {}
        gs = self.out / "game_state.jsonl"   # after a restart, label the gap with the polls already logged
        if gs.exists():
            for line in gs.read_text().splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                h = self.state_by_game.setdefault(rec.get("game_id"), {"history": []})
                h["history"].append(rec)
                h["last"] = rec
        self.last_game_poll = datetime(1970, 1, 1, tzinfo=timezone.utc)
        self.last_market_refresh = now()

    # ---------- reference data ----------
    def _known_legs(self) -> dict[str, list[str]]:
        reg = pl.read_parquet(PROCESSED / "chain" / "combo_registry.parquet", columns=["combo_condition_id", "legs"])
        return dict(zip(reg["combo_condition_id"].to_list(), reg["legs"].to_list()))

    def _known_tokens(self) -> dict[str, dict]:
        out = {}
        for p in sorted((RAW / "polymarket" / "tokens").glob("*.jsonl.gz")):
            with gzip.open(p, "rt") as f:
                for line in f:
                    r = json.loads(line)
                    out[r["token_id"]] = r
        return out

    def _load_markets(self) -> None:
        mk = pl.read_parquet(PROCESSED / "nfl_markets.parquet", columns=["condition_id", "game_id", "kickoff_utc"]).unique("condition_id")
        self.kick = dict(zip(mk["condition_id"].to_list(), mk["kickoff_utc"].to_list()))
        self.game_of = dict(zip(mk["condition_id"].to_list(), mk["game_id"].to_list()))
        ev = RAW / "polymarket" / "nfl_events"
        g = pl.read_parquet(PROCESSED / "nfl_games.parquet", columns=["game_id", "kickoff_utc"])
        gk = dict(zip(g["game_id"].to_list(), g["kickoff_utc"].to_list()))
        for gid, k in gk.items():
            if k is None or not (now() - timedelta(hours=8) <= k <= now() + timedelta(hours=12)):
                continue
            for p in ev.glob(f"nfl-*-{k:%Y-%m-%d}.json"):
                e = json.loads(p.read_text())
                e = e[0] if isinstance(e, list) and e else e
                cids = {m.get("conditionId") for m in (e.get("markets") or [])}
                if any(self.game_of.get(c) == gid for c in cids):
                    self.slug_of_game[gid] = e["slug"]

    def _refresh_markets(self) -> None:
        from src.ingest.nfl_markets import run as refresh
        try:
            refresh()
            self._load_markets()
        except Exception as e:  # keep watching on the old catalogue
            self._log("errors.jsonl", {"at": iso(now()), "where": "nfl_markets", "error": repr(e)})
        self.last_market_refresh = now()

    def _poll_games(self) -> None:
        for gid, slug in self.slug_of_game.items():
            try:
                r = requests.get(GAMMA, params={"slug": slug}, headers=UA, timeout=30)
                r.raise_for_status()
                e = r.json()[0]
                rec = {"at": iso(now()), "game_id": gid, "slug": slug, "period": e.get("period"), "score": e.get("score"),
                       "elapsed": e.get("elapsed"), "live": e.get("live"), "ended": e.get("ended")}
            except Exception as ex:
                rec = {"at": iso(now()), "game_id": gid, "slug": slug, "error": repr(ex)}
            self._log("game_state.jsonl", rec)
            hist = self.state_by_game.setdefault(gid, {"history": []})
            hist["history"].append(rec)
            hist["last"] = rec
        self.last_game_poll = now()

    def _game_label(self, gid: str | None, cond: str, t: datetime) -> str:
        k = self.kick.get(cond)
        if k is None:
            return "unknown"
        if t < k:
            return "pregame"
        hist = self.state_by_game.get(gid, {}).get("history", [])
        # the latest poll at or before t (polls are ~30 s apart; requests are labelled as they arrive)
        prior = [h for h in hist if h.get("at") and h["at"] <= iso(t + timedelta(seconds=GAME_POLL_S)) and "period" in h]
        if prior:
            # a poll older than STATE_MAX_AGE_S says nothing about t (the feed was down, e.g. between watcher runs):
            # before 2026-11-26 a stale halftime poll labelled the rest of the game "halftime" (tradable)
            if iso(t - timedelta(seconds=STATE_MAX_AGE_S)) > prior[-1]["at"]:
                return "unknown"
            per = str(prior[-1].get("period") or "").strip().upper()
            if per in HALFTIME:
                return "halftime"
        return "live"

    # ---------- chain ----------
    def _legs_of(self, combos: set[str], block: int) -> None:
        need = [c for c in combos if c not in self.legs]
        for cond in need:
            res = self.rpc.call("eth_call", [{"to": self.module, "data": get_legs_calldata(int(cond, 16))}, hex(block)])
            self.legs[cond] = decode_get_legs(res)
        toks = sorted({t for c in combos for t in self.legs.get(c, []) if t not in self.tokens or not self.tokens[t].get("condition_id")})
        if toks:
            out = RAW / "polymarket" / "tokens" / f"live_{now():%Y%m%dT%H%M%SZ}.jsonl.gz"
            for r in fetch_tokens(toks, out):
                self.tokens[r["token_id"]] = r

    def _log(self, name: str, rec: dict) -> None:
        with open(self.out / name, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def _save(self, lag: float | None) -> None:
        (self.out / "state.json").write_text(json.dumps({"last_block": self.last_block, "open_signals": self.open_signals,
                                                         "counts": self.counts}, default=str))
        (self.out / "status.json").write_text(json.dumps({"at": iso(now()), "last_block": self.last_block, "lag_s": lag,
                                                          "counts": self.counts, "games": {g: s.get("last") for g, s in self.state_by_game.items()}},
                                                         default=str, indent=1))

    def tick(self) -> bool:
        """Read the next chunk of blocks; return True while still behind the chain head."""
        head = self.rpc.block_number() - CONFIRMATIONS
        if self.last_block is None:
            self.last_block = self.rpc.block_at_or_after(int(self.start.timestamp())) - 1
        if head <= self.last_block:
            return False
        lo = self.last_block + 1
        hi = min(head, lo + MAX_BLOCKS_PER_TICK - 1)
        transfers = _list_transfers(self.rpc, lo, hi)
        btime = {int(t["blockNum"], 16): t["metadata"]["blockTimestamp"] for t in transfers}
        txs = sorted({t["hash"] for t in transfers})
        decoded = []
        for h in txs:
            rc = _trim_receipt(self.rpc.call("eth_getTransactionReceipt", [h]), self.keep)
            if rc["status"] != "0x1":
                continue
            d = decode_receipt(rc, self.exchange, self.module)
            for cb in d["combos"]:
                self.legs.setdefault(cb["combo_condition_id"], cb["legs"])
            decoded.append(d)
        combos = {f["combo_condition_id"] for d in decoded for f in d["fills"]}
        self._legs_of(combos, hi)
        seen_at = now()
        # every request of the batch in block order (not transaction-hash order): a request must never be
        # matched as the "later" request of a signal from a later block (bug before 2026-11-24)
        by_req: dict[tuple, list[dict]] = {}
        for d in decoded:
            for f in d["fills"]:
                if f.get("settlement_idx") is None:
                    continue
                by_req.setdefault((f["tx_hash"], f["settlement_idx"]), []).append(f)
        for (tx, si), fills in sorted(by_req.items(), key=lambda kv: (kv[1][0]["block_number"], kv[0][0], kv[0][1])):
            self._request(tx, si, fills, btime, seen_at)
        self.last_block = hi
        newest = max((datetime.fromisoformat(v.replace("Z", "+00:00")) for v in btime.values()), default=None)
        self._save((seen_at - newest).total_seconds() if newest else None)
        return hi < head

    def _request(self, tx: str, si: int, fills: list[dict], btime: dict, seen_at: datetime) -> None:
        self.counts["requests"] += 1
        taker = next((f for f in fills if f["is_taker_side"]), None)
        if taker is None:
            return
        cond = taker["combo_condition_id"]
        t = datetime.fromisoformat(btime[taker["block_number"]].replace("Z", "+00:00"))
        legs = self.legs.get(cond) or []
        toks = [self.tokens.get(x, {}) for x in legs]
        if not legs or not all(str(x.get("event_slug") or "").startswith("nfl-") for x in toks):
            return
        self.counts["nfl_requests"] += 1
        states = [self._game_label(self.game_of.get(x.get("condition_id")), x.get("condition_id"), t) for x in toks]
        kicks = [self.kick.get(x.get("condition_id")) for x in toks]
        last_kick = max((k for k in kicks if k is not None), default=None)
        yes = taker["outcome_index"] == 0
        tradable = (yes and all(s in ("pregame", "halftime") for s in states) and last_kick is not None
                    and (last_kick - t).total_seconds() / 86400 <= self.max_days)
        label = "pregame" if all(s == "pregame" for s in states) else "halftime" if all(s in ("pregame", "halftime") for s in states) else (
            "unknown" if "unknown" in states else "live")
        makers = [f for f in fills if not f["is_taker_side"]]
        req = {"block_time": iso(t), "seen_at": iso(seen_at), "latency_s": round((seen_at - t).total_seconds(), 1), "tx_hash": tx,
               "settlement_idx": si, "combo": cond, "n_legs": len(legs), "requester_yes": yes, "label": label, "states": states,
               "games": sorted({self.game_of.get(x.get("condition_id")) or "?" for x in toks}), "tradable": tradable,
               "shares": taker["shares"], "makers": [{"maker": f["maker"], "maker_yes": round(1 - f["price"], 6), "shares": f["shares"]} for f in makers]}
        self._log("requests.jsonl", req)
        if not tradable:
            return
        self.counts["tradable"] += 1
        # 1) this request may paper-fill earlier signals on the same combo
        still = []
        for s in self.open_signals.get(cond, []):
            worse = sum(m["shares"] for m in req["makers"] if m["maker_yes"] > s["P"])
            won = min(worse, req["shares"])
            pf = {**s, "later_tx": tx, "later_settlement_idx": si, "later_time": iso(t), "delay_s": (t - datetime.fromisoformat(s["time"].replace("Z", "+00:00"))).total_seconds(),
                  "won_shares": won, "filled": won > 0, "risk": won * (1 - s["P"])}
            self._log("paper_fills.jsonl", pf)
            if won > 0:
                self.counts["paper_fills"] += 1
        if cond in self.open_signals:
            self.open_signals[cond] = still  # first later request only, filled or not
        # 2) this request's own maker fills are new signals
        for m in req["makers"]:
            books = [b for b, ws in self.books.items() if m["maker"] in ws]
            risk = m["shares"] * (1 - m["maker_yes"])
            books += [b for b, r in self.rule_books.items() if self._rule_match(r, m["maker_yes"], len(legs), risk)]
            sig = {"time": iso(t), "seen_at": iso(seen_at), "tx_hash": tx, "settlement_idx": si, "combo": cond, "maker": m["maker"], "books": books,
                   "P": m["maker_yes"], "shares": m["shares"], "risk": round(risk, 4), "n_legs": len(legs), "label": label, "games": req["games"]}
            self._log("signals.jsonl", sig)
            self.open_signals.setdefault(cond, []).append(sig)
            self.counts["signals"] += 1
            if books:
                self.counts["watched_signals"] += 1

    @staticmethod
    def _rule_match(r: dict, p: float, n_legs: int, risk: float) -> bool:
        return (p < r.get("max_P", 2) and p >= r.get("min_P", -1) and n_legs >= r.get("min_legs", 0)
                and risk >= r.get("min_risk", 0) and risk < r.get("max_risk", float("inf")))

    def run(self) -> None:
        print(f"watching {self.start:%m-%d %H:%M}-{self.end:%m-%d %H:%M} UTC; games polled: {self.slug_of_game}", flush=True)
        while now() < self.end:
            t0 = now()
            behind = False
            try:
                if (now() - self.last_game_poll).total_seconds() >= GAME_POLL_S:
                    self._poll_games()
                if (now() - self.last_market_refresh).total_seconds() >= 3600:
                    self._refresh_markets()
                behind = self.tick()
                print(f"{iso(now())} block {self.last_block} {json.dumps(self.counts)} "
                      f"{ {g: (s.get('last') or {}).get('period') for g, s in self.state_by_game.items()} }", flush=True)
            except Exception:
                self._log("errors.jsonl", {"at": iso(now()), "error": traceback.format_exc()[-2000:]})
                print(f"{iso(now())} error (logged), retrying", flush=True)
            # game feed every 30 s between chain polls (no wait while catching up)
            while not behind and (now() - t0).total_seconds() < POLL_S:
                time.sleep(5)
                if (now() - self.last_game_poll).total_seconds() >= GAME_POLL_S:
                    try:
                        self._poll_games()
                    except Exception:
                        pass
        print("watch window over", flush=True)


if __name__ == "__main__":
    Watcher(sys.argv[1]).run()
