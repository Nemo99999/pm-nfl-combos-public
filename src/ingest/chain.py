"""Download and decode Polymarket Combos trades from Polygon.

download(day):  for one UTC day, list every tx that moves PositionManager tokens into/out of
                the v3 Exchange (alchemy_getAssetTransfers), fetch each receipt, keep the logs
                emitted by the Exchange / CombinatorialModule, and call getLegs() for combos
                not registered that day. Writes immutable raw shards under data/raw/chain/.
build():        decode all raw shards into data/processed/chain/*.parquet.

Run: python -m src.ingest.chain download 2026-10-25 [2026-10-26 ...]
     python -m src.ingest.chain build
"""
from __future__ import annotations

import argparse
import gzip
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from src.ingest.chain_decode import decode_get_legs, decode_receipt, get_legs_calldata
from src.ingest.rpc import RpcClient
from src.paths import PROCESSED, RAW

CHAIN_RAW = RAW / "chain"
CHAIN_OUT = PROCESSED / "chain"


def _write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.rename(path)


def _read_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def _list_transfers(rpc: RpcClient, lo: int, hi: int) -> list[dict]:
    c = rpc.cfg["contracts"]
    out: list[dict] = []
    for direction in ("fromAddress", "toAddress"):
        page_key = None
        while True:
            p = {
                "fromBlock": hex(lo),
                "toBlock": hex(hi),
                "contractAddresses": [c["position_manager"]],
                "category": ["erc1155"],
                direction: c["exchange_v3"],
                "maxCount": hex(1000),
                "withMetadata": True,
            }
            if page_key:
                p["pageKey"] = page_key
            res = rpc.call("alchemy_getAssetTransfers", [p])
            out.extend(res["transfers"])
            page_key = res.get("pageKey")
            if not page_key:
                break
    return out


def _trim_receipt(rc: dict, keep: set[str]) -> dict:
    return {
        "transactionHash": rc["transactionHash"],
        "blockNumber": rc["blockNumber"],
        "from": rc["from"],
        "to": rc["to"],
        "status": rc["status"],
        "logs": [lg for lg in rc["logs"] if lg["address"].lower() in keep],
    }


def download(day: date, force: bool = False) -> dict:
    shard = day.isoformat()
    rc_path = CHAIN_RAW / "receipts" / f"{shard}.jsonl.gz"
    if rc_path.exists() and not force:
        print(f"{shard}: already downloaded, skipping")
        return {}
    rpc = RpcClient()
    c = rpc.cfg["contracts"]
    start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    lo = rpc.block_at_or_after(int(start.timestamp()))
    hi = rpc.block_at_or_after(int((start + timedelta(days=1)).timestamp())) - 1

    tr_path = CHAIN_RAW / "transfers" / f"{shard}.jsonl.gz"
    if tr_path.exists() and not force:
        transfers = _read_jsonl_gz(tr_path)
    else:
        transfers = _list_transfers(rpc, lo, hi)
        _write_jsonl_gz(tr_path, transfers)
    txs = sorted({t["hash"] for t in transfers})

    # receipts are checkpointed one per line so an interrupted run resumes
    keep = {c["exchange_v3"].lower(), c["combinatorial_module"].lower()}
    partial = CHAIN_RAW / "_partial" / f"{shard}.jsonl"
    partial.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # truncated last line from a killed run
                continue
            done[r["transactionHash"]] = r
    todo = [h for h in txs if h not in done]
    print(f"{shard}: {len(txs)} txs, {len(done)} already fetched, {len(todo)} to fetch")
    lock = threading.Lock()
    with open(partial, "a") as fh:

        def fetch(h: str) -> None:
            r = _trim_receipt(rpc.call("eth_getTransactionReceipt", [h]), keep)
            with lock:
                fh.write(json.dumps(r) + "\n")
                done[h] = r

        with ThreadPoolExecutor(rpc.cfg["max_workers"]) as ex:
            list(ex.map(fetch, todo))
    trimmed = [done[h] for h in txs]

    # combos traded this day but registered earlier: ask the module for their legs
    decoded = [decode_receipt(r, c["exchange_v3"], c["combinatorial_module"]) for r in trimmed]
    registered = {cb["combo_condition_id"] for d in decoded for cb in d["combos"]}
    traded = {f["combo_condition_id"] for d in decoded for f in d["fills"]}
    missing = sorted(traded - registered)

    def legs_call(cond_hex: str) -> dict:
        data = get_legs_calldata(int(cond_hex, 16))
        res = rpc.call("eth_call", [{"to": c["combinatorial_module"], "data": data}, hex(hi)])
        return {"combo_condition_id": cond_hex, "block": hi, "result": res}

    with ThreadPoolExecutor(rpc.cfg["max_workers"]) as ex:
        legs_calls = list(ex.map(legs_call, missing))
    _write_jsonl_gz(CHAIN_RAW / "get_legs" / f"{shard}.jsonl.gz", legs_calls)
    _write_jsonl_gz(rc_path, trimmed)  # written last: marks the shard complete
    partial.unlink()

    run = {
        "day": shard,
        "block_lo": lo,
        "block_hi": hi,
        "n_transfers": len(transfers),
        "n_txs": len(txs),
        "n_get_legs_calls": len(missing),
        "rpc_calls": dict(rpc.calls),
        "estimated_cu": rpc.estimated_cu(),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    (CHAIN_RAW / "runs").mkdir(parents=True, exist_ok=True)
    (CHAIN_RAW / "runs" / f"{shard}.json").write_text(json.dumps(run, indent=2))
    print(json.dumps(run, indent=2))
    return run


def build() -> None:
    import yaml

    from src.paths import CONFIGS

    c = yaml.safe_load(open(CONFIGS / "chain.yaml"))["contracts"]
    fills, settlements, combos = [], [], []
    block_ts: dict[int, str] = {}
    for p in sorted((CHAIN_RAW / "transfers").glob("*.jsonl.gz")):
        for t in _read_jsonl_gz(p):
            block_ts[int(t["blockNum"], 16)] = t["metadata"]["blockTimestamp"]
    for p in sorted((CHAIN_RAW / "receipts").glob("*.jsonl.gz")):
        for rc in _read_jsonl_gz(p):
            if rc["status"] != "0x1":
                continue
            d = decode_receipt(rc, c["exchange_v3"], c["combinatorial_module"])
            fills += d["fills"]
            settlements += d["settlements"]
            combos += [{**cb, "source": "event"} for cb in d["combos"]]
    for p in sorted((CHAIN_RAW / "get_legs").glob("*.jsonl.gz")):
        for r in _read_jsonl_gz(p):
            legs = decode_get_legs(r["result"])
            combos.append(
                {
                    "tx_hash": None,
                    "block_number": r["block"],
                    "combo_condition_id": r["combo_condition_id"],
                    "legs": legs,
                    "leg_count": len(legs),
                    "source": "getLegs",
                }
            )

    CHAIN_OUT.mkdir(parents=True, exist_ok=True)
    ts = pl.DataFrame(
        {"block_number": list(block_ts), "block_time": list(block_ts.values())},
        schema={"block_number": pl.Int64, "block_time": pl.Utf8},
    ).with_columns(pl.col("block_time").str.to_datetime(time_zone="UTC"))
    f = pl.DataFrame(fills).join(ts, on="block_number", how="left")
    s = pl.DataFrame(settlements).join(ts, on="block_number", how="left")
    # one registry row per combo: prefer the registration event over a getLegs() call
    reg = (
        pl.DataFrame(combos)
        .sort(["combo_condition_id", "source"])  # "event" sorts before "getLegs"
        .unique("combo_condition_id", keep="first")
    )
    f.write_parquet(CHAIN_OUT / "combo_fills.parquet")
    s.write_parquet(CHAIN_OUT / "combo_settlements.parquet")
    reg.write_parquet(CHAIN_OUT / "combo_registry.parquet")
    print(f"fills={f.height} settlements={s.height} combos={reg.height}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("days", nargs="+", type=date.fromisoformat)
    d.add_argument("--force", action="store_true")
    sub.add_parser("build")
    a = ap.parse_args()
    if a.cmd == "download":
        for day in a.days:
            download(day, a.force)
    else:
        build()


if __name__ == "__main__":
    main()
