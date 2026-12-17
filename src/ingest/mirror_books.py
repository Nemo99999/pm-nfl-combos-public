"""Historical NFL order books from the PendulumFlow archive (v3), cut to NFL markets.

pmxt's own archive ends 2026-08-10. archive.pendulumflow.com mirrors it and, from
2026-08-18, publishes its own multi-machine capture of the Polymarket CLOB market feed
(`v3/`): one Parquet file per UTC hour with book snapshots, price changes, best bid/ask
and trades for every market (~1-2 GB per hour); from 2026-10-27, `v3.1/` splits each hour by
category (fetch_hour_v31). Licence CC BY-NC 4.0, credit pendulumflow. Checks against independent sources: `docs/data_sources.md`.

Files are sorted by event type then market, so NFL rows cannot be range-read; each needed
hour is downloaded whole, verified against the archive's SHA256SUMS, filtered to the
condition ids in `nfl_markets` with venue time before that game's kickoff (pregame only),
and deleted. Only hours around pregame decision times are
taken: for every kickoff K and offset o in OFFSETS, the hour containing K - o and the hour
before it (book snapshots of thin markets can be ~20 min apart).

Raw:  data/raw/pendulumflow/v3_nfl/<YYYY-MM-DDTHH>.parquet  (every column, pregame NFL rows)
      data/raw/pendulumflow/manifest.jsonl  (hour, url, sha256, rows_total, rows_nfl)
      --mode halftime: data/raw/pendulumflow/v3_nfl_halftime/<hour>.parquet, game-line markets
      (HT_TYPES) of each game from 20 min before its halftime to 15 min after the second-half
      kickoff (src/features/halftime.py)
Run:  python -m src.ingest.mirror_books [--until 2026-10-28] [--workers 2] [--mode halftime]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from src.ingest.book_snapshots import OFFSETS
from src.paths import PROCESSED, RAW

pa.set_memory_pool(pa.system_memory_pool())  # returns freed memory to the OS between hours

SUMS_URL = "https://archive.pendulumflow.com/v3/SHA256SUMS.txt"
FILE_URL = "https://dl.pendulumflow.com/v3/{d}/{h}/{d}T{h}.parquet"
V31_URL = "https://dl.pendulumflow.com/v3.1/{d}/{h}/{f}"   # v3.1 (2026-10-27 onward): per-category files
V31_START = datetime(2026, 10, 27, tzinfo=timezone.utc)
HEADERS = {"User-Agent": "pm-nfl-combos research (course project)"}
OUT = RAW / "pendulumflow" / "v3_nfl"
TMP = RAW / "pendulumflow" / "tmp"
MANIFEST = RAW / "pendulumflow" / "manifest.jsonl"
HT_OUT = RAW / "pendulumflow" / "v3_nfl_halftime"   # --mode halftime: rows around each halftime
HT_BEFORE, HT_AFTER = timedelta(minutes=20), timedelta(minutes=15)
HT_TYPES = ["moneyline", "spreads", "totals", "second_half_moneyline", "second_half_spreads", "second_half_totals"]


def needed_hours(kickoffs: list[datetime]) -> list[datetime]:
    hours = set()
    for k in kickoffs:
        for o in OFFSETS:
            h = (k - o).replace(minute=0, second=0, microsecond=0)
            hours |= {h, h - timedelta(hours=1)}
    return sorted(hours)


def checksums() -> dict[str, str]:
    r = requests.get(SUMS_URL, headers=HEADERS, timeout=120)
    r.raise_for_status()
    out = {}
    for line in r.text.splitlines():
        if line.endswith(".parquet"):
            digest, name = line.split()
            out[name.rsplit("/", 1)[-1].removesuffix(".parquet")] = digest
    return out


def _download(url: str, path, digest: str) -> None:
    for attempt in range(6):
        try:
            h = hashlib.sha256()
            with requests.get(url, headers=HEADERS, stream=True, timeout=120) as r:
                if r.status_code in (429, 503):
                    raise requests.ConnectionError(f"HTTP {r.status_code}")
                r.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk)
                        h.update(chunk)
            if h.hexdigest() == digest:
                return
            print(f"{path.name}: checksum mismatch, retrying")
        except requests.RequestException as e:
            print(f"{path.name}: {e}, retrying")
        time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(f"download failed: {url}")


def window_mask(t: pa.Table, markets: pa.Array, lo: pa.Array, hi: pa.Array) -> pa.Array:
    """NFL market rows whose venue time is inside that market's [lo, hi) window."""
    idx = pc.index_in(t["market"], value_set=markets)
    ts = t["timestamp"]
    return pc.fill_null(pc.and_(pc.greater_equal(ts, pc.take(lo, idx)), pc.less(ts, pc.take(hi, idx))), False)


def pregame_mask(t: pa.Table, markets: pa.Array, kickoffs: pa.Array) -> pa.Array:
    """NFL market rows whose venue time is before that market's game kicks off."""
    idx = pc.index_in(t["market"], value_set=markets)
    kick = pc.take(kickoffs, idx)
    return pc.fill_null(pc.less(t["timestamp"], kick), False)


def fetch_hour(hour: datetime, digest: str, markets: pa.Array, kickoffs: pa.Array,
               lo: pa.Array | None = None, out=None) -> dict:
    """Download one hour, keep NFL rows before kickoff (or inside [lo, kickoffs) when lo is given)."""
    out = out or OUT
    key = f"{hour:%Y-%m-%dT%H}"
    url = FILE_URL.format(d=f"{hour:%Y-%m-%d}", h=f"{hour:%H}")
    tmp = TMP / f"{key}.parquet"
    _download(url, tmp, digest)
    pf = pq.ParquetFile(tmp)
    part = out / f"{key}.parquet.part"
    rows = 0
    # stream row group by row group: in-play hours hold ~40M NFL rows, too many to concatenate
    with pq.ParquetWriter(part, pf.schema_arrow, compression="zstd") as w:
        for i in range(pf.metadata.num_row_groups):
            cols = pf.read_row_group(i, columns=["market", "timestamp"])
            mask = (pregame_mask(cols, markets, kickoffs) if lo is None else window_mask(cols, markets, lo, kickoffs))
            if not pc.any(mask).as_py():
                continue
            t = pf.read_row_group(i).filter(mask)
            w.write_table(t)
            rows += t.num_rows
    part.rename(out / f"{key}.parquet")
    rec = {"hour": key, "url": url, "sha256": digest, "rows_total": pf.metadata.num_rows,
           "rows_nfl": rows}
    tmp.unlink()
    return rec


def run(until: datetime, workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    for stale in TMP.glob("*.parquet"):
        stale.unlink()
    nfl = pl.read_parquet(PROCESSED / "nfl_markets.parquet")
    per_market = nfl.group_by("condition_id").agg(pl.col("kickoff_utc").first())
    markets = pa.array([bytes.fromhex(c[2:]) for c in per_market["condition_id"].to_list()], pa.binary())
    kick_ts = pa.array(per_market["kickoff_utc"].to_list(), pa.timestamp("ms", tz="UTC"))
    kickoffs = nfl.filter(pl.col("kickoff_utc") < until)["kickoff_utc"].unique().to_list()
    sums = checksums()
    # v3 where it has the hour; v3.1 (2026-10-27 on, one hour at a time: the archive asks for
    # polite downloads) for the hours after v3 stopped
    todo = [h for h in needed_hours(kickoffs)
            if h + timedelta(hours=1) <= until and not (OUT / f"{h:%Y-%m-%dT%H}.parquet").exists()]
    missing = [h for h in todo if f"{h:%Y-%m-%dT%H}" not in sums and h < V31_START]
    if missing:
        print(f"not in archive: {[f'{h:%Y-%m-%dT%H}' for h in missing]}")
    todo = [h for h in todo if h not in missing]
    complement = complement_tokens(nfl)

    def get(h):
        k = f"{h:%Y-%m-%dT%H}"
        if k in sums:
            return fetch_hour(h, sums[k], markets, kick_ts)
        return fetch_hour_v31(h, markets, kick_ts, complement)

    print(f"{len(todo)} hours to fetch ({sum(f'{h:%Y-%m-%dT%H}' not in sums for h in todo)} from v3.1)", flush=True)
    with ThreadPoolExecutor(workers) as ex, open(MANIFEST, "a") as man:
        for rec in ex.map(get, todo):
            man.write(json.dumps(rec) + "\n")
            man.flush()
            print(f"{rec['hour']}: {rec['rows_nfl']:,} NFL rows of {rec['rows_total']:,}", flush=True)


def v31_manifest(hour: datetime) -> dict | None:
    """The hour's v3.1 manifest, or None if the hour is not published (yet)."""
    r = requests.get(V31_URL.format(d=f"{hour:%Y-%m-%d}", h=f"{hour:%H}", f=f"{hour:%Y-%m-%dT%H}.manifest.json"),
                     headers=HEADERS, timeout=120)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def v31_units(man: dict, sub_tag: str = "nfl") -> list[tuple[dict, dict]]:
    """(lean, provenance) file pairs that hold this sub_tag's rows: its own split-out unit if the hour
    has one, else every part of the sports category's main unit (manifest names files; never guess)."""
    files = [f for f in man["files"] if f.get("category") == "sports" and f["role"] in ("lean", "provenance")]
    own = [f for f in files if f.get("sub_tag") == sub_tag]
    files = own or [f for f in files if not f.get("sub_tag")]
    lean = sorted((f for f in files if f["role"] == "lean"), key=lambda f: f.get("part") or 0)
    prov = {f.get("part"): f for f in files if f["role"] == "provenance"}
    return [(f, prov[f.get("part")]) for f in lean]


def _v31_to_v3(t: pl.DataFrame, complement: dict[bytes, bytes]) -> pl.DataFrame:
    """v3.1 lean+provenance rows -> v3 columns, plus the mirror-image rows v3.1 drops (rebuilt per
    archive.pendulumflow.com/formats/v3-to-v31: complement token, 1-price, opposite side/book side)."""
    one = pl.lit(1).cast(pl.Decimal(9, 4))
    flip = pl.element().struct
    t = t.with_columns(
        (pl.col("timestamp").cast(pl.Datetime("us", "UTC")) + pl.duration(milliseconds=pl.col("recv_lag_ms"))).alias("timestamp_received"),
        pl.when(pl.col("event_type") != "best_bid_ask").then(None)
        .when(pl.col("spread_differs")).then(pl.col("spread_raw"))
        .otherwise(pl.col("best_ask") - pl.col("best_bid")).cast(pl.Decimal(9, 4)).alias("spread"))
    twin = t.filter(pl.col("mirror_dropped")).with_columns(
        pl.col("asset_id").replace_strict(complement, default=None).alias("asset_id"),
        (pl.col("sequence").cast(pl.Int64) + pl.col("twin_seq_delta")).cast(pl.UInt64).alias("sequence"),
        (pl.col("timestamp_received") + pl.duration(microseconds=pl.col("twin_recv_delta_ns") // 1000)).alias("timestamp_received"),
        pl.col("twin_arrival_skew").alias("arrival_skew"),
        (one - pl.col("price")).cast(pl.Decimal(9, 4)).alias("price"),
        pl.when(pl.col("side") == "BUY").then(pl.lit("SELL")).when(pl.col("side") == "SELL").then(pl.lit("BUY")).alias("side"),
        (one - pl.col("best_ask")).cast(pl.Decimal(9, 4)).alias("best_bid"),
        (one - pl.col("best_bid")).cast(pl.Decimal(9, 4)).alias("best_ask"),
        pl.col("asks").list.eval(pl.struct((one - flip.field("price")).cast(pl.Decimal(9, 4)).alias("price"), flip.field("size"))).alias("bids"),
        pl.col("bids").list.eval(pl.struct((one - flip.field("price")).cast(pl.Decimal(9, 4)).alias("price"), flip.field("size"))).alias("asks"))
    missing = twin.filter(pl.col("asset_id").is_null()).height
    if missing:
        raise RuntimeError(f"{missing} mirrored rows have no complement token in nfl_markets")
    return pl.concat([t, twin.select(t.columns)])


def fetch_hour_v31(hour: datetime, markets: pa.Array, kickoffs: pa.Array, complement: dict[bytes, bytes],
                   lo: pa.Array | None = None, out=None) -> dict:
    """fetch_hour for a v3.1 hour: sports unit(s) from the manifest, provenance joined row for row,
    mirrored token rows rebuilt, written in the v3 extract schema so downstream code is unchanged."""
    out = out or OUT
    key = f"{hour:%Y-%m-%dT%H}"
    man = v31_manifest(hour)
    if man is None:
        raise RuntimeError(f"{key}: no v3.1 manifest")
    units = v31_units(man)
    if not units:
        raise RuntimeError(f"{key}: manifest lists no sports files")
    schema = pq.ParquetFile(next(OUT.glob("*.parquet"))).schema_arrow   # a v3 extract: the target schema
    part, rows, rows_total, w = out / f"{key}.parquet.part", 0, 0, None
    for lean_f, prov_f in units:
        paths = []
        for f in (lean_f, prov_f):
            p = TMP / f["file"]
            _download(V31_URL.format(d=f"{hour:%Y-%m-%d}", h=f"{hour:%H}", f=f["file"]), p, f["sha256"])
            paths.append(p)
        lean, prov = pq.ParquetFile(paths[0]), pq.ParquetFile(paths[1])
        rows_total += lean.metadata.num_rows
        # one row group at a time: a Sunday halftime hour holds ~10M+ NFL rows, too many to hold at once
        for i in range(lean.metadata.num_row_groups):
            cols = lean.read_row_group(i, columns=["market", "timestamp", "row_ordinal"])
            cols = cols.set_column(0, "market", pc.cast(cols["market"], pa.binary()))
            mask = (pregame_mask(cols, markets, kickoffs) if lo is None else window_mask(cols, markets, lo, kickoffs))
            if not pc.any(mask).as_py():
                continue
            lt = lean.read_row_group(i).filter(mask)
            pt = prov.read_row_group(i).filter(mask)    # the provenance file is row-aligned with its lean file
            if not pc.all(pc.equal(lt["row_ordinal"], pt["row_ordinal"])).as_py():
                raise RuntimeError(f"{key}: provenance not row-aligned in row group {i}")
            for c in ("market", "asset_id", "event_type"):
                lt = lt.set_column(lt.schema.get_field_index(c), c,
                                   pc.cast(lt[c], pa.string() if c == "event_type" else pa.binary()))
            d = _v31_to_v3(pl.concat([pl.from_arrow(lt), pl.from_arrow(pt.drop(["row_ordinal"]))], how="horizontal"),
                           complement)
            tbl = d.select([f.name for f in schema]).to_arrow()
            tbl = pa.table([pc.cast(tbl[f.name], f.type) for f in schema], schema=schema)
            w = w or pq.ParquetWriter(part, schema, compression="zstd")
            w.write_table(tbl)
            rows += tbl.num_rows
            del lt, pt, d, tbl
        for p in paths:
            p.unlink()
    if w:
        w.close()
        part.rename(out / f"{key}.parquet")
    return {"hour": key, "url": V31_URL.format(d=f"{hour:%Y-%m-%d}", h=f"{hour:%H}", f=f"{key}.manifest.json"),
            "format": "v3.1", "files": [f["file"] for u in units for f in u], "sha256": [f["sha256"] for u in units for f in u],
            "rows_total": rows_total, "rows_nfl": rows}


def complement_tokens(nfl: pl.DataFrame) -> dict[bytes, bytes]:
    """Each NFL token's other outcome (binary token ids), for rebuilding v3.1's dropped mirror rows."""
    t = nfl.select("condition_id", "outcome_idx",
                   pl.col("token_id").map_elements(lambda x: int(x).to_bytes(32, "big"), return_dtype=pl.Binary).alias("tok"))
    a = t.filter(pl.col("outcome_idx") == 0).join(t.filter(pl.col("outcome_idx") == 1), on="condition_id", suffix="_1")
    return {**dict(zip(a["tok"].to_list(), a["tok_1"].to_list())), **dict(zip(a["tok_1"].to_list(), a["tok"].to_list()))}


def run_halftime(workers: int) -> None:
    """Hours around each played game's halftime; rows from HT_BEFORE before halftime to HT_AFTER after."""
    from src.features.halftime import windows
    HT_OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    nfl = pl.read_parquet(PROCESSED / "nfl_markets.parquet").filter(
        pl.col("family") == "game", pl.col("market_type").is_in(HT_TYPES))
    w = windows().with_columns((pl.col("ht_start") - HT_BEFORE).alias("lo"), (pl.col("ht_end") + HT_AFTER).alias("hi"))
    per_market = nfl.select("condition_id", "game_id").unique("condition_id").join(w, on="game_id")
    markets = pa.array([bytes.fromhex(c[2:]) for c in per_market["condition_id"].to_list()], pa.binary())
    lo = pa.array(per_market["lo"].to_list(), pa.timestamp("ms", tz="UTC"))
    hi = pa.array(per_market["hi"].to_list(), pa.timestamp("ms", tz="UTC"))
    hours = set()
    for a_, b_ in zip(w["lo"].to_list(), w["hi"].to_list()):
        h = a_.replace(minute=0, second=0, microsecond=0)
        while h < b_:
            hours.add(h)
            h += timedelta(hours=1)
    hours = sorted(hours)
    sums = checksums()
    now = datetime.now(timezone.utc)
    # v3 where it has the hour; v3.1 (one hour at a time: the archive asks for polite downloads) after
    todo = [h for h in hours if not (HT_OUT / f"{h:%Y-%m-%dT%H}.parquet").exists()
            and (f"{h:%Y-%m-%dT%H}" in sums or (h >= V31_START and h + timedelta(hours=1) <= now))]
    complement = complement_tokens(nfl)

    def get(h):
        k = f"{h:%Y-%m-%dT%H}"
        if k in sums:
            return fetch_hour(h, sums[k], markets, hi, lo=lo, out=HT_OUT)
        return fetch_hour_v31(h, markets, hi, complement, lo=lo, out=HT_OUT)

    print(f"{len(w)} halftimes, {len(hours)} hours, {len(todo)} to fetch "
          f"({sum(f'{h:%Y-%m-%dT%H}' not in sums for h in todo)} from v3.1)", flush=True)
    with ThreadPoolExecutor(workers) as ex, open(HT_OUT / "manifest.jsonl", "a") as man:
        for rec in ex.map(get, todo):
            man.write(json.dumps(rec) + "\n")
            man.flush()
            print(f"{rec['hour']}: {rec['rows_nfl']:,} NFL halftime-window rows of {rec['rows_total']:,}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pregame", "halftime"], default="pregame")
    ap.add_argument("--until", type=lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc),
                    default=datetime.now(timezone.utc))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.mode == "halftime":
        run_halftime(a.workers)
    else:
        run(a.until, a.workers)


if __name__ == "__main__":
    main()
