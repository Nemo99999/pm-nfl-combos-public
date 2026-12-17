"""Data-quality and attribution report for combo fills vs quotes."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from src.paths import PROCESSED, RAW, ROOT
from src.research.halftime_copy.paths_util import DOCS, REPORTS, ensure_dirs


def _schema(path: Path) -> str:
    if not path.exists():
        return f"(missing: {path})"
    df = pl.read_parquet(path)
    cols = ", ".join(f"`{c}`:{t}" for c, t in zip(df.columns, df.dtypes))
    return f"{path.name}: {df.height:,} rows; columns: {cols}"


def build_report() -> Path:
    ensure_dirs()
    fills = pl.read_parquet(PROCESSED / "chain" / "combo_fills.parquet")
    sett = pl.read_parquet(PROCESSED / "chain" / "combo_settlements.parquet")
    lines = []
    lines.append("# Data-quality and attribution report\n")
    lines.append("## Hard constraint\n")
    lines.append(
        "Combo **quote submissions and RFQ order books are not in this dataset**. "
        "Only completed Polygon RFQ fills are observed. Losing quotes, canceled quotes, "
        "declined RFQs, and last-look rejections cannot be reconstructed from fills. "
        "All copy-trading results are an **executed-trade proxy**, not a true quote-copy backtest.\n"
    )
    lines.append("## Coverage\n")
    raw_days = sorted(p.stem.replace(".jsonl", "") for p in (RAW / "chain" / "receipts").glob("*.jsonl.gz"))
    lines.append(f"- Raw receipt shards: {len(raw_days)} days, {raw_days[0] if raw_days else '?'} .. {raw_days[-1] if raw_days else '?'}")
    lines.append(f"- Fills: {fills.height:,}; settlements: {sett.height:,}")
    lines.append(f"- Maker fills: {fills.filter(~pl.col('is_taker_side')).height:,}; taker-side (requester) fills: {fills.filter(pl.col('is_taker_side')).height:,}")
    if (PROCESSED / "combo_trades.parquet").exists():
        t = pl.read_parquet(PROCESSED / "combo_trades.parquet")
        lines.append(f"- combo_trades: {t.height:,}; all_nfl: {t.filter(pl.col('nfl_class')=='all_nfl').height:,}; same_game: {t.filter(pl.col('same_game')).height:,}")
    lines.append("\n## Schemas\n")
    for rel in [
        "chain/combo_fills.parquet",
        "chain/combo_settlements.parquet",
        "chain/combo_registry.parquet",
        "combo_legs.parquet",
        "combo_trades.parquet",
        "combo_trade_legs.parquet",
        "leg_prices.parquet",
        "nfl_games.parquet",
    ]:
        lines.append(f"- {_schema(PROCESSED / rel)}")
    lines.append("\n## Attribution matrix (combo trades)\n")
    lines.append("| Field | Available? | Notes |")
    lines.append("|---|---|---|")
    lines.append("| Maker address | Yes | `maker` on each fill |")
    lines.append("| Taker address | Yes | `taker`; ExchangeV3 on requester aggregate fill |")
    lines.append("| Maker/taker distinction | Yes | `is_taker_side`; requester = maker of taker-side fill |")
    lines.append("| Trade direction | Yes | `side` BUY/SELL + `outcome_index` (0=YES,1=NO) |")
    lines.append("| Execution price | Yes | `price` = usd/shares |")
    lines.append("| Execution quantity | Yes | `shares`, `usd` |")
    lines.append("| Timestamp precision | ~2s | `block_time` from Polygon block timestamp |")
    lines.append("| Combo legs / outcomes | Yes | registry + Data/Gamma APIs |")
    lines.append("| Transaction identifiers | Yes | `tx_hash`, `log_index`, `order_hash` |")
    lines.append("| Fees | Yes | on-chain `fee`; protocol ≈ 0.05 p(1-p); builder residual |")
    lines.append("| Settlement outcome | Yes | product of leg `final_price`; NULL until resolved |")
    lines.append("| Historical quote submissions | **No** | only filled RFQs |")
    lines.append("| Combo order book depth | **No** | leg CLOB mids/books only |")
    lines.append("\n## Quotes vs trades\n")
    lines.append(
        "We observe historical **completed trades** only. Leg-level 1-minute CLOB mids and "
        "(optionally) single-market books exist; they are not combo RFQ quotes. "
        "Do not treat same-price maker-copy as realistic execution.\n"
    )
    lines.append("## Additional data required for a true quote-copy backtest\n")
    lines.append("1. RFQ request stream (condition, size, side, timestamp).")
    lines.append("2. Submitted maker quotes (price, size, wallet), including unfilled.")
    lines.append("3. Last-look / decline outcomes.")
    lines.append("4. Prefer millisecond timestamps vs block time.")
    lines.append("\n## Implemented proxy\n")
    lines.append(
        "After observing a maker fill, simulate taking the same economic exposure at "
        "(a) maker price [optimistic], (b) delayed independence FV from leg mids, "
        "(c) mid ± slippage, paying protocol taker fee.\n"
    )
    out = DOCS / "data_quality.md"
    out.write_text("\n".join(lines) + "\n")
    # machine-readable inventory
    inv = {
        "raw_receipt_days": len(raw_days),
        "fills": fills.height,
        "settlements": sett.height,
        "maker_fills": fills.filter(~pl.col("is_taker_side")).height,
    }
    pl.DataFrame([inv]).write_csv(REPORTS / "data_inventory.csv")
    return out


if __name__ == "__main__":
    print(build_report())
