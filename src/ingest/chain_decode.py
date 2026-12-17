"""Pure decoding of Polymarket Combos events from Polygon transaction receipts.

Event signatures follow github.com/Polymarket/polymarket-v2-external:
  Exchange.sol:            OrderFilled, OrdersMatched, FeeCharged
  CombinatorialModule.sol: CombinatorialConditionPrepared
Custom types: ConditionId = bytes31, PositionId = uint256, Side = uint8 enum (0 BUY, 1 SELL).

Position/token id layout (verified on-chain, see docs/assumptions.md):
  token_id = condition_id (bytes31, left-aligned) << 8 | outcome_index
so `token_id >> 8` is the condition and `token_id & 0xff` the outcome (0 = YES, 1 = NO).
"""
from __future__ import annotations

from typing import Any

from Crypto.Hash import keccak

USDC_DECIMALS = 10**6  # pUSD and outcome shares both use 6 decimals


def topic(signature: str) -> str:
    h = keccak.new(digest_bits=256)
    h.update(signature.encode())
    return "0x" + h.hexdigest()


T_ORDER_FILLED = topic(
    "OrderFilled(bytes32,address,address,uint8,uint256,uint256,uint256,uint256,bytes32,bytes32)"
)
T_ORDERS_MATCHED = topic("OrdersMatched(bytes32,address,uint8,uint256,uint256,uint256)")
T_FEE_CHARGED = topic("FeeCharged(address,uint256)")
T_COMBO_PREPARED = topic("CombinatorialConditionPrepared(bytes31,uint256[])")


def _words(data: str) -> list[int]:
    d = data[2:] if data.startswith("0x") else data
    return [int(d[i : i + 64], 16) for i in range(0, len(d), 64)]


def _addr(t: str) -> str:
    return "0x" + t[-40:].lower()


def condition_of(token_id: int) -> int:
    return token_id >> 8


def outcome_of(token_id: int) -> int:
    return token_id & 0xFF


def decode_receipt(receipt: dict[str, Any], exchange: str, combo_module: str) -> dict[str, list]:
    """Decode one receipt into fills, settlements and combo registrations.

    A settlement is one OrdersMatched event. The OrderFilled events emitted before it
    (since the previous OrdersMatched in the same tx) belong to it. As in Dune's
    polymarket_polygon.combo_trades, the fill whose `taker` is the exchange itself is the
    aggregate taker (requester) fill; the others are market-maker fills.
    """
    exchange = exchange.lower()
    combo_module = combo_module.lower()
    tx = receipt["transactionHash"]
    block = int(receipt["blockNumber"], 16)
    fills: list[dict] = []
    settlements: list[dict] = []
    combos: list[dict] = []
    pending: list[dict] = []
    settlement_idx = 0

    for log in receipt["logs"]:
        addr = log["address"].lower()
        t0 = log["topics"][0]
        log_index = int(log["logIndex"], 16)
        if addr == exchange and t0 == T_ORDER_FILLED:
            w = _words(log["data"])
            side, token, maker_amt, taker_amt, fee = w[0], w[1], w[2], w[3], w[4]
            # BUY: maker gives USD (maker_amt), receives shares (taker_amt). SELL: reverse.
            usd, shares = (maker_amt, taker_amt) if side == 0 else (taker_amt, maker_amt)
            row = {
                "tx_hash": tx,
                "block_number": block,
                "log_index": log_index,
                "order_hash": log["topics"][1],
                "maker": _addr(log["topics"][2]),
                "taker": _addr(log["topics"][3]),
                "side": "BUY" if side == 0 else "SELL",
                "token_id": str(token),
                "combo_condition_id": hex(condition_of(token)),
                "outcome_index": outcome_of(token),
                "usd": usd / USDC_DECIMALS,
                "shares": shares / USDC_DECIMALS,
                "price": (usd / shares) if shares else None,
                "fee": fee / USDC_DECIMALS,
                "builder": "0x" + log["data"][2 + 64 * 5 : 2 + 64 * 6],
                "is_taker_side": _addr(log["topics"][3]) == exchange,
            }
            pending.append(row)
        elif addr == exchange and t0 == T_ORDERS_MATCHED:
            w = _words(log["data"])
            for f in pending:
                f["settlement_idx"] = settlement_idx
            fills.extend(pending)
            settlements.append(
                {
                    "tx_hash": tx,
                    "block_number": block,
                    "settlement_idx": settlement_idx,
                    "log_index": log_index,
                    "requester": _addr(log["topics"][2]),
                    "requester_side": "BUY" if w[0] == 0 else "SELL",
                    "token_id": str(w[1]),
                    "n_maker_fills": sum(not f["is_taker_side"] for f in pending),
                }
            )
            pending = []
            settlement_idx += 1
        elif addr == combo_module and t0 == T_COMBO_PREPARED:
            w = _words(log["data"])
            n = w[1]
            cond_topic = int(log["topics"][1], 16)
            combos.append(
                {
                    "tx_hash": tx,
                    "block_number": block,
                    # bytes31 is left-aligned in the 32-byte topic: drop the trailing pad byte
                    "combo_condition_id": hex(cond_topic >> 8),
                    "legs": [str(x) for x in w[2 : 2 + n]],
                    "leg_count": n,
                }
            )
    if pending:  # fills with no closing OrdersMatched: keep, flag for inspection
        for f in pending:
            f["settlement_idx"] = -1
        fills.extend(pending)
    return {"fills": fills, "settlements": settlements, "combos": combos}


def decode_get_legs(result_hex: str) -> list[str]:
    """Decode the return value of CombinatorialModule.getLegs(bytes31) -> uint256[]."""
    w = _words(result_hex)
    if len(w) < 2:
        return []
    n = w[1]
    return [str(x) for x in w[2 : 2 + n]]


def get_legs_calldata(combo_condition_id: int) -> str:
    selector = topic("getLegs(bytes31)")[:10]
    # bytes31 argument is left-aligned in its 32-byte slot
    return selector + format(combo_condition_id << 8, "064x")
