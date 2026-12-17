"""Decoder tests against a real Polygon receipt (tx 0x00d7dc41..., block 96298163).

Expected values were checked by hand from the raw log data: the requester bought
3.627682 YES shares for $0.9646 + $0.0354 fee (= exactly $1.00 budget); the market maker
paid $2.663082 for the complementary NO side.
"""
import json
from pathlib import Path

import pytest

from src.ingest.chain_decode import (
    condition_of,
    decode_get_legs,
    decode_receipt,
    get_legs_calldata,
    outcome_of,
)

EXCHANGE = "0xe3333700cA9d93003F00f0F71f8515005F6c00Aa"
MODULE = "0x30000034706C7d8e12009DAB006Be20000c031A8"
FIX = Path(__file__).parent / "fixtures" / "receipt_combo_prepared.json"


@pytest.fixture(scope="module")
def decoded():
    return decode_receipt(json.loads(FIX.read_text()), EXCHANGE, MODULE)


def test_one_settlement_two_fills(decoded):
    assert len(decoded["settlements"]) == 1
    assert len(decoded["fills"]) == 2
    assert sum(f["is_taker_side"] for f in decoded["fills"]) == 1


def test_requester_fill_prices_and_fee(decoded):
    taker = next(f for f in decoded["fills"] if f["is_taker_side"])
    assert taker["side"] == "BUY"
    assert taker["outcome_index"] == 0  # YES
    assert taker["shares"] == pytest.approx(3.627682)
    assert taker["usd"] == pytest.approx(0.9646)
    assert taker["fee"] == pytest.approx(0.0354)
    p = taker["price"]
    # documented combo fee: shares * 0.05 * p * (1 - p), rounded to 5 dp
    assert round(taker["shares"] * 0.05 * p * (1 - p), 5) == pytest.approx(taker["fee"], abs=1e-5)
    assert decoded["settlements"][0]["requester"] == taker["maker"]


def test_maker_fill_is_complement(decoded):
    taker = next(f for f in decoded["fills"] if f["is_taker_side"])
    maker = next(f for f in decoded["fills"] if not f["is_taker_side"])
    assert maker["fee"] == 0
    assert maker["outcome_index"] == 1  # NO
    assert maker["combo_condition_id"] == taker["combo_condition_id"]
    assert maker["shares"] == pytest.approx(taker["shares"])
    assert maker["price"] + taker["price"] == pytest.approx(1.0, abs=1e-6)


def test_combo_registration_matches_traded_condition(decoded):
    (combo,) = decoded["combos"]
    assert combo["leg_count"] == 4 == len(combo["legs"])
    assert combo["combo_condition_id"] == decoded["fills"][0]["combo_condition_id"]


def test_token_layout_roundtrip():
    cond = 0x03193EEFA9A21F0000000000000000000000000000000000000000000000AB
    token = cond << 8 | 1
    assert condition_of(token) == cond and outcome_of(token) == 1


def test_get_legs_abi_roundtrip():
    legs = [123, 456]
    encoded = "0x" + "".join(format(x, "064x") for x in [32, len(legs), *legs])
    assert decode_get_legs(encoded) == ["123", "456"]
    assert get_legs_calldata(1).endswith("0" * 61 + "100")
