"""Minimal JSON-RPC client for Alchemy (Polygon) with retries and CU accounting."""
from __future__ import annotations

import os
import random
import threading
import time
from collections import Counter
from typing import Any

import requests
import yaml
from dotenv import load_dotenv

from src.paths import CONFIGS, ROOT


class RpcError(RuntimeError):
    pass


class RpcClient:
    def __init__(self, config_path=CONFIGS / "chain.yaml") -> None:
        load_dotenv(ROOT / ".env")
        self.cfg = yaml.safe_load(open(config_path))
        key = os.environ.get(self.cfg["rpc_key_env"])
        if not key:
            raise RpcError(f"{self.cfg['rpc_key_env']} not set (put it in .env)")
        self._url = self.cfg["rpc_url_template"].format(key=key)
        self._session = requests.Session()
        self._lock = threading.Lock()
        self.calls: Counter[str] = Counter()
        self._next_slot = time.monotonic()

    def _throttle(self, method: str) -> None:
        """Space requests so estimated CU/s stays under cfg['max_cu_per_second']."""
        cost = self.cfg["cu_cost"].get(method, 20)
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + cost / self.cfg["max_cu_per_second"]
        if slot > now:
            time.sleep(slot - now)

    def call(self, method: str, params: list[Any]) -> Any:
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        delay = 1.0
        for attempt in range(self.cfg["max_retries"]):
            self._throttle(method)
            try:
                r = self._session.post(self._url, json=body, timeout=60)
            except requests.RequestException:
                r = None
            if r is not None and r.status_code == 200:
                out = r.json()
                with self._lock:
                    self.calls[method] += 1
                if "error" in out:
                    raise RpcError(f"{method}: {out['error']}")
                return out["result"]
            # 429 (rate limit), 5xx or network error: back off and retry
            with self._lock:
                self.calls[f"retry_http_{None if r is None else r.status_code}"] += 1
            retry_after = r.headers.get("Retry-After") if r is not None else None
            time.sleep(float(retry_after) if retry_after else delay + random.random())
            delay = min(delay * 2, 60)
        status = None if r is None else r.status_code
        raise RpcError(f"{method}: failed after retries (last HTTP status {status})")

    def estimated_cu(self) -> int:
        costs = self.cfg["cu_cost"]
        return sum(costs.get(m, 0) * n for m, n in self.calls.items())

    # --- helpers -----------------------------------------------------------
    def block_number(self) -> int:
        return int(self.call("eth_blockNumber", []), 16)

    def block_timestamp(self, block: int) -> int:
        return int(self.call("eth_getBlockByNumber", [hex(block), False])["timestamp"], 16)

    def block_at_or_after(self, ts: int) -> int:
        """Smallest block whose timestamp is >= ts (binary search)."""
        lo, hi = 0, self.block_number()
        if self.block_timestamp(hi) < ts:
            raise RpcError("timestamp is in the future")
        while lo < hi:
            mid = (lo + hi) // 2
            if self.block_timestamp(mid) < ts:
                lo = mid + 1
            else:
                hi = mid
        return lo
