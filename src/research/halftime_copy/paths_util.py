from __future__ import annotations

from pathlib import Path

from src.paths import PROCESSED, ROOT

REPORTS = ROOT / "reports" / "halftime_copy"
DOCS = ROOT / "docs" / "halftime_copy"
HT_PROC = PROCESSED / "halftime_copy"


def ensure_dirs() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    HT_PROC.mkdir(parents=True, exist_ok=True)
