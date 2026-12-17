"""Repository paths. Raw data is immutable; processed data is rebuilt from raw."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CONFIGS = ROOT / "configs"
