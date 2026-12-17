PY := .venv/bin/python
FIRST ?= 2026-09-01
LAST  ?= 2026-10-27

.PHONY: setup test fetch-raw download-chain build-chain legs processed halftime-copy

setup:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

# restore archived raw shards from the raw-data branch (no Alchemy quota needed)
fetch-raw:
	$(PY) -m src.ingest.raw_release fetch

# download raw chain shards for every UTC day FIRST..LAST (needs ALCHEMY_API_KEY)
download-chain:
	$(PY) -m src.ingest.chain download $$($(PY) -c "from datetime import date,timedelta as t;a,b=date.fromisoformat('$(FIRST)'),date.fromisoformat('$(LAST)');print(' '.join((a+t(i)).isoformat() for i in range((b-a).days+1)))")

build-chain:
	$(PY) -m src.ingest.chain build

legs: build-chain
	$(PY) -m src.ingest.combo_legs

# every processed table, rebuilt from data/raw
processed: legs

halftime-copy:
	$(PY) -m src.research.halftime_copy.run_all
