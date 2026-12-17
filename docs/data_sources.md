# Data sources

Status legend: **verified** = queried from this repo's code; **documented** = from official
docs only, not yet exercised.

## 1. Polygon chain: Polymarket Combos trades (verified)
- **What:** every combo (parlay) RFQ settlement on Polymarket's international exchange:
  requester and market-maker fills (price, shares, USD, fee, addresses), combo registration
  with ordered leg position ids. Replaces the Dune `polymarket_polygon.combo_*` tables (Dune
  free plan has no data export); Dune builds those tables from the same events.
- **Contracts** ([docs](https://docs.polymarket.com/resources/contracts.md), retrieved 2026-10-27):
  ExchangeV3 `0xe3333700cA9d93003F00f0F71f8515005F6c00Aa`,
  PositionManager `0x006F54F7f9A22e0000CC2AB60031000000ae9fEF`,
  CombinatorialModule `0x30000034706C7d8e12009DAB006Be20000c031A8`.
  Event ABIs: `github.com/Polymarket/polymarket-v2-external` (`Exchange.sol`, `CombinatorialModule.sol`).
- **Access:** Alchemy Polygon RPC, free tier (`ALCHEMY_API_KEY` in `.env`). Free tier limits
  `eth_getLogs` to 10-block ranges, so txs are discovered with `alchemy_getAssetTransfers`
  (ERC-1155 transfers of PositionManager tokens into/out of ExchangeV3) and decoded from receipts.
- **Coverage:** combos registered from ~2026-05-29 (per Dune docs; to confirm). Granularity: per
  block (~2 s), per fill.
- **Volume (measured):** 2026-10-25 (Sunday, UTC): 82,816 transfers, 17,336 txs (all sports).
- **Gaps:** only *filled* RFQs are on-chain. Losing quotes, declined RFQs, last-look rejections
  are not observable (see `assumptions.md`).
- **Refresh:** `python -m src.ingest.chain download YYYY-MM-DD ...` then `python -m src.ingest.chain build`.
  Archive: raw shards are committed per day to the `raw-data` branch (`make fetch-raw` restores
  them; GitHub releases cannot be created from Claude Code sessions).
  Raw shards: `data/raw/chain/{transfers,receipts,get_legs,runs}/`.

## 2. Polymarket Data API + Gamma API (verified)
- `data-api.polymarket.com/v2/tokens?token_id=a,b,...`: position id -> condition id, outcome
  label, resolved flag, final price, market/event slug. Batches by comma.
- `gamma-api.polymarket.com/markets?condition_ids=...`: `sportsMarketType`, `line`,
  `gameStartTime`, question, outcomes, resolution, `comboStatus`. Hides closed markets unless
  `closed=true`, so both values are queried.
- NFL game events carry ~300 combo-enabled markets (moneyline, spread/total ladders, team
  totals, half/quarter lines, ...); a separate `...-player-props` event carries ~320 prop
  markets with alternate-line ladders (passing/rushing/receiving yards, receptions, TDs).
- **Refresh:** `python -m src.ingest.combo_legs`.

## 3. Polymarket CLOB price history (verified, ingested)
- `POST clob.polymarket.com/batch-prices-history` (max 20 tokens/request, `fidelity=1`):
  1-minute points with gaps when nothing changes; a request window must be shorter than ~30 days.
  Points are book midpoints: confirmed against the PendulumFlow order books (section 8; median
  absolute difference 0, 93-98% within half a cent by market type, 2026-10-25 16:00-17:00 UTC).
- Window per game: kickoff - 7 days .. kickoff + 5 h. Raw: `data/raw/polymarket/prices_history/`.
- **Refresh:** `python -m src.ingest.leg_prices` (refetches games whose window had not closed).

## 4. nflverse via `nflreadpy` (verified, ingested)
- Seasons 2018-2026: schedules (closing moneyline/spread/total, roof, stadium), play-by-play,
  weekly player stats, weekly rosters. 2026 weeks 1-7 complete as of 2026-10-28; week 8 starts
  2026-10-30. pbp `time_of_day` (UTC) missing on ~2.9% of 2026 plays.
- Known issues: 2026 Houston games are labelled "Reliant Stadium" (an old name); several 2026
  international venues have doubtful roof values (Melbourne Cricket Ground, Stade de France and
  "FC Bayern Munich Stadium" as `dome`). Roof values are used as given and flagged here.
- **Refresh:** `python -m src.ingest.nflverse --refresh-current`.

## 5. Stadium coordinates: Wikipedia API (verified, ingested)
- `en.wikipedia.org/w/api.php?action=query&prop=coordinates|pageprops&coprimary=all&redirects=1`
  for each nflverse stadium name. Former names redirect to the current article; four names use a
  title override (`WIKI_TITLE_OVERRIDES` in `src/ingest/weather.py`); disambiguation pages are
  rejected. All 59 (stadium_id, name) pairs resolve. Raw: `data/raw/wikipedia/coordinates.json`.
- The Wikipedia API rate-limits this container's shared IP; requests back off and retry.

## 6. Open-Meteo archive (verified, ingested)
- `archive-api.open-meteo.com/v1/archive`: hourly temperature, humidity, precipitation,
  snowfall, wind speed and gusts (10 m), per stadium and season, open-air stadiums only.
  Kickoff weather = the UTC hour containing kickoff. The archive lags real time by several days.
- Free tier has a daily request quota shared by this container's IP (hit once on 2026-10-27).
- Coverage (2026-10-28): 1,637 of 1,771 open-air games 2018-2026; the 134 missing are 2026 games
  not yet played or inside the archive lag.
- Check: kickoff temperature vs nflverse's recorded `temp` for 2024 outdoor games: r = 0.985,
  mean difference -0.5 F (n = 182).
- **Refresh:** `python -m src.ingest.weather`.

## 7. Polymarket fees (verified, official docs + on-chain)
- Single markets: `fee = shares x rate x p x (1 - p)` for takers, makers pay 0. Official Sports
  rate is 0.05, but the rate is set **per market** at listing (Gamma `feeSchedule.rate`) and
  changed during the season: 0.05 in week 1, 0 for most week 2-3 markets (`zero_fees`), 0.03
  from week 4 (`sports_fees_nfl_cfb_oct26`). On-chain fills match the listed rate (week 1: 0.05;
  week 7: 0.03). The websocket `fee_rate_bps` field is 0 throughout and is not used.
- [docs.polymarket.com/trading/fees](https://docs.polymarket.com/trading/fees) (retrieved
  2026-10-27): combos are charged the Combos taker rate regardless of leg categories:
  `fee = shares x 0.05 x p x (1 - p)`, rounded to 5 dp; makers pay 0; combo maker rebate 0%.
  On-chain fees reconcile with this formula (see `tests/test_chain_decode.py`).

## 8. Historical order books: PendulumFlow v3 archive (verified, ingesting)
- **Why not pmxt:** the brief names the pmxt archive (archive.pmxt.dev, files on
  `r2v2.pmxt.dev/polymarket_orderbook_<YYYY-MM-DDTHH>.parquet`). Its files run
  2026-04-13T19 .. **2026-08-10T00** and stop (checked 2026-10-29: every later hour is 404), so it
  holds no 2026 NFL regular-season game.
- **Source used:** [archive.pendulumflow.com](https://archive.pendulumflow.com) `v3/`, its own
  capture of the Polymarket CLOB market websocket by 4-5 machines, merged, one Parquet file per
  UTC hour from 2026-08-18T06 to 2026-10-30T18 (downloads from `dl.pendulumflow.com`; v3
  downloads end ~2026-11-15). Licence CC BY-NC 4.0 (non-commercial; the site's terms as checked
  2026-11-11, recorded here earlier as CC BY 4.0): credit pendulumflow. It runs on donations. Event types: `book` (full depth),
  `price_change`, `best_bid_ask`, `last_trade_price` (trades), `tick_size_change`,
  `market_resolved`, `new_market`. Venue `timestamp` (ms) and receive time (us).
- Coverage: all 1,344 hours 2026-09-03 .. 10-28 present (no gaps in `SHA256SUMS.txt`).
- **Backup of our v3 extracts** (v3 downloads end ~2026-11-15): private repo
  `Nemo99999/pm-nfl-data-backup` holds the 249 pregame and 86 halftime hour files plus both manifests
  (16.0 GB; files over 90 MB split into `.partNN`), `SHA256SUMS.txt` and `restore.sh`
  (`restore.sh <clone> data/raw/pendulumflow` reassembles and verifies). Checked 2026-11-11: every
  pushed object's git blob id equals the local file's.
- **v3.1** (`v3.1/`, 2026-10-27 onward, the live format): the same capture split into one file per
  category per hour (NFL rows are in `sports`, `sub_tag = nfl`; ~0.4 GB lean file + ~0.3 GB
  provenance file per busy hour). One token of each two-outcome market is stored; the other
  token's mirror-image rows are rebuilt from it (`src/ingest/mirror_books.py`, per the archive's
  "switching from v3" page). Check on the overlap hour 2026-10-30T01 (Thursday-night halftime):
  the v3.1 extract has exactly the v3 extract's 1,674,932 NFL rows, every non-book row is
  identical, and rebuilt order books match level for level at six times. We take halftime hours
  from v3.1 one at a time (the site asks for polite downloads while v3.1 rolls out).
- Density (NFL, 2026-10-25 16:00 UTC, the hour before 1 pm ET kickoffs): full book snapshots
  every ~8 s per moneyline token, ~40-75 s for spreads/totals (median), ~8 min for props.
- **Independent checks:**
  1. 60 of 60 sampled NFL trades exist on Polygon with the same token, price and size; venue
     time is 1-3 s before the block (matching precedes settlement).
  2. Polymarket's own price history equals the mirror's mid (section 3).
  3. Our own live snapshots (section 9) vs the mirror at the same instant: see
     `docs/edge_test_step0.md`.
- Files are sorted by event type then market, so NFL rows cannot be range-read: each needed
  hour (~1-2 GB) is downloaded whole, sha256-verified, cut to NFL markets and deleted. Only the
  hours around pregame decision times are taken (242 hours for weeks 1-7).
  Raw: `data/raw/pendulumflow/v3_nfl/<hour>.parquet` + `manifest.jsonl` (source sha256).
- **Refresh:** `python -m src.ingest.nfl_markets && python -m src.ingest.mirror_books`.

## 9. Own order-book snapshots (from week 8)
- `POST clob.polymarket.com/books` for every outcome token of each game's lines and player-props
  events, at kickoff -24h/-6h/-1h/-15min, by the GitHub Actions workflow `book_snapshots.yml`;
  raw responses appended to branch `raw-books`. Each file records its real fetch time and each
  book its venue timestamp.
- Timing: GitHub's schedule trigger started the 2026-10-29 runs 2.5-4.5 h late (2 of 3 after
  kickoff), so from 2026-10-30 each run is started by a Claude scheduled task calling
  `workflow_dispatch` at the `plan` time (team decision #19).

## 10. NFL market catalogue (verified, ingested)
- Gamma events `nfl-<away>-<home>-<date>` and `...-player-props` for every 2026 game: one row per
  outcome token with market type, line, player, settlement price, volume. All 107 games of
  weeks 1-7 have both events; every market there is resolved.
- Prop void rule (Polymarket market text): an inactive player resolves Over/Yes as a **loss**;
  nothing is voided. Stat corrections after the game do not count; overtime counts.

## Not used
- **pmxt:** the SDK wraps the same public Polymarket APIs (live books only), and its archive ends
  2026-08-10 (section 8).
- **Dune:** free plan has no export. SQL for cross-checks will live in `sql/`.
