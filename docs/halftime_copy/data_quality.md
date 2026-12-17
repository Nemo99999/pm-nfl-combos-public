# Data-quality and attribution report

## Hard constraint

Combo **quote submissions and RFQ order books are not in this dataset**. Only completed Polygon RFQ fills are observed. Losing quotes, canceled quotes, declined RFQs, and last-look rejections cannot be reconstructed from fills. All copy-trading results are an **executed-trade proxy**, not a true quote-copy backtest.

## Coverage

- Raw receipt shards: 64 days, 2026-09-01 .. 2026-11-03
- Fills: 1,420,543; settlements: 550,072
- Maker fills: 870,471; taker-side (requester) fills: 550,072
- combo_trades: 550,072; all_nfl: 17,566; same_game: 18,753

## Schemas

- combo_fills.parquet: 1,420,543 rows; columns: `tx_hash`:String, `block_number`:Int64, `log_index`:Int64, `order_hash`:String, `maker`:String, `taker`:String, `side`:String, `token_id`:String, `combo_condition_id`:String, `outcome_index`:Int64, `usd`:Float64, `shares`:Float64, `price`:Float64, `fee`:Float64, `builder`:String, `is_taker_side`:Boolean, `settlement_idx`:Int64, `block_time`:Datetime(time_unit='us', time_zone='UTC')
- combo_settlements.parquet: 550,072 rows; columns: `tx_hash`:String, `block_number`:Int64, `settlement_idx`:Int64, `log_index`:Int64, `requester`:String, `requester_side`:String, `token_id`:String, `n_maker_fills`:Int64, `block_time`:Datetime(time_unit='us', time_zone='UTC')
- combo_registry.parquet: 386,075 rows; columns: `tx_hash`:String, `block_number`:Int64, `combo_condition_id`:String, `legs`:List(String), `leg_count`:Int64, `source`:String
- combo_legs.parquet: 1,593,943 rows; columns: `combo_condition_id`:String, `leg_position_id`:String, `leg_idx`:Int64, `condition_id`:String, `outcome_index`:Int64, `outcome`:String, `market_slug`:String, `event_slug`:String, `title`:String, `resolved`:Boolean, `final_price`:Float64, `is_nfl`:Boolean
- combo_trades.parquet: 550,072 rows; columns: `tx_hash`:String, `settlement_idx`:Int64, `combo_condition_id`:String, `block_time`:Datetime(time_unit='us', time_zone='UTC'), `requester`:String, `requester_outcome`:Int64, `shares`:Float64, `usd`:Float64, `requester_price`:Float64, `fee`:Float64, `builder`:String, `yes_price`:Float64, `protocol_fee`:Float64, `builder_fee`:Float64, `n_maker_fills`:UInt32, `maker_wallets`:List(String), `maker_shares`:Float64, `maker_vwap_price`:Float64, `maker_price_min`:Float64, `maker_price_max`:Float64, `n_legs`:UInt32, `n_nfl_legs`:UInt32, `n_nfl_games`:UInt32, `leg_types`:List(String), `any_leg_lost`:Boolean, `all_legs_resolved`:Boolean, `nfl_class`:String, `same_game`:Boolean, `yes_settlement`:Float64, `indep_fv`:Float64, `n_legs_no_price`:UInt32, `max_leg_price_age_s`:Int64, `any_leg_in_game`:Boolean, `price_minus_indep`:Float64
- combo_trade_legs.parquet: 2,023,167 rows; columns: `tx_hash`:String, `settlement_idx`:Int64, `combo_condition_id`:String, `block_time`:Datetime(time_unit='us', time_zone='UTC'), `leg_idx`:Int64, `leg_position_id`:String, `clob_token_id`:String, `token_idx`:UInt64, `condition_id`:String, `outcome`:String, `sportsMarketType`:String, `line`:Float64, `question`:String, `game_key`:String, `game_id`:String, `kickoff_utc`:Datetime(time_unit='us', time_zone='UTC'), `is_nfl`:Boolean, `leg_payout`:Float64, `price_cutoff`:Datetime(time_unit='us', time_zone='UTC'), `leg_price`:Float64, `leg_price_ts`:Datetime(time_unit='us', time_zone='UTC'), `leg_price_age_s`:Int64, `in_game`:Boolean
- leg_prices.parquet: 71,916,069 rows; columns: `token_idx`:UInt64, `price`:Float32, `ts`:Datetime(time_unit='us', time_zone='UTC')
- nfl_games.parquet: 2,499 rows; columns: `game_id`:String, `season`:Int32, `game_type`:String, `week`:Int32, `gameday`:String, `kickoff_utc`:Datetime(time_unit='us', time_zone='UTC'), `home_team`:String, `away_team`:String, `home_score`:Int32, `away_score`:Int32, `result`:Int32, `total`:Int32, `overtime`:Int32, `roof`:String, `surface`:String, `stadium_id`:String, `stadium`:String, `div_game`:Int32, `home_moneyline`:Int32, `away_moneyline`:Int32, `spread_line`:Float64, `total_line`:Float64

## Attribution matrix (combo trades)

| Field | Available? | Notes |
|---|---|---|
| Maker address | Yes | `maker` on each fill |
| Taker address | Yes | `taker`; ExchangeV3 on requester aggregate fill |
| Maker/taker distinction | Yes | `is_taker_side`; requester = maker of taker-side fill |
| Trade direction | Yes | `side` BUY/SELL + `outcome_index` (0=YES,1=NO) |
| Execution price | Yes | `price` = usd/shares |
| Execution quantity | Yes | `shares`, `usd` |
| Timestamp precision | ~2s | `block_time` from Polygon block timestamp |
| Combo legs / outcomes | Yes | registry + Data/Gamma APIs |
| Transaction identifiers | Yes | `tx_hash`, `log_index`, `order_hash` |
| Fees | Yes | on-chain `fee`; protocol ≈ 0.05 p(1-p); builder residual |
| Settlement outcome | Yes | product of leg `final_price`; NULL until resolved |
| Historical quote submissions | **No** | only filled RFQs |
| Combo order book depth | **No** | leg CLOB mids/books only |

## Quotes vs trades

We observe historical **completed trades** only. Leg-level 1-minute CLOB mids and (optionally) single-market books exist; they are not combo RFQ quotes. Do not treat same-price maker-copy as realistic execution.

## Additional data required for a true quote-copy backtest

1. RFQ request stream (condition, size, side, timestamp).
2. Submitted maker quotes (price, size, wallet), including unfilled.
3. Last-look / decline outcomes.
4. Prefer millisecond timestamps vs block time.

## Implemented proxy

After observing a maker fill, simulate taking the same economic exposure at (a) maker price [optimistic], (b) delayed independence FV from leg mids, (c) mid ± slippage, paying protocol taker fee.

