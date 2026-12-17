"""Halftime market-maker copy research (executed-trade proxy; no combo RFQ quotes)."""

REPORT_DIR_NAME = "halftime_copy"
TRAIN_WEEKS = [1, 2, 3]
VAL_WEEKS = [4, 5]
TEST_WEEKS = [6, 7, 8]
PROTOCOL_FEE_RATE = 0.05
BANKROLL0 = 500.0
DELAYS_S = [0, 1, 2, 5, 10, 30, 60]
MARKOUT_S = [60, 300, 900]
