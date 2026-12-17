"""Pregame features must not change when everything after kickoff is removed from the inputs."""
from dataclasses import replace

import polars as pl
import pytest

from src.paths import RAW

pytestmark = pytest.mark.skipif(not (RAW / "nflverse" / "players.parquet").exists(),
                                reason="nflverse raw data not downloaded")

LABELS = {"home_win", "margin", "total"}


def _truncate(inp, kickoff, season, week):
    from src.features.team_features import Inputs  # noqa: F401  (type of inp)

    future = pl.col("kickoff_utc") >= kickoff
    sched = inp.sched.with_columns([pl.when(future).then(None).otherwise(pl.col(c)).alias(c)
                                    for c in ("result", "total", "home_score", "away_score")])
    played = sched.filter(~future)["game_id"]
    return replace(
        inp, sched=sched,
        pbp=inp.pbp.filter(pl.col("game_id").is_in(played.implode())),
        snaps=inp.snaps.filter(pl.col("game_id").is_in(played.implode())),
        depth_dated=inp.depth_dated.filter(pl.col("dt") < kickoff),
        # the week's own injury report is published before kickoff; later weeks are not
        injuries=inp.injuries.filter((pl.col("season") < season)
                                     | ((pl.col("season") == season) & (pl.col("week") <= week))),
    )


@pytest.fixture(scope="module")
def inputs():
    from src.features.team_features import load_inputs
    return load_inputs()


@pytest.mark.parametrize("game_id", ["2026_06_CAR_PHI", "2025_12_NYG_DET", "2024_15_GB_SEA"])
def test_features_unchanged_when_future_removed(inputs, game_id):
    from src.features.team_features import build

    g = inputs.sched.filter(pl.col("game_id") == game_id)
    assert g.height == 1, f"{game_id} not in schedule"
    g = g.row(0, named=True)
    full = build(inputs, range(g["season"], g["season"] + 1)).filter(pl.col("game_id") == game_id)
    cut = build(_truncate(inputs, g["kickoff_utc"], g["season"], g["week"]),
                range(g["season"], g["season"] + 1)).filter(pl.col("game_id") == game_id)
    cols = [c for c in full.columns if c not in LABELS and not c.startswith("bench_")]
    a, b = full.select(cols).row(0, named=True), cut.select(cols).row(0, named=True)
    diffs = {c: (a[c], b[c]) for c in cols
             if not (a[c] == b[c] or (isinstance(a[c], float) and isinstance(b[c], float)
                                     and abs(a[c] - b[c]) < 1e-9))}
    assert not diffs, f"features changed after removing post-kickoff data: {diffs}"


def test_feature_table_has_no_label_derived_columns():
    from src.paths import PROCESSED
    path = PROCESSED / "game_features.parquet"
    if not path.exists():
        pytest.skip("game_features not built")
    cols = pl.read_parquet(path).columns
    leaky = [c for c in cols if any(k in c for k in ("score", "result")) and c not in LABELS]
    assert not leaky, leaky
