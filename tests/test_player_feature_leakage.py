"""Player-game features must come only from games before kickoff."""
import polars as pl
import pytest

from src.paths import PROCESSED

PATH = PROCESSED / "player_features.parquet"
pytestmark = pytest.mark.skipif(not PATH.exists(), reason="player_features not built")


@pytest.fixture(scope="module")
def data():
    from src.features.player_features import _games, played_games
    feats = pl.read_parquet(PATH)
    pg = played_games(_games())
    return feats, pg


def test_history_uses_only_earlier_played_games(data):
    from src.features.player_features import HALF_LIFE
    feats, pg = data
    alpha = 1 - 0.5 ** (1 / HALF_LIFE)
    rows = feats.filter(pl.col("season") >= 2024, pl.col("n_played") >= 3).sample(80, seed=1)
    for r in rows.iter_rows(named=True):
        prior = pg.filter(pl.col("gsis_id") == r["gsis_id"], pl.col("kickoff_utc") < r["kickoff_utc"]).sort("kickoff_utc")
        assert prior.height == r["n_played"]
        x = prior["receiving_yards"].to_list()
        ewm = x[0]
        for v in x[1:]:
            ewm = (1 - alpha) * ewm + alpha * v
        # polars' adjusted EWMA differs from the recursive form only by the start-up weighting
        w = [(1 - alpha) ** i for i in range(len(x))][::-1]
        adj = sum(wi * xi for wi, xi in zip(w, x)) / sum(w)
        assert r["receiving_yards_ewm"] == pytest.approx(adj, abs=1e-6)


def test_labels_are_not_features(data):
    feats, _ = data
    from src.features.player_features import STATS
    for s in STATS:
        assert feats.select(pl.corr(s, f"{s}_ewm")).item() < 0.95


def test_opponent_allowed_excludes_current_game(data):
    feats, pg = data
    from src.features.player_features import _games, opponent_allowed
    games = _games()
    opp = opponent_allowed(pg, games)
    # the first game of each defense/position in the data has no earlier games: must be null
    tg = pl.concat([games.select("game_id", "kickoff_utc", pl.col(s).alias("defense")) for s in ("home_team", "away_team")])
    first = (opp.join(tg, on=["game_id", "defense"]).sort("kickoff_utc")
             .group_by("defense", "pos").first())
    assert first["opp_receiving_yards_allowed"].null_count() == first.height
