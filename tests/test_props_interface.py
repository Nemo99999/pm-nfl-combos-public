"""predict_prop_prob: sides are complements (a DNP is a loss for Over/Yes) and lines are monotone."""
import polars as pl
import pytest

from src.paths import PROCESSED

PATH = PROCESSED / "prop_predictions.parquet"
pytestmark = pytest.mark.skipif(not PATH.exists(), reason="prop predictions not built")


@pytest.fixture(scope="module")
def sample():
    return pl.read_parquet(PATH).filter(pl.col("season") == 2026).group_by("stat").first()


def test_over_under_complement_and_monotone(sample):
    from src.models.props import STAT_SPECS, predict_prop_prob
    for r in sample.iter_rows(named=True):
        lines = STAT_SPECS[r["stat"]][3]
        overs = [predict_prop_prob(r["gsis_id"], r["game_id"], r["stat"], ln, "over") for ln in lines]
        for ln, po in zip(lines, overs):
            pu = predict_prop_prob(r["gsis_id"], r["game_id"], r["stat"], ln, "under")
            assert po + pu == pytest.approx(1.0)
            assert 0.0 <= po <= r["p_play"] + 1e-9   # cannot exceed P(plays): DNP loses the Over
        assert all(a >= b - 1e-12 for a, b in zip(overs, overs[1:]))
