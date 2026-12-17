"""Copula pricer: reduces to independence, handles same-variable legs exactly, uses correlation."""
import numpy as np
import pytest

from src.pricing.copula import CopulaPricer

NAMES = ["margin", "total", "home_QB1_pass_yds"]
R = np.array([[1.0, 0.0, 0.3], [0.0, 1.0, 0.45], [0.3, 0.45, 1.0]])
P = CopulaPricer(NAMES, R)


def leg(var, tail, p, game="g1"):
    return {"game_id": game, "var": var, "tail": tail, "p": p}


def test_lambda_zero_is_independence():
    legs = [leg("margin", "upper", 0.6), leg("home_QB1_pass_yds", "upper", 0.5)]
    assert P.combo_prob(legs, 0.0) == pytest.approx(0.3, abs=1e-4)


def test_cross_game_legs_are_independent():
    legs = [leg("total", "upper", 0.5, "g1"), leg("home_QB1_pass_yds", "upper", 0.5, "g2")]
    assert P.combo_prob(legs, 1.0) == pytest.approx(0.25, abs=1e-6)


def test_positive_correlation_raises_joint():
    legs = [leg("total", "upper", 0.5), leg("home_QB1_pass_yds", "upper", 0.5)]
    # bivariate normal orthant: 1/4 + asin(rho)/(2 pi)
    assert P.combo_prob(legs, 1.0) == pytest.approx(0.25 + np.arcsin(0.45) / (2 * np.pi), abs=1e-4)


def test_same_variable_same_direction_is_min():
    # moneyline (p=0.7) + spread -3.5 (p=0.55) on the home team: both upper tails of margin
    legs = [leg("margin", "upper", 0.7), leg("margin", "upper", 0.55)]
    assert P.combo_prob(legs, 1.0) == pytest.approx(0.55, abs=1e-9)


def test_same_variable_opposite_direction_is_interval():
    # home team wins (0.7) and away team +7.5 covers (0.6): P = 0.7 + 0.6 - 1
    legs = [leg("margin", "upper", 0.7), leg("margin", "lower", 0.6)]
    assert P.combo_prob(legs, 1.0) == pytest.approx(0.3, abs=1e-9)


def test_contradictory_legs_are_zero():
    legs = [leg("margin", "upper", 0.3), leg("margin", "lower", 0.3)]
    assert P.combo_prob(legs, 1.0) == 0.0


def test_unmapped_leg_is_independent_factor():
    legs = [leg("margin", "upper", 0.6), leg(None, None, 0.5)]
    assert P.combo_prob(legs, 1.0) == pytest.approx(0.3, abs=1e-9)
