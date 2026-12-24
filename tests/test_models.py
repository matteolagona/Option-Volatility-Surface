import numpy as np
import pytest
from scipy.integrate import quad

from src.CEV import cev_implied_vol, cev_price
from src.Heston import HestonParams, heston_call_price, heston_implied_vol, heston_log_cf
from src.SABR import sabr_implied_vol
from src.implied_vol import implied_vol_from_forward

STRIKES = np.array([70.0, 85.0, 95.0, 100.0, 105.0, 115.0, 130.0])
HESTON = HestonParams(v0=0.04, kappa=1.5, theta=0.06, xi=0.7, rho=-0.7)


def simulate_heston(params, T, paths=200_000, steps=200, seed=1):
    rng = np.random.default_rng(seed)
    dt = T / steps
    x, v = np.zeros(paths), np.full(paths, params.v0)
    for _ in range(steps):
        z1, z2 = rng.standard_normal((2, paths))
        dw = params.rho * z1 + np.sqrt(1 - params.rho**2) * z2
        v_pos = np.maximum(v, 0.0)
        x += -0.5 * v_pos * dt + np.sqrt(v_pos * dt) * dw
        v += params.kappa * (params.theta - v_pos) * dt + params.xi * np.sqrt(v_pos * dt) * z1
    return 100.0 * np.exp(x)


def test_implied_vol_inversion_recovers_the_input():
    vols = np.array([0.45, 0.3, 0.22, 0.2, 0.19, 0.18, 0.21])
    prices = [cev_price(100.0, k, 0.5, s, 1.0, k >= 100.0) for k, s in zip(STRIKES, vols)]
    np.testing.assert_allclose(
        implied_vol_from_forward(np.array(prices), 100.0, STRIKES, 0.5), vols, atol=1e-7
    )


def test_cev_is_continuous_at_the_lognormal_limit():
    exact = cev_price(100.0, STRIKES, 0.5, 0.2, 1.0, True)
    for beta in (0.99, 1.01):
        np.testing.assert_allclose(cev_price(100.0, STRIKES, 0.5, 0.2, beta, True), exact, atol=0.02)


@pytest.mark.parametrize("beta", [0.5, -1.0, -4.0])
def test_cev_matches_simulation(beta):
    rng = np.random.default_rng(0)
    T, steps, sigma = 0.25, 250, 0.2
    x = np.ones(200_000)
    for _ in range(steps):
        x = np.where(x > 0, x + sigma * np.maximum(x, 1e-12) ** beta * np.sqrt(T / steps)
                     * rng.standard_normal(x.size) * (x > 0), 0.0)
        x = np.maximum(x, 0.0)
    payoff = np.maximum(100.0 * x[:, None] - STRIKES[2:5], 0.0)
    error = 4 * payoff.std(axis=0) / np.sqrt(x.size) + 0.01
    assert np.all(np.abs(payoff.mean(axis=0) - cev_price(100.0, STRIKES[2:5], T, sigma, beta, True)) < error)


@pytest.mark.parametrize("beta", [1.5, 1.0, 0.5, -4.0])
def test_cev_respects_put_call_parity(beta):
    call = cev_price(100.0, STRIKES, 0.5, 0.2, beta, True)
    put = cev_price(100.0, STRIKES, 0.5, 0.2, beta, False)
    np.testing.assert_allclose(call - put, 100.0 - STRIKES, atol=1e-8)


def test_cev_is_accurate_in_the_far_wing():
    vols = cev_implied_vol(100.0, np.linspace(80.0, 99.0, 20), 0.025, 0.13, -3.0)
    assert np.all(np.diff(vols) < 0) and vols[0] < 0.25


def test_cev_lower_beta_gives_a_steeper_skew():
    skews = []
    for beta in (0.5, -2.0, -6.0):
        vols = cev_implied_vol(100.0, np.array([90.0, 110.0]), 0.25, 0.2, beta)
        skews.append(vols[0] - vols[1])
    assert 0 < skews[0] < skews[1] < skews[2]


def test_heston_characteristic_function_is_a_martingale():
    assert abs(np.exp(heston_log_cf(-1j, 0.7, HESTON)) - 1.0) < 1e-12


@pytest.mark.parametrize("T", [0.02, 0.25, 2.0])
def test_heston_matches_adaptive_integration(T):
    for strike in (85.0, 100.0, 115.0):
        k = np.log(strike / 100.0)
        value, _ = quad(
            lambda u: np.real(np.exp(-1j * u * k + heston_log_cf(u - 0.5j, T, HESTON))) / (u**2 + 0.25),
            0.0, np.inf, limit=2000,
        )
        expected = 100.0 * (1.0 - np.exp(0.5 * k) / np.pi * value)
        assert heston_call_price(100.0, strike, T, HESTON) == pytest.approx(expected, abs=1e-5)


def test_heston_matches_simulation():
    terminal = simulate_heston(HESTON, 0.5)
    payoff = np.maximum(terminal[:, None] - STRIKES, 0.0)
    error = 4 * payoff.std(axis=0) / np.sqrt(terminal.size) + 0.02
    assert np.all(np.abs(payoff.mean(axis=0) - heston_call_price(100.0, STRIKES, 0.5, HESTON)) < error)


def test_heston_without_vol_of_vol_is_black_scholes():
    params = HestonParams(v0=0.04, kappa=1.0, theta=0.04, xi=1e-3, rho=0.0)
    np.testing.assert_allclose(heston_implied_vol(100.0, STRIKES, 0.5, params), 0.2, atol=1e-4)


def test_sabr_accepts_a_strike_equal_to_the_forward():
    vols = sabr_implied_vol(100.0, STRIKES, 0.25, 0.2, 1.0, -0.6, 1.5)
    neighbours = sabr_implied_vol(100.0, np.array([99.999, 100.001]), 0.25, 0.2, 1.0, -0.6, 1.5)
    assert vols[3] == pytest.approx(neighbours.mean(), abs=1e-6)
