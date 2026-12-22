import numpy as np
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from scipy.optimize import least_squares

from src.SVI import svi_total_variance, SVIParams
from src.SABR import sabr_implied_vol


@dataclass
class CalibrationResult:
    params: Dict[str, float]
    success: bool
    message: str
    cost: float
    nfev: int


# Starting points and bounds shared by the notebooks.
# SVI: [a, b, rho, m, sigma]
# b <= 1 keeps the wing slope b * (1 + |rho|) at or below 2, the no-arbitrage limit
# for total variance. rho <= 0 is the usual sign for equity skew: with few quotes on
# the call side, the data alone cannot tell it apart from the other parameters.
SVI_STARTS = [
    [0.005, 0.10, -0.5, 0.00, 0.10],
    [0.001, 0.05, -0.7, 0.05, 0.05],
    [0.010, 0.20, -0.3, 0.00, 0.20],
    [0.002, 0.10, -0.9, 0.10, 0.03],
]
SVI_BOUNDS = (
    [-1.0, 0.0, -0.999, -0.5, 0.005],
    [1.0, 1.0, 0.0, 0.5, 5.0],
)

# SABR with fixed beta: [alpha, rho, nu]
SABR_STARTS = [
    [0.15, -0.5, 1.0],
    [0.20, -0.7, 3.0],
    [0.12, -0.8, 6.0],
]
SABR_BOUNDS = (
    [0.001, -0.999, 0.001],
    [5.0, 0.999, 30.0],
)


def _best_of(objective, initial_guess, bounds, args):
    """Run the optimizer from every initial guess and keep the lowest cost."""
    runs = [
        least_squares(objective, x0=x0, bounds=bounds, args=args, x_scale="jac", max_nfev=2000)
        for x0 in np.atleast_2d(initial_guess)
    ]
    return min(runs, key=lambda res: res.cost)


def svi_objective(
    theta: np.ndarray,
    log_moneyness: np.ndarray,
    total_variance_mkt: np.ndarray,
    maturity: float,
    weights: Optional[np.ndarray] = None
) -> np.ndarray:
    params = SVIParams(*theta)
    w_model = svi_total_variance(log_moneyness, params)
    # dw = 2 * sigma * T * dsigma, so this puts the residual in volatility units
    # and lets SVI and SABR minimise the same error.
    residuals = (w_model - total_variance_mkt) / (2.0 * np.sqrt(total_variance_mkt * maturity))

    if weights is not None:
        residuals = residuals * np.sqrt(weights / np.mean(weights))

    return residuals


def calibrate_svi(
    log_moneyness: np.ndarray,
    implied_vol: np.ndarray,
    maturity: float,
    initial_guess: np.ndarray,
    bounds: tuple,
    weights: Optional[np.ndarray] = None
) -> CalibrationResult:
    total_variance_mkt = implied_vol ** 2 * maturity

    res = _best_of(
        svi_objective,
        initial_guess,
        bounds,
        args=(log_moneyness, total_variance_mkt, maturity, weights)
    )

    param_names = ["a", "b", "rho", "m", "sigma"]
    params = dict(zip(param_names, res.x))

    return CalibrationResult(
        params=params,
        success=res.success,
        message=res.message,
        cost=res.cost,
        nfev=res.nfev
    )


def sabr_objective(
    theta: np.ndarray,
    strikes: np.ndarray,
    forward: float,
    maturity: float,
    implied_vol_mkt: np.ndarray,
    beta: float,
    weights: Optional[np.ndarray] = None
) -> np.ndarray:
    alpha, rho, nu = theta

    iv_model = sabr_implied_vol(
        F=forward,
        K=strikes,
        T=maturity,
        alpha=alpha,
        beta=beta,
        rho=rho,
        nu=nu
    )

    residuals = iv_model - implied_vol_mkt

    if weights is not None:
        residuals = residuals * np.sqrt(weights / np.mean(weights))

    return residuals


def calibrate_sabr(
    strikes: np.ndarray,
    implied_vol: np.ndarray,
    forward: float,
    maturity: float,
    beta: float,
    initial_guess: np.ndarray,
    bounds: tuple,
    weights: Optional[np.ndarray] = None
) -> CalibrationResult:
    res = _best_of(
        sabr_objective,
        initial_guess,
        bounds,
        args=(strikes, forward, maturity, implied_vol, beta, weights)
    )

    param_names = ["alpha", "rho", "nu"]
    params = dict(zip(param_names, res.x))

    return CalibrationResult(
        params=params,
        success=res.success,
        message=res.message,
        cost=res.cost,
        nfev=res.nfev
    )
