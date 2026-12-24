import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtr

from src.CEV import cev_implied_vol
from src.Heston import HestonParams, heston_implied_vol
from src.SABR import sabr_implied_vol

ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = ROOT / "src" / "historical_options.csv"
RESULTS_DIR = ROOT / "results"

SABR_BETA = 1.0
SLICE_KAPPA = 2.0


@dataclass
class ModelSpec:
    names: list
    level: str
    vol: Callable
    lower: list
    upper: list
    starts: Callable


def _cev_vol(theta, F, K, T):
    return cev_implied_vol(F, K, T, *theta)


def _sabr_vol(theta, F, K, T):
    alpha, rho, nu = theta
    return sabr_implied_vol(F, K, T, alpha, SABR_BETA, rho, nu)


def _heston_vol(theta, F, K, T):
    return heston_implied_vol(F, K, T, HestonParams(*theta))


def _heston_slice_vol(theta, F, K, T):
    # With a single maturity kappa and theta cannot be identified
    v0, xi, rho = theta
    return heston_implied_vol(F, K, T, HestonParams(v0, SLICE_KAPPA, v0, xi, rho))


CEV = ModelSpec(
    ["sigma", "beta"], "sigma", _cev_vol, [0.01, -60.0], [4.0, 3.0],
    lambda atm: [[atm, -3.0]],
)
SABR = ModelSpec(
    ["alpha", "rho", "nu"], "alpha", _sabr_vol, [0.001, -0.999, 0.001], [5.0, 0.999, 20.0],
    lambda atm: [[atm, -0.5, 1.5]],
)
HESTON = ModelSpec(
    ["v0", "kappa", "theta", "xi", "rho"], "v0", _heston_vol,
    [1e-4, 0.01, 1e-4, 0.01, -0.999], [4.0, 100.0, 1.0, 40.0, 0.999],
    lambda atm: [
        [atm**2, 3.0, atm**2, 1.5, -0.6],
        [atm**2, 12.0, 0.05, 3.0, -0.7],
        [atm**2, 40.0, atm**2, 6.0, -0.7],
    ],
)
HESTON_SLICE = ModelSpec(
    ["v0", "xi", "rho"], "v0", _heston_slice_vol, [1e-4, 0.01, -0.999], [4.0, 30.0, 0.999],
    lambda atm: [[atm**2, 1.5, -0.6]],
)

SURFACE_MODELS = {"CEV": CEV, "SABR": SABR, "Heston": HESTON}
SLICE_MODELS = {"CEV": CEV, "SABR": SABR, "Heston": HESTON_SLICE}


def split_maturities(df):
    return [
        (g["forward_price"].iloc[0], g["strike"].to_numpy(), g["T"].iloc[0],
         g["impliedVolatility"].to_numpy())
        for _, g in df.groupby("T", sort=True)
    ]


def model_vols(spec, theta, maturities):
    return np.concatenate([spec.vol(theta, F, K, T) for F, K, T, _ in maturities])


def atm_vol(maturities):
    F, K, _, vols = min(maturities, key=lambda m: abs(m[2] - 30 / 365))
    return float(np.interp(0.0, np.log(K / F), vols))


def calibrate(spec, maturities, fixed=None):
    market = np.concatenate([m[3] for m in maturities])
    atm = atm_vol(maturities)
    lower, upper = np.array(spec.lower), np.array(spec.upper)

    if fixed is not None:
        # Only the level is estimated, while the other parameters stay the ones given
        i = spec.names.index(spec.level)
        free = np.array([i])
        starts = [np.array(fixed, dtype=float)]
        level_guess = spec.starts(atm)[0][i]
        starts[0][i] = level_guess
    else:
        free = np.arange(len(spec.names))
        starts = [np.array(s, dtype=float) for s in spec.starts(atm)]

    best = None
    for start in starts:
        start = np.clip(start, lower + 1e-6, upper - 1e-6)

        def residuals(x):
            theta = start.copy()
            theta[free] = x
            return 100.0 * (model_vols(spec, theta, maturities) - market)

        fit = least_squares(
            residuals, start[free], bounds=(lower[free], upper[free]),
            x_scale=np.maximum(np.abs(start[free]), 0.1), max_nfev=200,
        )
        if best is None or fit.cost < best[1].cost:
            theta = start.copy()
            theta[free] = fit.x
            best = theta, fit
    return best[0], best[1].success


def undiscounted_otm_price(F, K, T, vol):
    total = vol * np.sqrt(T)
    d1 = -np.log(K / F) / total + 0.5 * total
    sign = np.where(K < F, -1.0, 1.0)
    return sign * (F * ndtr(sign * d1) - K * ndtr(sign * (d1 - total)))


def quote_errors(df, vols):
    F, K, T = (df[c].to_numpy() for c in ("forward_price", "strike", "T"))
    price = np.exp(-df["r"].to_numpy() * T) * undiscounted_otm_price(F, K, T, vols)
    return pd.DataFrame({
        "date": df["date"].to_numpy(), "T": T, "log_moneyness": df["log_moneyness"].to_numpy(),
        "vol_error": vols - df["impliedVolatility"].to_numpy(),
        "price_error": price - df["mid"].to_numpy(),
        "inside_spread": (price >= df["bid"].to_numpy()) & (price <= df["ask"].to_numpy()),
    })


def fit_date(df):
    df = df.sort_values(["T", "strike"])
    maturities = split_maturities(df)
    date, errors, params = df["date"].iloc[0], [], []

    for name, spec in SURFACE_MODELS.items():
        theta, success = calibrate(spec, maturities)
        vols = model_vols(spec, theta, maturities)
        errors.append(quote_errors(df, vols).assign(model=name, scope="surface"))
        params.append({
            "date": date, "model": name, "scope": "surface", "T": np.nan, "success": success,
            **dict(zip(spec.names, theta)),
        })
    for name, spec in SLICE_MODELS.items():
        vols = []
        for maturity in maturities:
            theta, success = calibrate(spec, [maturity])
            vols.append(model_vols(spec, theta, [maturity]))
            params.append({
                "date": date, "model": name, "scope": "slice", "T": maturity[2], "success": success,
                **dict(zip(spec.names, theta)),
            })
        errors.append(quote_errors(df, np.concatenate(vols)).assign(model=name, scope="slice"))
    return pd.concat(errors, ignore_index=True), pd.DataFrame(params)


def price_with_old_parameters(args):
    df, old_params = args
    df = df.sort_values(["T", "strike"])
    maturities = split_maturities(df)
    errors = []
    for name, spec in SURFACE_MODELS.items():
        old = old_params.loc[name, spec.names].to_numpy(dtype=float)
        vols = model_vols(spec, old, maturities)
        errors.append(quote_errors(df, vols).assign(model=name, scope="frozen"))
        theta, _ = calibrate(spec, maturities, fixed=old)
        vols = model_vols(spec, theta, maturities)
        errors.append(quote_errors(df, vols).assign(model=name, scope="level_only"))
    return pd.concat(errors, ignore_index=True)


def run_comparison(panel, workers=4, max_gap_days=7):
    dates = [g for _, g in panel.groupby("date", sort=True) if g["T"].nunique() >= 2]
    with ProcessPoolExecutor(workers) as executor:
        fits = list(executor.map(fit_date, dates, chunksize=4))
        tasks = []
        for previous, current, (_, params) in zip(dates, dates[1:], fits):
            if (current["date"].iloc[0] - previous["date"].iloc[0]).days <= max_gap_days:
                surface = params[params["scope"] == "surface"].set_index("model")
                tasks.append((current, surface))
        out_of_sample = list(executor.map(price_with_old_parameters, tasks, chunksize=4))
    errors = pd.concat([f[0] for f in fits] + out_of_sample, ignore_index=True)
    params = pd.concat([f[1] for f in fits], ignore_index=True)
    return errors, params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    panel = pd.read_csv(PANEL_PATH, parse_dates=["date", "expiration_date"])
    errors, params = run_comparison(panel, workers=args.workers)
    RESULTS_DIR.mkdir(exist_ok=True)
    errors.to_parquet(RESULTS_DIR / "comparison_errors.parquet", index=False)
    params.to_csv(RESULTS_DIR / "comparison_parameters.csv", index=False)
    print(errors.groupby(["scope", "model"])["vol_error"].agg(lambda e: np.sqrt((e**2).mean())))


if __name__ == "__main__":
    main()
