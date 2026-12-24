import numpy as np
import pandas as pd
from scipy.stats import norm

def compute_errors(
    market_vol: np.ndarray,
    model_vol: np.ndarray
) -> pd.DataFrame:
    market_vol = np.asarray(market_vol)
    model_vol = np.asarray(model_vol)

    abs_error = model_vol - market_vol
    sq_error = abs_error ** 2

    with np.errstate(divide="ignore", invalid="ignore"):
        rel_error = abs_error / market_vol

    return pd.DataFrame({
        "market_vol": market_vol,
        "model_vol": model_vol,
        "abs_error": abs_error,
        "sq_error": sq_error,
        "rel_error": rel_error
    })

def compute_fit_metrics(errors: pd.DataFrame) -> dict:
    rmse = np.sqrt(errors["sq_error"].mean())
    mae = np.abs(errors["abs_error"]).mean()
    max_error = np.abs(errors["abs_error"]).max()

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MaxError": max_error
    }

def attach_surface_coordinates(
    errors: pd.DataFrame,
    strikes: np.ndarray,
    forwards: np.ndarray,
    maturities: np.ndarray
) -> pd.DataFrame:
    log_moneyness = np.log(np.asarray(strikes) / np.asarray(forwards))

    errors = errors.copy()
    errors["log_moneyness"] = log_moneyness
    errors["maturity"] = np.asarray(maturities)

    return errors

def bucket_errors(
    errors: pd.DataFrame,
    by: str,
    n_buckets: int = 10
) -> pd.DataFrame:
    buckets = pd.qcut(errors[by], n_buckets, duplicates="drop")

    return (
        errors
        .groupby(buckets)["abs_error"]
        .agg(["mean", "std", "max"])
        .reset_index()
    )


def rmse_table(errors: pd.DataFrame, by=None, column: str = "vol_error") -> pd.DataFrame:
    keys = ["scope", "model"] if by is None else ["scope", "model", by]
    squared = errors.assign(sq_error=errors[column] ** 2)
    table = squared.groupby(keys, observed=True)["sq_error"].mean() ** 0.5
    return table.unstack("model")[["CEV", "SABR", "Heston"]]


def hac_mean_test(x: np.ndarray, lags: int = 8) -> tuple:
    x = np.asarray(x, dtype=float)
    n = len(x)
    centred = x - x.mean()
    variance = centred @ centred / n
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        variance += 2.0 * weight * (centred[lag:] @ centred[:-lag]) / n
    t_stat = x.mean() / np.sqrt(variance / n)
    return x.mean(), t_stat, 2.0 * norm.sf(abs(t_stat))


def parameter_stability(params: pd.DataFrame, specs: dict, max_gap_days: int = 7) -> pd.DataFrame:
    rows = []
    surface = params[params["scope"] == "surface"].sort_values("date")
    for model, spec in specs.items():
        fitted = surface[surface["model"] == model].set_index("date")
        consecutive = fitted.index.to_series().diff().dt.days <= max_gap_days
        for name, lower, upper in zip(spec.names, spec.lower, spec.upper):
            series = fitted[name]
            at_bound = np.isclose(series, lower, rtol=0.01) | np.isclose(series, upper, rtol=0.01)
            change = series.diff()[consecutive].abs()
            rows.append({
                "model": model, "parameter": name, "median": series.median(),
                "q10": series.quantile(0.1), "q90": series.quantile(0.9),
                "median_weekly_change": change.median(),
                "relative_change": change.median() / abs(series.median()),
                "autocorrelation": series.corr(series.shift()[consecutive]),
                "share_at_bound": at_bound.mean(),
            })
    return pd.DataFrame(rows).set_index(["model", "parameter"])
