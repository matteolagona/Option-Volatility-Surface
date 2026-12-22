import numpy as np
import pandas as pd

from src.black_scholes import bs_vega
from src.implied_vol import implied_volatility


def dividend_yield_from_info(info: dict) -> float:
    """
    Yahoo reports `dividendYield` in percent (1.07 means 1.07%).
    Every formula in this project needs a decimal (0.0107).
    """
    q = (info.get("dividendYield") or 0.0) / 100.0

    if not (0.0 <= q < 0.15):
        raise ValueError(f"Implausible dividend yield: {q:.2%}. Check the units.")

    return q


def add_model_inputs(df: pd.DataFrame, spot: float, r: float, q: float) -> pd.DataFrame:
    """Forward, log-moneyness, implied volatility from the mid price, and vega."""
    df = df.copy()

    df["spot_price"] = spot
    df["r"] = r
    df["div_yld"] = q
    df["forward_price"] = spot * np.exp((r - q) * df["T"])
    df["log_moneyness"] = np.log(df["strike"] / df["forward_price"])

    df["iv_mid"] = [
        implied_volatility(price=p, S=spot, K=k, T=t, r=r, option_type=o, q=q)
        for p, k, t, o in zip(df["mid"], df["strike"], df["T"], df["options_type"])
    ]
    df["vega"] = [
        bs_vega(S=spot, K=k, T=t, r=r, sigma=s, q=q)
        for k, t, s in zip(df["strike"], df["T"], df["iv_mid"])
    ]
    df["tot_variance"] = df["iv_mid"] ** 2 * df["T"]

    return df


def filter_quotes(
    df: pd.DataFrame,
    otm_only: bool = True,
    max_abs_k: float = 0.30,
    min_quotes: int = 10,
    atm_margin: float = 0.02
) -> pd.DataFrame:
    """
    Keep usable quotes, then keep expiries that have enough of them on
    both sides of the forward. An expiry without near-the-money quotes
    cannot pin down the level of the smile.
    """
    df = df[df["log_moneyness"].abs() <= max_abs_k]
    df = df[df["iv_mid"].between(0.01, 3.0)]

    if otm_only:
        is_call = df["options_type"] == "call"
        df = df[is_call == (df["strike"] >= df["forward_price"])]

    k = df.groupby("expiration_date")["log_moneyness"]
    keep = (
        (k.transform("count") >= min_quotes)
        & (k.transform("min") <= -atm_margin)
        & (k.transform("max") >= atm_margin)
    )
    return df[keep].reset_index(drop=True)
