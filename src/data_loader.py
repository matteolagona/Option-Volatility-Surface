"""
Build src/options_data.csv.

    python -m src.data_loader             download today's SPY chain
    python -m src.data_loader --rebuild   recompute the derived columns of the saved snapshot
"""
import argparse
from pathlib import Path

import pandas as pd

from src.preprocessing import add_model_inputs, dividend_yield_from_info, filter_quotes

RISK_FREE_RATE = 0.03
OUTPUT_PATH = Path(__file__).resolve().parent / "options_data.csv"


def download_chain() -> tuple[pd.DataFrame, float, float]:
    import yfinance as yf

    ticker = yf.Ticker("SPY")
    hist = ticker.history(period="5d")
    if hist.empty:
        raise ValueError("Could not find history data.")

    hist.index = hist.index.tz_convert(None).normalize()
    today = hist.index[-1]
    spot = float(hist["Close"].iloc[-1])
    q = dividend_yield_from_info(ticker.info)
    print(f"Reference Spot Price: {spot:.2f} (Date: {today.date()}), dividend yield {q:.2%}")

    frames = []
    for expiry in ticker.options:
        days = (pd.Timestamp(expiry) - today).days
        if days <= 0:
            continue
        try:
            chain = ticker.option_chain(expiry)
        except Exception as e:
            print(f"Skipping expiration {expiry} due to error: {e}")
            continue

        cycle = pd.concat([
            chain.calls.assign(options_type="call"),
            chain.puts.assign(options_type="put"),
        ])
        cycle["mid"] = 0.5 * (cycle["bid"] + cycle["ask"])
        cycle["expiration_date"] = pd.Timestamp(expiry)
        cycle["days_to_expiration"] = days
        cycle["T"] = days / 365.0
        frames.append(cycle)

    if not frames:
        raise ValueError("No options data could be fetched.")

    df = pd.concat(frames, ignore_index=True)
    print(f"Initial raw count: {len(df)}")

    df = df.dropna(subset=["bid", "ask"])
    df = df[df["ask"] > 0].copy()
    df["rel_spread"] = (df["ask"] - df["bid"]) / df["mid"]
    df = df[(df["volume"] > 1) & (df["openInterest"] > 10)]
    df = df[(df["rel_spread"] <= 0.20) & (df["T"] >= 7 / 365.0) & (df["T"] <= 2.0)]

    return df, spot, q


def main(rebuild: bool = False) -> None:
    if rebuild:
        # The snapshot of 3 February 2026 has no out-of-the-money puts just below spot,
        # so its in-the-money calls have to be kept to cover that range.
        df = pd.read_csv(OUTPUT_PATH)
        spot, q = float(df["spot_price"].iloc[0]), float(df["div_yld"].iloc[0])
        otm_only = False
    else:
        df, spot, q = download_chain()
        otm_only = True

    df = filter_quotes(add_model_inputs(df, spot, RISK_FREE_RATE, q), otm_only=otm_only)
    if df.empty:
        raise ValueError("No quotes left after filtering.")

    print(f"Final dataset contains {len(df)} options across {df['expiration_date'].nunique()} expirations.")
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved file to: {OUTPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    main(**vars(parser.parse_args()))
