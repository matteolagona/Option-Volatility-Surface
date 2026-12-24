from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from src.implied_vol import implied_volatility

TICKER = "SPY"
RATE_TICKER = "^IRX"
OUTPUT_PATH = Path(__file__).resolve().parent / "options_data.csv"

MAX_REL_SPREAD = 0.20
MIN_T, MAX_T = 7 / 365.0, 2.0
MAX_ABS_LOG_MONEYNESS = 0.30
MIN_IV, MAX_IV = 0.01, 3.0
MIN_STRIKES = 10
PARITY_WINDOW = 0.03


def trailing_dividend_yield(dividends, spot_price, today):
    # Yahoo's own dividendYield field changes unit between versions of yfinance
    dates = dividends.index.tz_localize(None).normalize()
    last_year = (dates > today - pd.DateOffset(years=1)) & (dates <= today)
    return float(dividends[last_year].sum() / spot_price)


def parity_forward(chain, spot_price, r, T, window=PARITY_WINDOW):
    quoted = chain[chain["bid"] > 0]
    mids = quoted.pivot_table(index="strike", columns="options_type", values="mid")
    if not {"call", "put"} <= set(mids.columns):
        return np.nan
    mids = mids.dropna()
    mids = mids[np.abs(mids.index / spot_price - 1.0) <= window]
    if mids.empty:
        return np.nan
    forwards = mids.index + np.exp(r * T) * (mids["call"] - mids["put"])
    return float(np.median(forwards))


def fetch_chains(ticker):
    frames = []
    for expiration in ticker.options:
        chain = ticker.option_chain(expiration)
        for options_type, side in (("call", chain.calls), ("put", chain.puts)):
            side = side.copy()
            side["options_type"] = options_type
            side["expiration_date"] = pd.Timestamp(expiration)
            frames.append(side)
    if not frames:
        raise ValueError("No options data could be fetched.")
    return pd.concat(frames, ignore_index=True)


def add_model_inputs(df, spot_price, today, r, div_yld):
    df = df.copy()
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["rel_spread"] = (df["ask"] - df["bid"]) / df["mid"]
    df["days_to_expiration"] = (df["expiration_date"] - today).dt.days
    df["T"] = df["days_to_expiration"] / 365.0
    df["spot_price"] = spot_price
    df["r"] = r
    df["div_yld"] = div_yld
    df = df[(df["T"] >= MIN_T) & (df["T"] <= MAX_T)].copy()

    forwards = {
        expiration: parity_forward(chain, spot_price, r, chain["T"].iloc[0])
        for expiration, chain in df.groupby("expiration_date")
    }
    df["forward_price"] = df["expiration_date"].map(forwards)
    df["implied_div_yld"] = r - np.log(df["forward_price"] / spot_price) / df["T"]
    df["log_moneyness"] = np.log(df["strike"] / df["forward_price"])
    return df.dropna(subset=["forward_price"])


def filter_quotes(df):
    df = df[(df["bid"] > 0) & (df["ask"] > 0)]
    print(f"Count after dropping missing quotes: {len(df)}")

    df = df[(df["volume"] > 1) & (df["openInterest"] > 10)]
    print(f"Count after volume and open interest filter: {len(df)}")

    df = df[df["rel_spread"] <= MAX_REL_SPREAD]
    print(f"Count after relative spread filter: {len(df)}")

    is_call = df["options_type"] == "call"
    out_of_the_money = np.where(is_call, df["log_moneyness"] >= 0, df["log_moneyness"] <= 0)
    df = df[out_of_the_money & (df["log_moneyness"].abs() <= MAX_ABS_LOG_MONEYNESS)]
    print(f"Count after moneyness filter: {len(df)}")
    return df


def add_implied_volatility(df):
    df = df.rename(columns={"impliedVolatility": "yahoo_implied_volatility"})
    df["impliedVolatility"] = [
        implied_volatility(
            price=row.mid, S=row.spot_price, K=row.strike, T=row.T, r=row.r,
            option_type=row.options_type, q=row.implied_div_yld,
        )
        for row in df.itertuples()
    ]
    df = df[df["impliedVolatility"].between(MIN_IV, MAX_IV)].copy()
    df["tot_variance"] = df["impliedVolatility"] ** 2 * df["T"]
    return df


def main():
    ticker = yf.Ticker(TICKER)
    hist = ticker.history(period="5d")
    if hist.empty:
        raise ValueError("Could not find history data.")
    today = hist.index[-1].tz_localize(None).normalize()
    spot_price = float(hist["Close"].iloc[-1])
    r = float(yf.Ticker(RATE_TICKER).history(period="5d")["Close"].iloc[-1]) / 100.0
    div_yld = trailing_dividend_yield(ticker.dividends, spot_price, today)
    print(f"Date: {today.date()} | spot: {spot_price:.2f} | r: {r:.4f} | dividend yield: {div_yld:.4f}")

    raw = fetch_chains(ticker)
    print(f"Initial raw count: {len(raw)} options across {raw['expiration_date'].nunique()} expirations")

    df = add_model_inputs(raw, spot_price, today, r, div_yld)
    df = add_implied_volatility(filter_quotes(df))
    df = df[df.groupby("expiration_date")["strike"].transform("count") >= MIN_STRIKES]
    if df.empty:
        raise ValueError("No options left after filtering.")

    df = df.sort_values(["expiration_date", "strike"])
    df.insert(0, "snapshot_date", today)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Final dataset contains {len(df)} options across {df['expiration_date'].nunique()} expirations.")


if __name__ == "__main__":
    main()
