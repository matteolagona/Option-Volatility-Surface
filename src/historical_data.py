import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from src.data_loader import MAX_ABS_LOG_MONEYNESS, MAX_REL_SPREAD, MIN_IV, MAX_IV, parity_forward
from src.implied_vol import implied_volatility

API_URL = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"
TICKER = "SPY"
RATE_TICKER = "^IRX"
OUTPUT_PATH = Path(__file__).resolve().parent / "historical_options.csv"

FIRST_DATE = "2019-10-02"
LAST_DATE = "2026-12-16"
ROW_LIMIT = 1000
DATES_PER_QUERY = 6
MIN_STRIKES = 10
MIN_BID = 0.05

COLUMNS = [
    "date", "expiration_date", "T", "strike", "options_type", "bid", "ask", "mid",
    "spot_price", "r", "forward_price", "log_moneyness", "impliedVolatility",
]


def fetch_quotes(dates, retries=4):
    date_list = ", ".join(f"'{d}'" for d in dates)
    query = (
        "SELECT date, expiration, strike, call_put, bid, ask FROM option_chain "
        f"WHERE act_symbol = '{TICKER}' AND date IN ({date_list})"
    )
    for attempt in range(retries):
        try:
            response = requests.get(API_URL, params={"q": query}, timeout=120)
            payload = response.json()
            if payload["query_execution_status"] in ("Success", "RowLimit"):
                rows = payload.get("rows") or []
                break
        except (requests.RequestException, ValueError, KeyError):
            pass
        time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"Download failed for {dates}")

    # The API cuts the answer at its row limit without any error
    if len(rows) >= ROW_LIMIT:
        if len(dates) == 1:
            raise RuntimeError(f"Too many rows for a single date: {dates}")
        half = len(dates) // 2
        return fetch_quotes(dates[:half]) + fetch_quotes(dates[half:])
    return rows


def download_quotes(dates, workers=4):
    batches = [dates[i:i + DATES_PER_QUERY] for i in range(0, len(dates), DATES_PER_QUERY)]
    with ThreadPoolExecutor(workers) as executor:
        rows = [row for batch in executor.map(fetch_quotes, batches) for row in batch]
    raw = pd.DataFrame(rows)
    raw["date"] = pd.to_datetime(raw["date"])
    raw["expiration_date"] = pd.to_datetime(raw["expiration"])
    raw["options_type"] = raw["call_put"].str.lower()
    raw[["strike", "bid", "ask"]] = raw[["strike", "bid", "ask"]].astype(float)
    return raw.drop(columns=["expiration", "call_put"])


def download_market_series(first_date, last_date):
    end = pd.Timestamp(last_date) + pd.Timedelta(days=5)
    start = pd.Timestamp(first_date) - pd.Timedelta(days=10)
    closes = {}
    for name, ticker in (("spot_price", TICKER), ("r", RATE_TICKER)):
        history = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)
        closes[name] = history["Close"].tz_localize(None).rename_axis("date")
        closes[name].index = closes[name].index.normalize()
    market = pd.DataFrame(closes).sort_index().ffill()
    market["r"] /= 100.0
    return market


def build_panel(raw, market):
    df = raw.merge(market, left_on="date", right_index=True, how="inner")
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["T"] = (df["expiration_date"] - df["date"]).dt.days / 365.0

    slices = []
    for (_, _), chain in df.groupby(["date", "expiration_date"]):
        T, r = chain["T"].iloc[0], chain["r"].iloc[0]
        forward = parity_forward(chain, chain["spot_price"].iloc[0], r, T)
        if not np.isfinite(forward):
            continue
        chain = chain.assign(
            forward_price=forward, log_moneyness=np.log(chain["strike"] / forward)
        )
        rel_spread = (chain["ask"] - chain["bid"]) / chain["mid"]
        is_call = chain["options_type"] == "call"
        out_of_the_money = np.where(is_call, chain["strike"] >= forward, chain["strike"] < forward)
        chain = chain[
            (chain["bid"] >= MIN_BID) & (rel_spread >= 0) & (rel_spread <= MAX_REL_SPREAD)
            & out_of_the_money & (chain["log_moneyness"].abs() <= MAX_ABS_LOG_MONEYNESS)
        ].copy()
        chain["impliedVolatility"] = [
            implied_volatility(row.mid, forward * np.exp(-r * T), row.strike, T, r, row.options_type)
            for row in chain.itertuples()
        ]
        chain = chain[chain["impliedVolatility"].between(MIN_IV, MAX_IV)]
        if len(chain) >= MIN_STRIKES:
            slices.append(chain)

    panel = pd.concat(slices, ignore_index=True)
    return panel.sort_values(["date", "expiration_date", "strike"])[COLUMNS]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=FIRST_DATE)
    parser.add_argument("--end", default=LAST_DATE)
    parser.add_argument("--raw", help="optional file in which the raw quotes are saved")
    args = parser.parse_args()

    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(args.start, args.end, freq="W-WED")]
    raw = download_quotes(dates)
    if args.raw:
        raw.to_csv(args.raw, index=False)
    print(f"Raw quotes: {len(raw)} on {raw['date'].nunique()} of {len(dates)} Wednesdays")

    panel = build_panel(raw, download_market_series(args.start, args.end))
    panel.to_csv(OUTPUT_PATH, index=False, float_format="%.6f")
    print(f"Final panel: {len(panel)} options on {panel['date'].nunique()} dates")


if __name__ == "__main__":
    main()
