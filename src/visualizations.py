import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_vol_smile(
    strikes: np.ndarray,
    market_vol: np.ndarray,
    model_vol: np.ndarray,
    maturity: float,
    forward: float,
    model_name: str = "Model"
):
    log_moneyness = np.log(strikes / forward)

    plt.figure(figsize=(8, 5))
    plt.plot(log_moneyness, market_vol, "o", label="Market")
    plt.plot(log_moneyness, model_vol, "-", label=model_name)
    plt.xlabel("Log-moneyness")
    plt.ylabel("Implied Volatility")
    plt.title(f"Volatility Smile (T = {maturity:.2f})")
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_atm_term_structure(
    maturities: np.ndarray,
    market_atm_vol: np.ndarray,
    model_atm_vol: np.ndarray,
    model_name: str = "Model"
):
    plt.figure(figsize=(8, 5))
    plt.plot(maturities, market_atm_vol, "o-", label="Market")
    plt.plot(maturities, model_atm_vol, "s--", label=model_name)
    plt.xlabel("Maturity")
    plt.ylabel("ATM Implied Volatility")
    plt.title("ATM Volatility Term Structure")
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_errors_vs_moneyness(
    errors: pd.DataFrame,
    maturity: float = None
):
    data = errors.copy()

    if maturity is not None:
        data = data[data["maturity"] == maturity]

    plt.figure(figsize=(8, 5))
    plt.scatter(
        data["log_moneyness"],
        data["abs_error"],
        alpha=0.7
    )
    plt.xlabel("Log-moneyness")
    plt.ylabel("Absolute Error")
    plt.title("Calibration Errors vs Moneyness")
    plt.grid(True)
    plt.show()

def plot_errors_vs_maturity(errors: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    plt.scatter(
        errors["maturity"],
        errors["abs_error"],
        alpha=0.7
    )
    plt.xlabel("Maturity")
    plt.ylabel("Absolute Error")
    plt.title("Calibration Errors vs Maturity")
    plt.grid(True)
    plt.show()

def plot_error_distribution(errors: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    plt.hist(
        errors["abs_error"],
        bins=30,
        edgecolor="black"
    )
    plt.xlabel("Absolute Error")
    plt.ylabel("Frequency")
    plt.title("Distribution of Calibration Errors")
    plt.grid(True)
    plt.show()

MODEL_COLORS = {"CEV": "tab:green", "SABR": "tab:red", "Heston": "tab:blue"}

def plot_model_smiles(slices: list, curves: dict):
    fig, axes = plt.subplots(1, len(slices), figsize=(5 * len(slices), 4.5), squeeze=False)
    for ax, (F, K, T, vols) in zip(axes[0], slices):
        ax.plot(np.log(K / F), vols, "o", color="black", alpha=0.4, ms=4, label="Market")
        for model, curve in curves.items():
            k_grid, model_vol = curve[T]
            ax.plot(k_grid, model_vol, color=MODEL_COLORS[model], lw=2, label=model)
        ax.set_xlabel("Log-moneyness")
        ax.set_title(f"T = {T:.2f}")
        ax.grid(True, alpha=0.3)
    axes[0][0].set_ylabel("Implied Volatility")
    axes[0][0].legend()
    fig.tight_layout()
    plt.show()

def plot_rmse_history(rmse_by_date: pd.DataFrame, atm_vol: pd.Series):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, height_ratios=[1, 2])
    axes[0].plot(atm_vol.index, atm_vol, color="black", lw=1)
    axes[0].set_ylabel("ATM volatility")
    for model in rmse_by_date:
        axes[1].plot(rmse_by_date.index, rmse_by_date[model], color=MODEL_COLORS[model], lw=1.2, label=model)
    axes[1].set_ylabel("RMSE on the implied volatility")
    axes[1].set_yscale("log")
    axes[1].legend(ncol=3, loc="upper right")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_parameter_history(params: pd.DataFrame, specs: dict):
    names = [(model, name) for model, spec in specs.items() for name in spec.names]
    rows = int(np.ceil(len(names) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(13, 2.1 * rows), sharex=True)
    for ax, (model, name) in zip(axes.T.ravel(), names):
        series = params[params["model"] == model].set_index("date")[name]
        ax.plot(series.index, series, color=MODEL_COLORS[model], lw=1)
        ax.set_title(f"{model}: {name}", fontsize=10)
        ax.grid(True, alpha=0.3)
    for ax in axes.T.ravel()[len(names):]:
        ax.set_visible(False)
    fig.tight_layout()
    plt.show()
