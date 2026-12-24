# Volatility Surface Calibration and Stochastic Volatility Models for SPY Options

Author: Matteo Lagona

This project analyses the implied volatility of options on the SPDR S&P 500 ETF Trust (SPY) and calibrates two of the most used models to describe it, the Stochastic Volatility Inspired (SVI) and the Stochastic Alpha, Beta, Rho (SABR). The two are then compared on their calibration error and on the interpretation they allow. SABR is also compared with the Constant Elasticity of Variance (CEV) and the Heston models on almost seven years of historical option prices, looking at the pricing accuracy and at the stability of the parameters.

## 1 Introduction

When pricing options a single constant volatility is generally not realistic, rather the implied volatility changes with the strike and the maturity, forming what is known as the volatility surface. The surface is needed in the pricing of exotic derivatives, hedging and risk management. Given the need to have a value for any strike and maturity while the market only quotes some of them, we focus on models which are able to fill the gaps in a controlled way.

SVI is a parametric description of the total variance of a single maturity, while SABR comes from a stochastic process for the forward price and its volatility. They answer the same question from two different sides, one is a shape and the other a dynamic. It is therefore important to compare the two and investigate the results.

Later, we extend the analysis to other dynamics. In the CEV the volatility only depends on the price, in SABR it has its own source of randomness and in Heston it is random but returns to a long-run level. One day is not enough to choose between them, hence we fit the three models every week from 2020 to 2026 and we check whether the parameters of one week are still useful in the next one.

## 2 Data

We collected the option chains of SPY from Yahoo Finance via `yfinance` for a single day, 22 December 2026. The snapshot is stored in `src/options_data.csv` and contains 2261 options across 24 maturities, from 7 days to around 2 years. The risk-free rate is assumed to be flat and equal to the yield of the 13-week Treasury bill, while the forward price of each maturity is obtained from the put-call parity, which also gives the implied dividend yield. The options are treated as European and the implied volatilities are computed by inverting the mid-prices. Quotes with a wide bid-ask spread, low volume or low open interest are removed, and only out-of-the-money options with $|k| \leq 0.30$ are kept, where $k = \ln(K/F)$ is the log-moneyness with respect to the forward price. The full list of filters is in Notebook 1.

The historical quotes come from the public `options` database of DoltHub and are stored in `src/historical_options.csv`. We use 16,834 options on 337 Wednesdays, from Mar. 2020 to Dec. 2026, with maturities between 12 and 65 days. The filters are the same except for the volume and the open interest, which are not available, and for the quotes with a bid below $0.05, which are removed.

## 3 Models and Calibration

SVI models the total variance $w = \sigma_{imp}^2 T$ with five parameters for each maturity:

$$ w(k) = a + b \left( \rho (k - m) + \sqrt{(k - m)^2 + \sigma^2} \right) $$

SABR is calibrated through the approximation of Hagan, which gives the implied volatility in closed form. We fix $\beta = 1$ so that only $\alpha$, $\rho$ and $\nu$ are estimated.

Both models are fitted one maturity at a time with `scipy.optimize.least_squares`, giving the same weight to each option and imposing bounds on the parameters. SVI is fitted on the total variance and SABR on the implied volatility. The fit is then evaluated on the implied volatility for both, via the root mean squared error, the mean absolute error and the maximum error.

The three dynamics are fitted on the implied volatility in two ways: with one set of parameters for each maturity, and with a single set for all the maturities of the day. The price of the CEV is in closed form through the noncentral $\chi^2$ distribution, while the one of Heston is obtained by integrating the characteristic function. In the first case Heston has $\kappa = 2$ and $\theta = v_0$, since a single maturity cannot identify all of its five parameters.

## 4 Results

### 4.1 SVI and SABR

| Model | RMSE | MAE | Maximum error |
|---|---|---|---|
| SVI | 0.0035 | 0.0015 | 0.133 |
| SABR | 0.0048 | 0.0026 | 0.137 |

Table 1: Errors on the implied volatility over the 2261 options.

Both models converge on all the maturities. SVI is closer to the market on average, which is expected since it has five parameters against three, although between three and six months the errors of SABR are similar or lower. The maximum error comes for both from a single quote which is not consistent with the strikes around it. The parameters of SABR change smoothly with the maturity while the ones of SVI are hard to interpret one by one, so the choice between the two may depend on whether the goal is to interpolate the surface or to understand its dynamics.

### 4.2 Heston, CEV, and SABR on historical data

| | CEV | SABR | Heston |
|---|---|---|---|
| RMSE, one set for each maturity | 0.0132 | 0.0059 | 0.0131 |
| RMSE, one set for all the maturities | 0.0297 | 0.0231 | 0.0105 |
| RMSE with the shape of the previous week | 0.0313 | 0.0248 | 0.0172 |
| RMSE with all the parameters of the previous week | 0.0451 | 0.0413 | 0.0354 |

Table 2: Errors on the implied volatility, 337 weekly dates (325 for the last two rows).

From the results in Table 2 we can see that SABR is the most accurate on a single maturity and Heston on more than one maturity. Both results are significant and hold in at least 97% of the dates. The CEV cannot reproduce the right side of the smile, where its error is more than four times the one of SABR, however on the left side it is not far from it.

The parameters tell a different story. The ones of the CEV and SABR change by less than 10% in a normal week, while for Heston the speed of mean reversion changes by 32% and the initial variance by 69%, because with short maturities different combinations of the parameters give almost the same smile. So when the shape is the one of the previous week the error of Heston increases by 64%, against 7% for SABR and 5% for the CEV, although it still remains the lowest.

These results indicate there is no "best" model for all cases. SABR might be preferred for interpolating the smile of one maturity, Heston for products which depend on several of them and the CEV as a simple benchmark. When the volatility is above 20% and the parameters are not updated the three models are almost equivalent, meaning that in a crisis it matters more how often the model is calibrated.

## 5 Limitations

The absence of static arbitrage is not enforced in the calibration, neither across strikes nor across maturities. Each maturity is fitted on its own, so nothing guarantees the surface to be consistent between them. Additionally, the Hagan approximation loses accuracy for long maturities and extreme strikes. The comparison of SVI and SABR uses a single day, while the historical one only has maturities up to 65 days, for which the mean reversion of Heston is hard to identify. The three models also have a different number of parameters, so a part of the advantage of Heston on the whole surface is expected. Further studies might find useful to use the SSVI parameterisation, which is defined on the whole surface, or to add jumps to the Heston model, which would allow for a steep short-term skew without an extreme mean reversion.

## 6 Repository Structure

| Path | Content |
|---|---|
| `src/data_loader.py` | Download and filtering of the option chains, forward prices and implied volatilities |
| `src/discounting.py`, `src/black_scholes.py`, `src/implied_vol.py` | Pricing and inversion of the implied volatility |
| `src/historical_data.py` | Download and filtering of the historical option quotes |
| `src/SVI.py`, `src/SABR.py`, `src/CEV.py`, `src/Heston.py` | The four models |
| `src/calibration.py` | Least squares calibration of SVI and SABR |
| `src/model_comparison.py` | Calibration of CEV, SABR and Heston on the historical data |
| `src/diagnostics.py`, `src/visualizations.py` | Error metrics and plots |
| `results/` | Errors and parameters of the historical comparison |
| `tests/` | Tests of the models against simulations and numerical integration |
| `Notebooks/` | Analysis in eight notebooks, to be read in order |
| `references.txt` | Literature |

Table 3: Structure of the repository.

## 7 How to Run

```bash
pip install -r requirements.txt
jupyter notebook Notebooks
```

The notebooks read the stored snapshot. Running `python -m src.data_loader` from the main folder downloads a new one and overwrites it, hence the results would be different from the ones shown. The historical comparison can be repeated from the main folder with:

```bash
python -m src.historical_data
python -m src.model_comparison
python -m pytest tests
```

The first command downloads the quotes again and takes around 20 minutes, the second one calibrates the models in a few minutes.
