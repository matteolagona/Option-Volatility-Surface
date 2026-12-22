# Equity Index Volatility Surface Calibration  

## A Comparative Study of SVI and SABR Models



---



## 1. Introduction



Implied volatility surfaces play a central role in the pricing, hedging, and risk management of equity index derivatives. Market option prices exhibit pronounced volatility smiles and skews that vary across strikes and maturities, making constant-volatility models inadequate in practice.



This project focuses on the construction and calibration of implied volatility surfaces for equity index options using two widely adopted models in quantitative finance:



- SVI (Stochastic Volatility Inspired), a static parameterization of the implied variance smile at a fixed maturity.

- SABR (Stochastic Alpha Beta Rho), a stochastic volatility model commonly used for smile modeling at fixed maturities.



The goal is to compare these approaches from both a quantitative and structural perspective, emphasizing calibration stability, static arbitrage, and practical limitations.



---



## 2. Market Setup and Data



The underlying is SPY, the S&P 500 ETF. The data are one snapshot of its option chain, taken on 3 February 2026 with SPY at 688.61. The market environment incorporates:



- A flat risk-free rate of 3%  

- A continuous dividend yield of 1.07%  

- Forward-based normalization of strikes  



After filtering, the dataset has 1,126 quotes across 12 expiries, from 7 to 86 days.



Strikes are expressed in terms of log-moneyness relative to the forward price:

$$k = \log\left(\frac{K}{F(T)}\right)$$

This choice ensures consistency across maturities and removes distortions induced by carry effects.



---



## 3. Implied Volatility Construction



Implied volatilities are recovered from observed option prices using the Black–Scholes framework with continuous dividends. The inversion uses Brent's method on the mid price of each quote.



Data preprocessing includes:

- Filtering of illiquid or unreliable quotes  

- Computing the vega of each quote, used to weight the calibration  

- Dropping expiries without quotes on both sides of the forward  



---



## 4. Model Descriptions



### 4.1 SVI



The SVI model parameterizes total implied variance as a function of log-moneyness. It is calibrated independently for each maturity. The slope of the wings is bounded by the no-arbitrage limit, and the fitted surface is checked for butterfly and calendar arbitrage afterwards.



Key features:

- Parsimonious parameterization

- Explicit control of skew and wing behavior

- Simple to test for static arbitrage



SVI is treated as a static representation of the volatility surface, designed for robustness rather than dynamic realism.



---



### 4.2 SABR Model



The SABR model describes the joint dynamics of the forward price and its stochastic volatility. Implied volatilities are obtained via the Hagan et al. asymptotic approximation.



Key characteristics:

- Intuitive stochastic interpretation

- Flexible smile shapes at fixed maturities

- Calibration performed independently for each maturity



Like SVI, it is fitted one maturity at a time, so nothing in the model links the smiles across maturities.



---



## 5. Calibration Methodology



Model parameters are estimated via constrained nonlinear optimization, minimizing weighted discrepancies between market and model-implied volatilities.



The calibration framework includes:

- Vega-weighted least squares objectives  

- Explicit parameter bounds, including the no-arbitrage limit on the SVI wing slope  

- Multiple initializations to mitigate local minima  



Numerical robustness and parameter stability are treated as primary objectives, not merely goodness of fit.



---



## 6. Results and Visualization



The calibrated models are evaluated through:

- Two-dimensional volatility smiles across maturities  

- Three-dimensional implied volatility surfaces  

- Residual plots and static arbitrage checks  



Errors are in volatility points (1 point = 0.01 of implied volatility), over all 1,126 quotes:

| Model | Free parameters | RMSE | MAE | Max error | Arbitrage violations found |
|---|---|---|---|---|---|
| SVI | 5 | 0.61 | 0.37 | 5.2 | 0 |
| SABR (β = 1) | 3 | 0.72 | 0.44 | 5.3 | 0 |

Arbitrage is checked on a grid inside the quoted strike range of each expiry.



---



## 7. Model Comparison and Discussion



From a structural perspective:

- SVI fits more closely overall, mainly at 10 to 24 days and for strikes more than 20% below the forward. Its parameters are not identified one by one on this snapshot.

- SABR is almost as accurate with fewer parameters. Its correlation stays between -0.68 and -0.78 in every expiry.



The comparison underscores the distinction between static surface representations and dynamically motivated smile models.



---



## 8. Limitations and Extensions



Several limitations are acknowledged:

- The static nature of SVI precludes dynamic hedging interpretation

- SABR asymptotics may lose accuracy for long maturities or extreme strikes

- Extrapolation beyond quoted strikes remains model-dependent

- SPY options are American, and they are priced here as European

- The snapshot was first filtered with a wrong forward price, because the dividend yield was read as 107% instead of 1.07%. The derived columns have been recomputed, but the out-of-the-money puts just below spot were lost, and in-the-money calls take their place

- Where puts hand over to those calls, implied volatility jumps by 1 to 5 points in most expiries. The likely cause is option quotes slightly older than the spot price, which the snapshot cannot confirm. Notebook 1 gives the details



Potential extensions include:

- SSVI formulations

- Local volatility recovery

- Joint modeling with stochastic interest rates or dividends



---



## 9. Repository Structure



- `src/`: reusable data, pricing, calibration, and diagnostic modules  

- `Notebooks/`: research workflow and result analysis



To reproduce the results:

```
pip install -r requirements.txt
python -m src.data_loader --rebuild   # recompute the derived columns of the saved snapshot
python -m src.data_loader             # or download today's chain, which replaces the snapshot
```

Then run the notebooks in order. The numbers above refer to the saved snapshot.



---



## 10. Key Takeaways



- Volatility surface modeling requires balancing fit quality, stability, and arbitrage considerations  

- SVI gives the closest fit, but its parameters should not be read individually  

- SABR gives up little accuracy and keeps interpretable parameters
