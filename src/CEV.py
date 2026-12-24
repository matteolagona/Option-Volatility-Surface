import numpy as np
from scipy.stats import ncx2, norm

from src.implied_vol import implied_vol_from_forward


def cev_price(F, K, T, sigma, beta, is_call):
    if sigma <= 0.0:
        raise ValueError("sigma must be strictly positive")
    k = np.asarray(K, dtype=float) / F

    if abs(1.0 - beta) < 1e-4:
        total = sigma * np.sqrt(T)
        d1 = -np.log(k) / total + 0.5 * total
        call = norm.cdf(d1) - k * norm.cdf(d1 - total)
        put = k * norm.cdf(total - d1) - norm.cdf(-d1)
        return F * np.where(is_call, call, put)

    c = 1.0 / ((1.0 - beta) ** 2 * sigma**2 * T)
    a = k ** (2.0 * (1.0 - beta)) * c
    b = 1.0 / abs(1.0 - beta)
    if beta < 1.0:
        call = ncx2.sf(a, b + 2.0, c) - k * ncx2.cdf(c, b, a)
        put = k * ncx2.sf(c, b, a) - ncx2.cdf(a, b + 2.0, c)
    else:
        call = ncx2.sf(c, b, a) - k * ncx2.cdf(a, b + 2.0, c)
        put = k * ncx2.sf(a, b + 2.0, c) - ncx2.cdf(c, b, a)
    return F * np.where(is_call, call, put)


def cev_implied_vol(F, K, T, sigma, beta):
    # The put is computed directly since put-call parity loses all the precision in the wings
    otm_price = cev_price(F, K, T, sigma, beta, is_call=np.asarray(K) >= F)
    return implied_vol_from_forward(otm_price, F, K, T)
