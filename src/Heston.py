from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from src.implied_vol import implied_vol_from_forward


@dataclass
class HestonParams:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(400)


def heston_log_cf(u, T, params):
    v0, kappa, theta, xi, rho = (
        params.v0, params.kappa, params.theta, params.xi, params.rho
    )
    iu = 1j * u
    b = kappa - rho * xi * iu
    d = np.sqrt(b**2 + xi**2 * (iu + u**2))
    g = (b - d) / (b + d)
    decay = np.exp(-d * T)
    C = kappa * theta / xi**2 * ((b - d) * T - 2.0 * np.log((1.0 - g * decay) / (1.0 - g)))
    D = (b - d) / xi**2 * (1.0 - decay) / (1.0 - g * decay)
    return C + D * v0


def _average_variance(T, params):
    return params.theta + (params.v0 - params.theta) * (
        1.0 - np.exp(-params.kappa * T)
    ) / (params.kappa * T)


def _integration_scale(T, params, total_variance):
    # Given a high volatility of variance the integrand decays slowly
    base = 1.0 / np.sqrt(total_variance)
    decay = (
        (params.v0 + params.kappa * params.theta * T)
        * np.sqrt(1.0 - params.rho**2) / params.xi
    )
    return max(base, min(0.5 * (base + 1.0 / decay), 400.0))


def heston_call_price(F, K, T, params):
    k = np.log(np.asarray(K, dtype=float) / F)
    total_variance = _average_variance(T, params) * T
    scale = _integration_scale(T, params, total_variance)
    x = 0.5 * (_NODES + 1.0)
    u = scale * x / (1.0 - x)
    weights = 0.5 * _WEIGHTS * scale / (1.0 - x) ** 2

    cf = np.exp(heston_log_cf(u - 0.5j, T, params))
    cf_control = np.exp(-0.5 * total_variance * (u**2 + 0.25))
    integrand = (cf - cf_control) / (u**2 + 0.25) * weights
    correction = np.real(np.exp(-1j * np.outer(np.atleast_1d(k), u)) @ integrand)

    root = np.sqrt(total_variance)
    d1 = -k / root + 0.5 * root
    control = norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - root)
    price = F * (control - np.exp(0.5 * np.atleast_1d(k)) / np.pi * correction)
    return price if np.ndim(K) else float(price[0])


def heston_implied_vol(F, K, T, params):
    call = heston_call_price(F, K, T, params)
    return implied_vol_from_forward(call - np.maximum(F - np.asarray(K), 0.0), F, K, T)
