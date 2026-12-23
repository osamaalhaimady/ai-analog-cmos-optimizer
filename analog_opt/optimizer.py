"""Constrained Bayesian optimization (Gaussian process + Expected Improvement)."""
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .circuit import BOUNDS
from .simulator import simulate

SPECS = dict(gain_db=60.0, gbw_hz=10e6, pm_deg=60.0, offset_v=0.01)
LO = np.log10([b[0] for b in BOUNDS.values()])
HI = np.log10([b[1] for b in BOUNDS.values()])


def decode(x):
    """Unit hypercube -> physical sizing."""
    return dict(zip(BOUNDS, (10 ** (LO + np.asarray(x) * (HI - LO))).tolist()))


def violations(m, gbw_margin=1.0):
    gbw = SPECS["gbw_hz"] * gbw_margin
    return [max(0, (SPECS["gain_db"] - m["gain_db"]) / 20),
            max(0, (gbw - m["gbw_hz"]) / gbw),
            max(0, (SPECS["pm_deg"] + 8 * (gbw_margin > 1) - m["pm_deg"]) / 30),
            max(0, min(abs(m["offset_v"]) / SPECS["offset_v"] - 1, 10) / 10)]


def meets_specs(m):
    return m is not None and sum(violations(m)) == 0


def cost(m, gbw_margin=1.0):
    """Lower is better: minimise power while penalising missed specs."""
    if m is None or m["power_w"] <= 0:
        return 20.0
    return float(min(np.log10(m["power_w"] * 1e6) + 5 * sum(violations(m, gbw_margin)), 20.0))


def _evaluate(xs):
    with ThreadPoolExecutor() as pool:
        return list(pool.map(lambda x: simulate(decode(x)), xs))


def random_search(budget=200, seed=0, gbw_margin=1.0):
    xs = np.random.default_rng(seed).random((budget, len(BOUNDS)))
    ms = _evaluate(xs)
    return xs, ms, [cost(m, gbw_margin) for m in ms]


def bayesian_optimize(budget=200, n_init=40, seed=0, gbw_margin=1.0):
    rng = np.random.default_rng(seed)
    dim = len(BOUNDS)
    xs = list(qmc.LatinHypercube(dim, seed=seed).random(n_init))
    ms = _evaluate(xs)
    ys = [cost(m, gbw_margin) for m in ms]
    kernel = (ConstantKernel(1.0) * Matern([0.3] * dim, (0.05, 10), nu=2.5)
              + WhiteKernel(1e-3, (1e-6, 1e-1)))
    gp = GaussianProcessRegressor(kernel, normalize_y=True)
    while len(xs) < budget:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(np.array(xs), np.array(ys))
        best = xs[int(np.argmin(ys))]
        # global candidates plus local ones around the incumbent
        cand = np.vstack([rng.random((3000, dim)),
                          np.clip(best + rng.normal(0, 0.08, (3000, dim)), 0, 1)])
        mu, sd = gp.predict(cand, return_std=True)
        sd = np.maximum(sd, 1e-9)
        z = (min(ys) - mu - 0.01) / sd
        ei = sd * (z * norm.cdf(z) + norm.pdf(z))
        x = cand[int(np.argmax(ei))]
        m = simulate(decode(x))
        xs.append(x)
        ms.append(m)
        ys.append(cost(m, gbw_margin))
    return np.array(xs), ms, ys
