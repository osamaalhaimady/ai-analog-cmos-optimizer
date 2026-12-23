"""Monte Carlo: global process variation plus Pelgrom device mismatch."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .circuit import DEVICES, NOMINAL
from .optimizer import meets_specs
from .simulator import simulate

AVT = 4e-9        # V*m  (4 mV*um), illustrative value
ABETA = 0.01e-6   # m    (1 %*um), illustrative value
SIGMA_VTH = 0.015  # V, global
SIGMA_U0 = 0.04    # relative, global


def sample(p, rng):
    process = dict(
        vthn=NOMINAL["vthn"] + rng.normal(0, SIGMA_VTH),
        vthp=NOMINAL["vthp"] + rng.normal(0, SIGMA_VTH),
        u0n=NOMINAL["u0n"] * (1 + rng.normal(0, SIGMA_U0)),
        u0p=NOMINAL["u0p"] * (1 + rng.normal(0, SIGMA_U0)))
    mismatch = {}
    for name, dev in DEVICES.items():
        root_area = np.sqrt(p[dev[-1]] * p["l"])
        mismatch[name] = (rng.normal(0, AVT / root_area),
                          1 + rng.normal(0, ABETA / root_area))
    return dict(process=process, mismatch=mismatch)


def monte_carlo(p, runs=300, seed=1):
    rng = np.random.default_rng(seed)
    samples = [sample(p, rng) for _ in range(runs)]
    with ThreadPoolExecutor() as pool:
        results = list(pool.map(lambda s: simulate(p, **s), samples))
    ok = [m for m in results if m]
    stats = {k: dict(mean=float(np.mean([m[k] for m in ok])),
                     std=float(np.std([m[k] for m in ok])))
             for k in ok[0]}
    # failed simulations count as failed yield; offset is random, so report it separately
    perf = sum(meets_specs({**m, "offset_v": 0}) for m in ok) / runs
    full = sum(meets_specs(m) for m in ok) / runs
    return ok, dict(runs=runs, converged=len(ok), yield_ac=perf,
                    yield_with_offset=full, stats=stats)
