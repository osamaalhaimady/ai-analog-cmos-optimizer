"""Full flow: optimize -> verify -> Monte Carlo -> report."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analog_opt import plots
from analog_opt.circuit import netlist
from analog_opt.montecarlo import monte_carlo
from analog_opt.optimizer import (bayesian_optimize, decode, meets_specs,
                                  random_search)
from analog_opt.simulator import simulate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", type=int, default=200, help="simulations per run")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--mc", type=int, default=300, help="Monte Carlo runs")
    ap.add_argument("--gbw-margin", type=float, default=1.25,
                    help="guard band: target GBW x margin (and +8 deg PM if > 1)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)

    curves = {"Bayesian optimization": [], "Random search": []}
    best = None
    summary = dict(gbw_margin=a.gbw_margin, seeds=[])
    for seed in range(a.seeds):
        xs, ms, ys = bayesian_optimize(a.budget, min(40, a.budget // 2),
                                       seed, a.gbw_margin)
        _, rms, rys = random_search(a.budget, seed, a.gbw_margin)
        curves["Bayesian optimization"].append(ys)
        curves["Random search"].append(rys)
        i = int(np.argmin(ys))
        summary["seeds"].append(dict(
            seed=seed, bo_cost=ys[i], random_cost=min(rys),
            bo_feasible=sum(map(meets_specs, ms)),
            random_feasible=sum(map(meets_specs, rms))))
        print(summary["seeds"][-1], flush=True)
        if best is None or ys[i] < best[0]:
            best = (ys[i], decode(xs[i]), ms[i])

    _, sizing, _ = best
    metrics, f, h = simulate(sizing, return_curve=True)
    results, mc = monte_carlo(sizing, a.mc)
    summary.update(sizing=sizing, nominal=metrics,
                   meets_specs=meets_specs(metrics), monte_carlo=mc)

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (a.out / "best_amp.cir").write_text(netlist(sizing))
    with open(a.out / "monte_carlo.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    plots.convergence(curves, a.out / "convergence.png")
    plots.bode(f, h, a.out / "bode.png")
    plots.histograms(results, a.out / "monte_carlo.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
