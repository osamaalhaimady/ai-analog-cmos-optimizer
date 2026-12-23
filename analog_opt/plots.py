import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def convergence(curves, path):
    plt.figure(figsize=(7, 4))
    for label, runs in curves.items():
        best = np.minimum.accumulate(np.array(runs), axis=1)
        plt.plot(best.mean(0), label=label)
        plt.fill_between(range(best.shape[1]), best.min(0), best.max(0), alpha=0.2)
    plt.xlabel("Simulations")
    plt.ylabel("Best cost (lower is better)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def bode(f, h, path):
    _, (a, b) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    a.semilogx(f, 20 * np.log10(np.abs(h)))
    a.axhline(0, color="gray", lw=0.8)
    a.set_ylabel("Gain (dB)")
    b.semilogx(f, np.degrees(np.unwrap(np.angle(h))))
    b.set_ylabel("Phase (deg)")
    b.set_xlabel("Frequency (Hz)")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def histograms(results, path):
    items = [("gain_db", 1, "Gain (dB)"), ("gbw_hz", 1e-6, "GBW (MHz)"),
             ("pm_deg", 1, "Phase margin (deg)"), ("power_w", 1e6, "Power (uW)"),
             ("offset_v", 1e3, "Offset (mV)"), ("bw_hz", 1e-3, "-3 dB BW (kHz)")]
    _, axes = plt.subplots(2, 3, figsize=(10, 5.5))
    for ax, (key, scale, label) in zip(axes.flat, items):
        ax.hist([m[key] * scale for m in results], bins=30)
        ax.set_title(label)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
