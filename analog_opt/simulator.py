"""Run Ngspice and extract gain, bandwidth, phase margin, power and offset."""
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .circuit import VCM, VDD, netlist


def analyze_ac(f, h):
    """Metrics from an open-loop frequency response."""
    mag = 20 * np.log10(np.abs(h) + 1e-30)
    phase = np.degrees(np.unwrap(np.angle(h)))
    gain = float(mag[0])

    def crossing(level):
        below = np.where(mag < level)[0]
        if len(below) == 0 or below[0] == 0:
            return None
        i = below[0]
        t = (level - mag[i - 1]) / (mag[i] - mag[i - 1])
        x = np.log10(f[i - 1]) + t * (np.log10(f[i]) - np.log10(f[i - 1]))
        return float(10 ** x)

    bw, gbw = crossing(gain - 3.0103), crossing(0.0)
    pm = 0.0
    if gbw:
        pm = float(180 + np.interp(np.log10(gbw), np.log10(f), phase))
    return dict(gain_db=gain, bw_hz=bw or 0.0, gbw_hz=gbw or 0.0, pm_deg=pm)


def simulate(p, return_curve=False, **kwargs):
    """Return a metrics dict, or None if the simulation fails."""
    vdd = kwargs.get("vdd", VDD)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "amp.cir").write_text(netlist(p, **kwargs))
        try:
            run = subprocess.run(["ngspice", "-b", "amp.cir"], cwd=tmp,
                                 capture_output=True, text=True, timeout=30)
            vout = float(re.search(r"v\(out\) = (\S+)", run.stdout).group(1))
            idd = float(re.search(r"i\(vdd\) = (\S+)", run.stdout).group(1))
            data = np.loadtxt(Path(tmp, "ac.txt"))
        except (subprocess.TimeoutExpired, AttributeError, OSError, ValueError):
            return None
    f, h = data[:, 0], data[:, 1] + 1j * data[:, 2]
    m = analyze_ac(f, h)
    m["power_w"] = -idd * vdd
    m["offset_v"] = vout - VCM
    return (m, f, h) if return_curve else m
