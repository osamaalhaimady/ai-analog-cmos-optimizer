"""Netlist generator for a two-stage Miller-compensated CMOS op-amp."""
from pathlib import Path

VDD, VCM, CL = 1.8, 0.9, 2e-12
MODEL_TEMPLATE = (Path(__file__).parent.parent / "models" / "generic180.lib").read_text()
NOMINAL = dict(vthn=0.45, vthp=-0.45, u0n=350.0, u0p=90.0)

# name: (min, max), searched on a log scale
BOUNDS = {
    "w12": (10e-6, 100e-6),  # input pair width (min limits mismatch offset)
    "w34": (1e-6, 100e-6),   # mirror load width
    "w5": (1e-6, 100e-6),    # tail source width
    "w6": (2e-6, 400e-6),    # second-stage PMOS width
    "w7": (1e-6, 200e-6),    # second-stage sink width
    "l": (0.18e-6, 2e-6),    # common channel length
    "cc": (0.2e-12, 5e-12),  # Miller capacitor
    "rz": (100.0, 20e3),     # nulling resistor
    "ib": (2e-6, 100e-6),    # bias current
}

# device: (drain, gate, source, bulk, model, width key)
DEVICES = {
    "M1": ("n1", "inn", "tail", "0", "nch", "w12"),
    "M2": ("n2", "inp", "tail", "0", "nch", "w12"),
    "M3": ("n1", "n1", "vdd", "vdd", "pch", "w34"),
    "M4": ("n2", "n1", "vdd", "vdd", "pch", "w34"),
    "M5": ("tail", "nb", "0", "0", "nch", "w5"),
    "M6": ("out", "n2", "vdd", "vdd", "pch", "w6"),
    "M7": ("out", "nb", "0", "0", "nch", "w7"),
    "M8": ("nb", "nb", "0", "0", "nch", "w5"),
}


def netlist(p, process=None, mismatch=None, temp=27.0, vdd=VDD):
    """p: sizing dict. mismatch: {device: (delta_vth [V], width_factor)}."""
    mismatch = mismatch or {}
    lines = ["* two-stage Miller op-amp",
             MODEL_TEMPLATE.format(**{**NOMINAL, **(process or {})}),
             f".temp {temp}",
             f"Vdd vdd 0 {vdd}",
             f"Vinp inp 0 dc {VCM} ac 1",
             # DC unity feedback (biasing), open loop for AC
             "Lfb out inn 1e9",
             "Cfb inn 0 1e3",
             f"Ib vdd nb {p['ib']}"]
    for name, (d, g, s, b, model, wkey) in DEVICES.items():
        dvth, kw = mismatch.get(name, (0.0, 1.0))
        gate = f"g_{name}"
        lines.append(f"Vos_{name} {gate} {g} {dvth}")
        lines.append(f"{name} {d} {gate} {s} {b} {model} W={p[wkey] * kw} L={p['l']}")
    lines += [f"Rz n2 x {p['rz']}", f"Cc x out {p['cc']}", f"CL out 0 {CL}",
              ".control", "op", "print v(out) i(vdd)",
              "ac dec 30 1 1g", "wrdata ac.txt v(out)", ".endc", ".end"]
    return "\n".join(lines) + "\n"
