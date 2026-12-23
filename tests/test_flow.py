import numpy as np

from analog_opt.circuit import BOUNDS
from analog_opt.optimizer import cost, decode
from analog_opt.simulator import analyze_ac, simulate


def test_single_pole_response():
    f = np.logspace(0, 8, 400)
    m = analyze_ac(f, 1000 / (1 + 1j * f / 1e3))
    assert abs(m["gain_db"] - 60) < 0.01
    assert abs(m["gbw_hz"] / 1e6 - 1) < 0.02
    assert abs(m["pm_deg"] - 90) < 1


def test_decode_respects_bounds():
    for x in (0, 1):
        p = decode([x] * len(BOUNDS))
        for k, v in p.items():
            assert np.isclose(v, BOUNDS[k][x])


def test_failed_simulation_is_penalised():
    assert cost(None) == 20


def test_ngspice_runs():
    m = simulate(decode([0.5] * len(BOUNDS)))
    assert m is not None and m["power_w"] > 0
