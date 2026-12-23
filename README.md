# AI-Assisted Analog CMOS Circuit Design and Optimization

Automated sizing of a two-stage Miller op-amp with **Python + Ngspice**, **Bayesian Optimization** and **Monte Carlo** analysis.

> **ملخص بالعربية:** مشروع لأتمتة تصميم مكبر عمليات CMOS من مرحلتين: محاكاة Ngspice عبر Python، وتحسين أبعاد الترانزستورات بالتحسين البايزي، ثم تحليل تأثير تغيرات التصنيع بطريقة Monte Carlo.

## Specifications
VDD = 1.8 V, load = 2 pF. Goal: **minimise power** subject to:

| Metric | Spec |
|---|---|
| DC gain | ≥ 60 dB |
| Gain-bandwidth | ≥ 10 MHz |
| Phase margin | ≥ 60° |
| Offset | ≤ 10 mV |

## Results (nominal corner, 27 °C)
| Gain | GBW | Phase margin | Power | Offset |
|---|---|---|---|---|
| 67.0 dB | 17.4 MHz | 115° | 43.7 µW | 2.9 mV |

Monte Carlo (300 runs): **95.3 %** yield with all specs, 98.7 % ignoring offset.

![Convergence](results/convergence.png)

Over 3 seeds × 200 simulations, Bayesian optimization found 229 spec-meeting designs, random search 15, and reached a lower cost in every seed.

![Bode](results/bode.png)
![Monte Carlo](results/monte_carlo.png)

## Run
```bash
sudo apt install ngspice          # macOS: brew install ngspice
pip install -r requirements.txt
python -m pytest -q
python main.py                    # a few minutes; writes results/
python main.py --gbw-margin 1.0   # without guard band, to compare yield
```

## How it works
1. `circuit.py` builds the netlist from 9 design variables (W, L, Cc, Rz, Ibias).
2. `simulator.py` runs Ngspice (DC unity feedback, open-loop AC) and extracts the metrics.
3. `optimizer.py` fits a Gaussian process (Matérn 5/2) and picks points by Expected Improvement, with a penalty for missed specs.
4. `montecarlo.py` applies global Vth/mobility variation and Pelgrom mismatch (σ ∝ 1/√WL).

## Design notes
- **Guard band:** optimizing exactly to the spec gave a design with only about 45–49 % yield, because GBW sat on the 10 MHz limit. The optimizer now targets 12.5 MHz and 68° PM.
- **Mismatch:** a minimum input-pair width of 10 µm limits random offset.

## Limitations
- The BSIM3 models are **generic educational models**, not a foundry PDK. Results do not predict silicon.
- Mismatch coefficients are illustrative.
- The high phase margin comes from the zero set by a large Rz (at its upper bound). It flattens the gain near 0 dB and widens the GBW spread. Transient step response has not been checked.
- Not covered yet: PVT corners, slew rate, CMRR, PSRR, noise, layout.

## Roadmap
SkyWater SKY130 PDK, PVT corners, transient and noise analysis, multi-objective optimization.

## License
MIT
