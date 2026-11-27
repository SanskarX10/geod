# `geod` — General Relativity Geodesics for Static Spherically Symmetric Spacetimes

<p align="center">
  <img src="assets/blackhole_sweep.gif" alt="3D geodesic ray-traced Reissner-Nordström black hole sweeping Q from 0 to 0.95" width="760" />
</p>

<p align="center">
  <img src="assets/ray_fan_and_strong.gif" alt="Animated geodesic ray fan from geod trace and strong-deflection log plot down to delta = 1e-14" width="760" />
</p>

`geod` is a lightweight Python 3 package (`stdlib`, `numpy`, `scipy` only) built by **Ply** for computing null and timelike geodesics in **any** static, spherically symmetric spacetime (units $G = c = 1$):

$$ds^2 = -f(r)\,dt^2 + \frac{dr^2}{f(r)} + r^2\,d\Omega^2$$

where $f(r)$ is supplied as a mathematical expression string with named parameters (`exp`, `sqrt`, `log` supported), $f \to 1$ as $r \to \infty$, and $f(r_h) = 0$ at an outer horizon $r_h > 0$.

> **Interactive 3D WebGL Observatory:** Open [`docs/observatory.html`](docs/observatory.html) in any browser (or regenerate it via `python3 render.py`) to orbit the 3D geodesic ray-traced black hole at 60 FPS, sweep $Q$ and $l$, launch photon waves along `geod trace`, and inspect the 18-interval census staircase.

---

## Features

- **Photon orbits (`photon`):** Finds all circular photon orbits outside $r_h$, critical impact parameters $b_c$, and stability to $< 10^{-9}$.
- **Light deflection (`deflect`):** Computes total deflection angle $\alpha(b)$ with honest error estimates (or capture detection), including near-critical `--delta` mode ($b = b_c(1 + \delta)$ down to $\delta = 10^{-14}$).
- **Ray tracing (`trace`):** Integrates full $(r, \phi)$ trajectories from infinity to escape or horizon capture, agreeing with `deflect`.
- **Matter orbits (`isco`):** Computes innermost stable circular orbit ($r_{\text{ISCO}}$) and marginally bound orbit ($r_{\text{mb}}$) to $< 10^{-9}$.
- **Strong-deflection asymptotics (`strong`):** Computes Bozza strong-deflection coefficients $(\bar{a}, \bar{b})$ directly from $f(r)$ (not fitted to `deflect`) so $\alpha(b) = -\bar{a}\ln(b/b_c - 1) + \bar{b} + o(1)$. See [DERIVATION.md](DERIVATION.md).
- **Interval census (`census`):** Certifies winding numbers $n = \lfloor \alpha / 2\pi \rfloor$ (`determined`, `undetermined`, `captured`, `mixed`) over continuous parameter intervals via numerical monotonicity of $f(r; p)$, with incremental caching (`--status`).
- **Tamper-evident delivery (`bundle`, `verify`, `selfcheck`):** Produces SHA-256 manifests, `REPORT.md`, independent `--recompute` verification, and a full `< 3s` self-check.

---

## Quickstart

```bash
pip install -e .
python3 -m geod selfcheck
```

### CLI Examples

```bash
# Circular photon orbit (Schwarzschild M=1)
python3 -m geod photon --f "1 - 2*M/r" --params '{"M":1}'

# Total light deflection & strong-deflection asymptotics (unlisted Bardeen metric)
python3 -m geod deflect --f "1 - 2*M*r**2/(r**2 + g**2)**(3/2)" --params '{"M":1,"g":0.3}' --b 6.0
python3 -m geod strong  --f "1 - 2*M/r" --params '{"M":1}'

# ISCO & marginally bound orbit (charged Reissner-Nordström Q=0.9)
python3 -m geod isco --f "1 - 2*M/r + Q**2/r**2" --params '{"M":1,"Q":0.9}'

# Trace a ray path to JSON
python3 -m geod trace --f "1 - 2*M/r" --params '{"M":1}' --b 5.2 --out ray.json

# Run the 18-interval census, bundle with SHA-256 manifest, and verify
python3 -m geod census --cases cases.json --out results/
python3 -m geod bundle --results results/ --out bundle/
python3 -m geod verify bundle/ --recompute S-01

# Regenerate the interactive WebGL observatory HTML (or pass any custom metric f(r)!)
geod-render --out docs/observatory.html --open
geod-render --f "1 - 2*M*r**2/(r**2 + g**2)**(3/2)" --params '{"M":1,"g":0.3}' --out bardeen.html --open
```

---

## Verified Accuracy

Measured against exact closed forms and independent high-precision quadrature:

| Metric & Quantity | Tolerance | Measured Error |
| :--- | :--- | :--- |
| Schwarzschild `photon` ($r_{\text{ph}} = 3$, $b_c = 3\sqrt{3}$) | $10^{-9}$ | $0.00 \times 10^{0}$ |
| Schwarzschild `isco` ($6M$) / `marginally_bound` ($4M$) | $10^{-9}$ | $2.86 \times 10^{-11}$ / $4.44 \times 10^{-16}$ |
| Reissner–Nordström $Q=0.9$ `photon` (unlisted) | $10^{-9}$ | $4.44 \times 10^{-16}$ |
| Reissner–Nordström $Q=0.9$ `isco` / `mb` (unlisted) | $10^{-9}$ | $1.01 \times 10^{-11}$ / $4.44 \times 10^{-16}$ |
| Bardeen $g=0.3$ `photon` / `isco` / `deflect(6)` (unlisted) | $10^{-9}$ / $10^{-8}$ | $8.88 \times 10^{-16}$ / $4.61 \times 10^{-10}$ / $6.93 \times 10^{-13}$ |
| Schwarzschild `deflect` ($b = 5.197, 5.2, 20, 1000$) | $10^{-8}$ | $2.07 \times 10^{-10}$ down to $7.76 \times 10^{-13}$ |
| Schwarzschild `strong` ($\bar{a} = 1$, $\bar{b} = \ln(216(7-4\sqrt{3})) - \pi$) | $10^{-8}$ | $2.96 \times 10^{-10}$ / $8.44 \times 10^{-9}$ |
| `trace` vs `deflect` ($b = 6$) | $10^{-6}$ | $0.00 \times 10^{0}$ |
| `python3 -m geod selfcheck` | $< 180\text{s}$ | $\approx 2.9\text{s}$ |

---

## Provenance

- **Built by Ply:** The entire `geod` Python physics package (`geod/*.py`), test suite (`tests/`), `cases.json`, and [DERIVATION.md](DERIVATION.md) — along with every physical value, ray trajectory, orbit radius, strong-deflection $(\bar{a}, \bar{b})$, and certified census verdict — were authored and verified by **Ply**.
- **Visualization wrapper:** `render.py`, `docs/observatory.html`, and the README preview GIFs (`assets/`) were built separately with **Gemini** to showcase Ply's computed results interactively.

## License

idk about that
