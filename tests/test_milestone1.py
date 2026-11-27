import json
import math
import subprocess
import sys

import numpy as np
from scipy.integrate import quad

from geod.light import deflect
from geod.metric import Metric
from geod.orbits import photon_orbits


def test_horizon_search_includes_expression_literal_scales():
    metric = Metric("1 - 2e12/r + M*exp(-r)/r", {"M": 1.0})
    assert abs(metric.horizon() / 2e12 - 1.0) < 1e-12


def test_schwarzschild_photon_orbit_and_critical_impact():
    metric = Metric("1 - 2*M/r", {"M": 1.0})
    orbits = photon_orbits(metric)
    assert len(orbits) == 1
    assert abs(orbits[0]["r"] - 3.0) < 1e-9
    assert abs(orbits[0]["b"] - 3 * math.sqrt(3)) < 1e-9
    assert not orbits[0]["stable"]


def _independent_schwarzschild_reference(mass, impact):
    # Solve for the exterior root independently by bracketing q(r) outside the
    # photon sphere, then use the analytically factored Schwarzschild radicand.
    from scipy.optimize import brentq

    critical = 3 * math.sqrt(3) * mass
    assert impact > critical
    q = lambda r: 1 - impact**2 * (1 - 2*mass/r) / r**2
    turn = brentq(q, 3*mass, max(10*mass, 2*impact), xtol=5e-324)
    a = impact**2 / turn**2
    factored = lambda t: 2*impact/turn / math.sqrt(1 + (1-t*t) + (1-a)*(1-t*t)**2)
    half = quad(factored, 0, 1, epsabs=2e-13, epsrel=2e-13, limit=500)[0]
    return 2*half - math.pi, turn


def test_schwarzschild_deflection_against_independent_integral():
    metric = Metric("1 - 2*M/r", {"M": 1.0})
    b = 6.0
    actual = deflect(metric, b)["alpha"]
    expected, turn = _independent_schwarzschild_reference(1.0, b)
    assert turn > 3.0
    assert abs(actual - expected) < 1e-10


def _independent_schwarzschild_delta_reference(delta):
    # Stable, independently factored Schwarzschild radicand in x=r-3. Here
    # V/Vc=27(r-2)/r^3 and 1-V/Vc=x^2(9+x)/(3+x)^3.
    from scipy.optimize import brentq

    excess = 2*delta + delta*delta
    qx = lambda x: (x*x*(9+x) - excess*27*(1+x)) / (3+x)**3
    xturn = brentq(qx, 0.0, 1.0, xtol=5e-324)
    turn = 3.0 + xturn
    impact = 3*math.sqrt(3)*(1+delta)
    a = impact**2 / turn**2
    factored = lambda t: 2*impact/turn / math.sqrt(
        1 + (1-t*t) + (1-a)*(1-t*t)**2)
    boundary = max(1e-5, 8*delta**0.25)
    half = sum(quad(factored, lo, hi, epsabs=2e-13, epsrel=2e-13,
                    limit=500)[0] for lo, hi in ((0, boundary), (boundary, 1)))
    return 2*half-math.pi


def test_delta_deflection_down_to_1e_14_and_error_estimate():
    metric = Metric("1 - 2*M/r", {"M": 1.0})
    for delta in (1e-6, 1e-10, 1e-14):
        outcome = deflect(metric, delta=delta)
        reference = _independent_schwarzschild_delta_reference(delta)
        discrepancy = abs(outcome["alpha"]-reference)
        assert discrepancy <= outcome["error"], (
            f"delta={delta}, discrepancy={discrepancy}, reported_error={outcome['error']}"
        )
        assert outcome["error"] < 1e-6, f"delta={delta}, result={outcome}"


def test_near_critical_schwarzschild_reference_comparisons_and_margins():
    cases = ((1.0, 5.19616), (1.0, 6.5), (10.0, 10*5.19616))
    records = []
    for mass, impact in cases:
        metric = Metric("1 - 2*M/r", {"M": mass})
        outcome = deflect(metric, impact)
        reference, _ = _independent_schwarzschild_reference(mass, impact)
        discrepancy = abs(outcome["alpha"] - reference)
        critical = 3 * math.sqrt(3) * mass
        winding_margin = min(abs(reference - n*2*math.pi) for n in range(5))
        records.append({"impact": impact, "discrepancy": discrepancy,
                        "warnings": outcome.get("warnings", []),
                        "winding_threshold_margin": winding_margin,
                        "capture_threshold_margin": impact-critical})
        assert discrepancy < 1e-8, f"comparison record: {records[-1]}"
        assert not outcome.get("warnings"), f"comparison record: {records[-1]}"
        assert winding_margin > 0
    assert all(record["capture_threshold_margin"] > 0 for record in records)


def test_cli_deflect_delta_and_existing_capture_behavior():
    base = [sys.executable, "-m", "geod", "deflect", "--f", "1-2*M/r",
            "--params", '{"M":1}']
    result = subprocess.run(base + ["--delta", "1e-14"], capture_output=True, text=True)
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert abs(json.loads(result.stdout)["alpha"] -
               _independent_schwarzschild_delta_reference(1e-14)) <= json.loads(result.stdout)["error"], (
        f"stdout={result.stdout}\nstderr={result.stderr}"
    )
    capture = subprocess.run(base + ["--b", "5"], capture_output=True, text=True)
    assert capture.returncode == 0, f"stdout={capture.stdout}\nstderr={capture.stderr}"
    assert json.loads(capture.stdout) == {"captured": True}, (
        f"stdout={capture.stdout}\nstderr={capture.stderr}"
    )


def test_cli_capture_and_trace_agree_with_deflection(tmp_path):
    base = [sys.executable, "-m", "geod"]
    common = ["--f", "1-2*M/r", "--params", '{"M":1}']
    capture = subprocess.run(base + ["deflect"] + common + ["--b", "5"], capture_output=True, text=True)
    assert capture.returncode == 0, f"stdout={capture.stdout}\nstderr={capture.stderr}"
    assert json.loads(capture.stdout) == {"captured": True}, f"unexpected capture result; stdout={capture.stdout}\nstderr={capture.stderr}"
    out = tmp_path / "ray.json"
    trace_result = subprocess.run(base + ["trace"] + common + ["--b", "6", "--out", str(out)], capture_output=True, text=True)
    assert trace_result.returncode == 0, f"stdout={trace_result.stdout}\nstderr={trace_result.stderr}"
    ray = json.loads(out.read_text())
    result = subprocess.run(base + ["deflect"] + common + ["--b", "6"], capture_output=True, text=True)
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    alpha = json.loads(result.stdout)["alpha"]
    assert ray["captured"] is False, f"unexpected trace result; stdout={trace_result.stdout}\nstderr={trace_result.stderr}"
    assert abs(ray["points"][-1][1] - alpha) < 1e-9, f"trace final angle={ray['points'][-1][1]}, deflection={alpha}; trace stdout={trace_result.stdout}\ntrace stderr={trace_result.stderr}\ndeflect stdout={result.stdout}\ndeflect stderr={result.stderr}"
    assert len(ray["points"]) > 10, f"point count={len(ray['points'])}; trace stdout={trace_result.stdout}\nstderr={trace_result.stderr}"
