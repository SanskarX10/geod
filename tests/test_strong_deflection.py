import json
import math
import subprocess
import sys

from geod.light import deflect
from geod.metric import Metric
from geod.strong import strong_deflection


def test_schwarzschild_strong_coefficients_reference():
    result = strong_deflection(Metric("1-2*M/r", {"M": 1.0}))
    expected_bbar = math.log(216.0 * (7.0 - 4.0 * math.sqrt(3.0))) - math.pi
    assert abs(result["r_ph"] - 3.0) < 1e-8
    assert abs(result["b_c"] - 3.0 * math.sqrt(3.0)) < 1e-8
    assert abs(result["abar"] - 1.0) < 1e-8
    assert abs(result["bbar"] - expected_bbar) < 1e-8
    assert set(result["errors"]) == {"b_c", "r_ph", "abar", "bbar"}


def test_strong_cli_emits_required_json():
    result = subprocess.run(
        [sys.executable, "-m", "geod", "strong", "--f", "1-2*M/r", "--params", '{"M":1}'],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    payload = json.loads(result.stdout)
    assert set(payload) == {"b_c", "r_ph", "abar", "bbar", "errors"}, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert all(math.isfinite(payload[key]) for key in ("b_c", "r_ph", "abar", "bbar")), f"stdout={result.stdout}\nstderr={result.stderr}"


def test_metric_coefficients_predict_direct_deflection_in_asymptotic_region():
    metric = Metric("1-2*M/r", {"M": 1.0})
    coefficients = strong_deflection(metric)
    delta = 1e-5
    direct = deflect(metric, delta=delta)
    prediction = -coefficients["abar"] * math.log(delta) + coefficients["bbar"]
    assert abs(prediction - direct["alpha"]) < 2e-3
