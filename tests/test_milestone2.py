import json
import math
import subprocess
import sys

from geod.matter import isco_radii
from geod.metric import Metric


def test_schwarzschild_timelike_orbit_radii_exact_solution():
    metric = Metric("1 - 2*M/r", {"M": 1.0})
    isco, marginally_bound = isco_radii(metric)
    assert isco is not None and abs(isco - 6.0) < 1e-9
    assert marginally_bound is not None and abs(marginally_bound - 4.0) < 1e-9


def test_isco_cli_json_values():
    result = subprocess.run(
        [sys.executable, "-m", "geod", "isco", "--f", "1-2*M/r", "--params", '{"M":1}'],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    payload = json.loads(result.stdout)
    assert set(payload) == {"isco", "marginally_bound"}, f"unexpected JSON; stdout={result.stdout}\nstderr={result.stderr}"
    assert math.isclose(payload["isco"], 6.0, rel_tol=0.0, abs_tol=1e-9), f"stdout={result.stdout}\nstderr={result.stderr}"
    assert math.isclose(payload["marginally_bound"], 4.0, rel_tol=0.0, abs_tol=1e-9), f"stdout={result.stdout}\nstderr={result.stderr}"
