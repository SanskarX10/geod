import math

from geod.census import evaluate_case, load_cases
from geod.orbits import critical_impact
from geod.metric import Metric


def test_near_critical_census_cases_use_metric_deflection_and_winding():
    cases = {case["id"]: case for case in load_cases("cases.json")}
    for case_id in ("S-09", "S-10"):
        case = cases[case_id]
        barrier = critical_impact(Metric(case["metric"], case["params"]))
        low, high = case["interval"]["bounds"]
        assert 0 < low - barrier < 1e-6
        assert 0 < high - barrier < 1e-6

        result = evaluate_case(case)
        assert result["validation"]["status"] == "passed", result["validation"]
        assert result["verdict"] == {"verdict": "determined", "n": 2}, result["verdict"]
        for endpoint in result["endpoints"].values():
            assert not endpoint["captured"]
            assert math.floor(endpoint["alpha"] / (2 * math.pi)) >= 2
            assert endpoint["error"] <= 1e-8
