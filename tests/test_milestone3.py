import json
import subprocess
import sys

from geod.census import census_status, load_cases


def test_cases_file_contains_all_documented_interval_cases():
    cases = load_cases("cases.json")
    assert len(cases) == 18
    assert len({case["id"] for case in cases}) == 18
    assert {case["id"] for case in cases} == {f"S-{i:02d}" for i in range(1, 11)} | {f"R-{i:02d}" for i in range(1, 5)} | {f"H-{i:02d}" for i in range(1, 5)}


def test_census_saves_endpoints_summary_and_reuses_unchanged_definitions(tmp_path):
    out = tmp_path / "results"
    command = [sys.executable, "-m", "geod", "census", "--cases", "cases.json", "--out", str(out)]
    first = subprocess.run(command, capture_output=True, text=True)
    assert first.returncode == 0, f"stdout={first.stdout}\nstderr={first.stderr}"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "passed", f"summary={summary}; stdout={first.stdout}\nstderr={first.stderr}"
    assert len(summary["cases"]) == 18
    for item in summary["cases"]:
        result = json.loads((out / (item["id"] + ".json")).read_text())
        assert set(result["endpoints"]) == {"lower", "upper"}
        assert result["justification"]
        assert result["validation"]["status"] == "passed"
    assert all(item["status"] == "cached" for item in census_status(load_cases("cases.json"), out))


def test_status_distinguishes_missing_and_stale_definitions(tmp_path):
    case = {"id": "S-01", "metric": "1-2*M/r", "params": {"M": 1}, "impact": 0,
            "interval": {"parameter": "b", "bounds": [6, 7]}}
    out = tmp_path / "results"
    assert census_status([case], out)[0]["status"] == "missing"
    out.mkdir()
    (out / "S-01.json").write_text(json.dumps({"case_id": "S-01", "definition_hash": "old", "validation": {"status": "passed"}}))
    assert census_status([case], out)[0]["status"] == "stale"


def test_undetermined_verdict_has_conservative_bounds_and_method():
    from geod.census import _valid_verdict, _verdict

    samples = [(float(i), {"captured": False, "alpha": alpha, "error": 0.0})
               for i, alpha in enumerate((1.0, 7.0, 13.0))]
    verdict, justification = _verdict({}, samples)
    assert verdict["verdict"] == "undetermined"
    assert "n_min" in verdict and "n_max" in verdict
    assert isinstance(verdict["n_min"], int) and not isinstance(verdict["n_min"], bool)
    assert verdict["n_min"] >= 0
    assert (verdict["n_max"] is None or
            (isinstance(verdict["n_max"], int) and not isinstance(verdict["n_max"], bool)
             and verdict["n_max"] >= verdict["n_min"]))
    observed = [int(alpha // (2 * 3.141592653589793)) for alpha in (1.0, 7.0, 13.0)]
    assert verdict["n_min"] <= min(observed)
    assert verdict["n_max"] is None or verdict["n_max"] >= max(observed)
    assert "conservative" in justification
    endpoints = {"lower": samples[0][1], "upper": samples[-1][1]}
    assert not _valid_verdict({**verdict, "verdict": "determined"}, endpoints)
    assert not _valid_verdict({key: value for key, value in verdict.items() if key != "n_min"}, endpoints)
    assert not _valid_verdict({key: value for key, value in verdict.items() if key != "n_max"}, endpoints)
    assert not _valid_verdict({"verdict": "undetermined", "n_min": 3, "n_max": 2}, endpoints)


def test_schwarzschild_interval_below_photon_barrier_is_captured():
    from geod.census import _verdict

    case = {"metric": "1 - 2*M/r", "params": {"M": 1},
            "interval": {"parameter": "b", "bounds": [5.10, 5.15]}}
    captured = {"captured": True}
    verdict, justification = _verdict(case, [(5.10, captured), (5.15, captured)])
    assert verdict == {"verdict": "captured"}
    assert "analytic" in justification


def test_schwarzschild_finite_escaping_intervals_use_monotonicity():
    from geod.census import _verdict

    cases = [
        ({"metric": "1 - 2*M/r", "params": {"M": 1},
          "interval": {"parameter": "b", "bounds": [5.19616, 5.19620]}},
         (15.0, 8.0), "undetermined"),
        ({"metric": "1 - 2*M/r", "params": {"M": 1},
          "interval": {"parameter": "b", "bounds": [6.0, 7.0]}},
         (1.0, 0.5), "determined"),
    ]
    for case, angles, expected in cases:
        samples = [(bound, {"captured": False, "alpha": angle, "error": 1e-10})
                   for bound, angle in zip(case["interval"]["bounds"], angles)]
        verdict, explanation = _verdict(case, samples)
        assert verdict["verdict"] == expected, (verdict, explanation)
        if expected == "undetermined":
            assert verdict["n_min"] == 1 and verdict["n_max"] == 2
        else:
            assert verdict["n"] == 0
