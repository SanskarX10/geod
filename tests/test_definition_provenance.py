import json

import pytest

from geod.census import definition_hash, evaluate_case, run_census
from geod.delivery import create_bundle, verify_bundle


def _case(bounds):
    return {
        "id": "S-08",
        "metric": "1 - 2*M/r",
        "params": {"M": 1},
        "impact": 0,
        "interval": {"parameter": "b", "bounds": bounds},
    }


def test_custom_same_id_definition_is_bundled_and_recomputed(tmp_path):
    custom = _case([20, 22])
    cases_file = tmp_path / "custom-cases.json"
    cases_file.write_text(json.dumps({"cases": [custom]}), encoding="utf-8")
    results = tmp_path / "results"
    assert run_census(str(cases_file), str(results)) == 0

    saved = json.loads((results / "S-08.json").read_text(encoding="utf-8"))
    assert saved["case"] == custom
    assert saved["definition_hash"] == definition_hash(custom)
    bundle = tmp_path / "bundle"
    create_bundle(results, bundle)

    bundled_case = json.loads((bundle / "cases.json").read_text(encoding="utf-8"))["cases"][0]
    bundled_report = json.loads((bundle / "results" / "S-08.json").read_text(encoding="utf-8"))
    assert bundled_case == custom
    assert bundled_report["case"] == custom
    assert bundled_report["definition_hash"] == definition_hash(bundled_case)
    assert verify_bundle(bundle) == (True, "bundle verified")
    assert verify_bundle(bundle, "S-08") == (True, "bundle verified")


def test_bundle_rejects_unrecoverable_definition_hash(tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    unmatched = _case([20, 22])
    (results / "summary.json").write_text('{"status":"passed","cases":[]}', encoding="utf-8")
    report = evaluate_case(unmatched)
    report.pop("case")
    (results / "S-08.json").write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cases.json").write_text(json.dumps({"cases": [_case([30, 31])]}), encoding="utf-8")

    with pytest.raises(ValueError, match="no case definition matching saved hash for report S-08"):
        create_bundle(results, tmp_path / "bundle")
