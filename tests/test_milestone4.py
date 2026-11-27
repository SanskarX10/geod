import json
import subprocess
import sys


def _run(*args):
    process = subprocess.run([sys.executable, "-m", "geod", *args], capture_output=True, text=True)
    assert process.returncode == 0, f"command={args}; stdout={process.stdout}\nstderr={process.stderr}"
    return process


def test_bundle_verifies_recomputation_and_names_tampered_file(tmp_path):
    cases = [{"id": "S-08", "metric": "1 - 2*M/r", "params": {"M": 1},
              "impact": 0, "interval": {"parameter": "b", "bounds": [20, 21]}}]
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    results = tmp_path / "results"
    bundle = tmp_path / "bundle"
    _run("census", "--cases", str(cases_file), "--out", str(results))
    _run("bundle", "--results", str(results), "--out", str(bundle))
    _run("verify", str(bundle))
    _run("verify", str(bundle), "--recompute", "S-08")

    report = bundle / "REPORT.md"
    report.write_text(report.read_text(encoding="utf-8") + "tamper\n", encoding="utf-8")
    process = subprocess.run([sys.executable, "-m", "geod", "verify", str(bundle)], capture_output=True, text=True)
    assert process.returncode != 0, f"tampered bundle passed; stdout={process.stdout}\nstderr={process.stderr}"
    assert "REPORT.md" in process.stdout, f"tampered file was not named; stdout={process.stdout}\nstderr={process.stderr}"


def test_selfcheck_cli_completes_full_workflow():
    process = subprocess.run([sys.executable, "-m", "geod", "selfcheck"], capture_output=True, text=True)
    assert process.returncode == 0, f"selfcheck failed; stdout={process.stdout}\nstderr={process.stderr}"
    assert json.loads(process.stdout)["status"] == "passed", f"unexpected selfcheck result; stdout={process.stdout}\nstderr={process.stderr}"
