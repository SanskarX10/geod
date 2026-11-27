"""Creation and verification of portable census result bundles."""
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

from .census import definition_hash, evaluate_case, load_cases, run_census


def _read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _case_from_report(report):
    if not isinstance(report, dict):
        return None
    for key in ("case", "definition", "case_definition"):
        case = report.get(key)
        if isinstance(case, dict) and "id" in case:
            return case
    return None


def _saved_reports(results_dir):
    reports = {}
    for path in sorted(results_dir.glob("*.json")):
        if path.name == "summary.json":
            continue
        report = _read_json(path)
        case_id = report.get("case_id", path.stem)
        reports[case_id] = report
    if not reports:
        raise ValueError("results directory contains no per-case JSON reports")
    return reports


def _case_definitions(results_dir, reports):
    """Recover each producing definition only when its saved hash confirms it."""
    fallbacks = []
    for candidate in (results_dir / "cases.json", Path("cases.json")):
        if candidate.is_file():
            fallbacks.append({case["id"]: case for case in load_cases(candidate)})

    resolved = []
    for case_id, report in reports.items():
        expected_hash = report.get("definition_hash") if isinstance(report, dict) else None
        if not isinstance(expected_hash, str):
            raise ValueError(f"saved report {case_id} is missing a definition hash")
        case = _case_from_report(report)
        if (case is None or case.get("id") != case_id
                or definition_hash(case) != expected_hash):
            case = None
            for fallback in fallbacks:
                candidate = fallback.get(case_id)
                if candidate is not None and definition_hash(candidate) == expected_hash:
                    case = candidate
                    break
        if case is None:
            raise ValueError(f"no case definition matching saved hash for report {case_id}")
        resolved.append(case)
    return resolved


def _report_text(summary, reports):
    lines = ["# Geodesic census report", "",
             "This report is generated solely from the saved summary and per-case reports.",
             "", "## Summary", "", "```json",
             json.dumps(summary, indent=2, sort_keys=True, allow_nan=False), "```", "",
             "## Per-case saved results", ""]
    for case_id, result in reports.items():
        lines.extend([f"### {case_id}", "", "```json",
                      json.dumps(result, indent=2, sort_keys=True, allow_nan=False),
                      "```", ""])
    return "\n".join(lines)


def create_bundle(results, out):
    """Package saved census artifacts and hash every payload file."""
    results_dir = Path(results)
    out_dir = Path(out)
    summary_path = results_dir / "summary.json"
    reports = _saved_reports(results_dir)
    if summary_path.is_file():
        summary = _read_json(summary_path)
    else:
        # A caller may bundle individually saved reports without having run the
        # census driver that writes summary.json. Build the standard summary
        # shape from those reports rather than discarding their provenance.
        summary_cases = []
        all_passed = True
        for case_id, report in reports.items():
            validation = report.get("validation", {}) if isinstance(report, dict) else {}
            verdict = report.get("verdict") if isinstance(report, dict) else None
            summary_cases.append({
                "id": case_id,
                "verdict": verdict,
                "validation": validation,
            })
            all_passed = all_passed and isinstance(validation, dict) and validation.get("status") == "passed"
        summary = {
            "status": "passed" if all_passed else "failed",
            "cases": summary_cases,
        }
    cases = _case_definitions(results_dir, reports)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "results").mkdir(parents=True)
    source_cases = next((candidate for candidate in
                         (results_dir / "cases.json", Path("cases.json"))
                         if candidate.is_file() and {case["id"]: case for case in load_cases(candidate)} == {case["id"]: case for case in cases}), None)
    if source_cases is not None:
        shutil.copyfile(source_cases, out_dir / "cases.json")
    else:
        _write_json(out_dir / "cases.json", {"cases": cases})
    if summary_path.is_file():
        shutil.copyfile(summary_path, out_dir / "summary.json")
    else:
        _write_json(out_dir / "summary.json", summary)
    for case_id, report in reports.items():
        if not isinstance(case_id, str) or not case_id or "/" in case_id or "\\" in case_id:
            raise ValueError("saved report has an unsafe case id")
        _write_json(out_dir / "results" / (case_id + ".json"), report)
    (out_dir / "REPORT.md").write_text(_report_text(summary, reports), encoding="utf-8")

    files = {}
    for path in sorted(item for item in out_dir.rglob("*") if item.is_file()):
        relative = path.relative_to(out_dir).as_posix()
        files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write_json(out_dir / "manifest.json", {"algorithm": "sha256", "files": files})
    return out_dir


def _manifest_mismatches(bundle_dir):
    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return ["manifest.json"]
    try:
        manifest = _read_json(manifest_path)
        expected = manifest["files"]
        if manifest.get("algorithm") != "sha256" or not isinstance(expected, dict):
            return ["manifest.json"]
    except (OSError, ValueError, KeyError, TypeError):
        return ["manifest.json"]

    actual_paths = {path.relative_to(root).as_posix(): path
                    for path in root.rglob("*") if path.is_file() and path != manifest_path}
    mismatches = []
    for relative in sorted(set(expected) | set(actual_paths)):
        path = actual_paths.get(relative)
        if path is None or not isinstance(expected.get(relative), str):
            mismatches.append(relative)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected[relative]:
            mismatches.append(relative)
    return mismatches


def _values_match(expected, actual):
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isfinite(float(expected)) and math.isfinite(float(actual)) and abs(expected - actual) <= 1e-8
    if isinstance(expected, dict) and isinstance(actual, dict):
        return (expected.keys() == actual.keys()
                and all(_values_match(expected[key], actual[key]) for key in expected))
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(_values_match(a, b) for a, b in zip(expected, actual))
    return type(expected) is type(actual) and expected == actual


def verify_bundle(bundle, recompute=None):
    """Return (success, message), checking hashes and optionally one case anew."""
    root = Path(bundle)
    mismatches = _manifest_mismatches(root)
    if mismatches:
        return False, "manifest mismatch: " + ", ".join(mismatches)
    if recompute is not None:
        try:
            cases = load_cases(root / "cases.json")
            case = next((item for item in cases if item["id"] == recompute), None)
            if case is None:
                return False, "unknown case ID: " + str(recompute)
            saved_path = root / "results" / (recompute + ".json")
            if not saved_path.is_file():
                return False, "missing bundled result: results/" + recompute + ".json"
            saved = _read_json(saved_path)
            fresh = evaluate_case(case)
            for key in ("endpoints", "verdict"):
                if key not in saved or key not in fresh or not _values_match(saved[key], fresh[key]):
                    return False, "recomputation mismatch: results/" + recompute + ".json (" + key + ")"
        except Exception as exc:
            return False, "recomputation failed for " + str(recompute) + ": " + str(exc)
    return True, "bundle verified"


def selfcheck():
    """Run a full census, package it, and exercise intact and tampered verification."""
    cases_path = Path(__file__).resolve().parent.parent / "cases.json"
    with tempfile.TemporaryDirectory(prefix="geod-selfcheck-") as temporary:
        root = Path(temporary)
        results = root / "results"
        bundle = root / "bundle"
        if run_census(str(cases_path), str(results)) != 0:
            raise RuntimeError("selfcheck census did not pass")
        create_bundle(results, bundle)
        ok, message = verify_bundle(bundle)
        if not ok:
            raise RuntimeError("selfcheck intact-bundle verification failed: " + message)
        cases = load_cases(bundle / "cases.json")
        ok, message = verify_bundle(bundle, cases[0]["id"])
        if not ok:
            raise RuntimeError("selfcheck recomputation failed: " + message)
        damaged = root / "damaged"
        shutil.copytree(bundle, damaged)
        report = damaged / "REPORT.md"
        report.write_text(report.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
        ok, message = verify_bundle(damaged)
        if ok or "REPORT.md" not in message:
            raise RuntimeError("selfcheck failed to detect bundle tampering: " + message)
    return {"status": "passed", "workflow": ["census", "bundle", "verify", "recompute", "tamper"]}
