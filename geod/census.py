"""Interval census evaluation, validation, and definition-aware result caching."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from .light import deflect
from .metric import Metric
from .orbits import critical_impact

_VALIDATION_TOLERANCE = 1e-8


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def definition_hash(case):
    return hashlib.sha256(_canonical(case).encode("utf-8")).hexdigest()


def load_cases(path):
    with open(path, encoding="utf-8") as stream:
        document = json.load(stream)
    cases = document.get("cases") if isinstance(document, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases file must contain a non-empty cases array")
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each case must be an object")
        required = {"id", "metric", "params", "interval"}
        if not required.issubset(case):
            raise ValueError("case is missing required fields: " + ", ".join(sorted(required - set(case))))
        case_id = case["id"]
        if not isinstance(case_id, str) or not case_id or "/" in case_id or "\\" in case_id:
            raise ValueError("case id must be a non-empty filename-safe string")
        if case_id in seen:
            raise ValueError("duplicate case id: " + case_id)
        seen.add(case_id)
        interval = case["interval"]
        if not isinstance(interval, dict) or interval.get("parameter") not in ("b", "Q", "l"):
            raise ValueError("interval parameter must be b, Q, or l")
        bounds = interval.get("bounds")
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in bounds)
                or bounds[0] > bounds[1]):
            raise ValueError("interval bounds must be two finite numbers in ascending order")
        if not isinstance(case["metric"], str) or not isinstance(case["params"], dict):
            raise ValueError("metric must be a string and params must be an object")
        if interval["parameter"] in ("Q", "l") and "impact" not in case:
            raise ValueError("case is missing required fields: impact")
        if "impact" in case and (isinstance(case["impact"], bool)
                                  or not isinstance(case["impact"], (int, float))
                                  or not math.isfinite(case["impact"])):
            raise ValueError("impact must be a finite number")
    return cases


def _atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _valid_endpoint(outcome):
    if not isinstance(outcome, dict):
        return False
    if outcome.get("captured") is True:
        return set(outcome) == {"captured"}
    if outcome.get("captured") is not False or set(outcome) != {"captured", "alpha", "error"}:
        return False
    alpha = outcome.get("alpha")
    error = outcome.get("error")
    return (not isinstance(alpha, bool) and isinstance(alpha, (int, float))
            and math.isfinite(alpha)
            and not isinstance(error, bool) and isinstance(error, (int, float))
            and math.isfinite(error) and error >= 0)


def _valid_verdict(verdict, endpoints):
    if not isinstance(verdict, dict):
        return False
    kind = verdict.get("verdict")
    if kind == "determined":
        if set(verdict) != {"verdict", "n"}:
            return False
        n = verdict.get("n")
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            return False
        return all(not endpoints[name]["captured"]
                   and _winding(endpoints[name]) == n
                   for name in ("lower", "upper"))
    if kind == "undetermined":
        if set(verdict) != {"verdict", "n_min", "n_max"}:
            return False
        n_min = verdict.get("n_min")
        n_max = verdict.get("n_max")
        if (not isinstance(n_min, int) or isinstance(n_min, bool) or n_min < 0
                or not (n_max is None or (isinstance(n_max, int) and not isinstance(n_max, bool)
                                          and n_max >= n_min))):
            return False
        for name in ("lower", "upper"):
            endpoint = endpoints[name]
            if not endpoint["captured"]:
                winding = _winding(endpoint)
                if winding < n_min or (n_max is not None and winding > n_max):
                    return False
        return True
    if kind not in ("captured", "mixed") or set(verdict) != {"verdict"}:
        return False
    captured = [endpoints[name]["captured"] for name in ("lower", "upper")]
    if kind == "captured":
        return all(captured)
    return any(captured) and not all(captured)


def _valid_cached_report(saved, case):
    if not isinstance(saved, dict):
        return False
    if (saved.get("case_id") != case["id"]
            or saved.get("definition_hash") != definition_hash(case)):
        return False
    endpoints = saved.get("endpoints")
    if (not isinstance(endpoints, dict)
            or set(endpoints) != {"lower", "upper"}
            or not all(_valid_endpoint(endpoints[name]) for name in ("lower", "upper"))):
        return False
    justification = saved.get("justification")
    if not isinstance(justification, str) or not justification.strip():
        return False
    if not _valid_verdict(saved.get("verdict"), endpoints):
        return False
    validation = saved.get("validation")
    if not isinstance(validation, dict) or validation.get("status") != "passed":
        return False
    tolerance = validation.get("tolerance")
    if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance) or tolerance < 0
            or tolerance > _VALIDATION_TOLERANCE):
        return False
    if not isinstance(validation.get("method"), str) or not validation["method"].strip():
        return False
    return all(outcome["captured"] or outcome["error"] <= tolerance
               for outcome in endpoints.values())


def _status(case, out_dir):
    path = Path(out_dir) / (case["id"] + ".json")
    if not path.exists():
        return "missing"
    try:
        with path.open(encoding="utf-8") as stream:
            saved = json.load(stream)
        if _valid_cached_report(saved, case):
            return "cached"
    except (OSError, ValueError, TypeError):
        pass
    return "stale"


def census_status(cases, out_dir):
    return [{"id": case["id"], "status": _status(case, out_dir)} for case in cases]


def _endpoint(case, parameter_value):
    parameter = case["interval"]["parameter"]
    params = dict(case["params"])
    impact = float(case.get("impact", 0.0))
    if parameter == "b":
        impact = float(parameter_value)
    else:
        params[parameter] = float(parameter_value)
    outcome = deflect(Metric(case["metric"], params), impact)
    if outcome.get("captured") is True:
        return {"captured": True}
    alpha = float(outcome["alpha"])
    error = float(outcome["error"])
    if not math.isfinite(alpha) or not math.isfinite(error) or error < 0:
        raise ValueError("deflection returned non-finite or invalid values")
    return {"captured": False, "alpha": alpha, "error": error,
            "_warnings": outcome.get("warnings", []),
            "_turning_radius_uncertainty": outcome.get("turning_radius_uncertainty", 0.0)}


def _winding(outcome):
    if outcome["captured"]:
        return None
    return math.floor(outcome["alpha"] / (2.0 * math.pi))


def _schwarzschild_mass(case):
    expression = "".join(str(case.get("metric", "")).split())
    params = case.get("params", {})
    if expression in ("1-2*M/r", "1-(2*M)/r"):
        mass = params.get("M")
        if (not isinstance(mass, bool) and isinstance(mass, (int, float))
                and math.isfinite(mass) and mass > 0):
            return float(mass)
    return None


def _proves_b_interval_captured(case):
    """Apply the metric-derived critical impact threshold to the full interval."""
    if case["interval"]["parameter"] != "b":
        return False
    try:
        barrier = critical_impact(Metric(case["metric"], case["params"]))
    except (ValueError, ArithmeticError, TypeError):
        return False
    bounds = case["interval"]["bounds"]
    largest_impact = max(abs(float(bounds[0])), abs(float(bounds[1])))
    margin = 1e-10 * max(1.0, barrier)
    return largest_impact < barrier - margin


def _metric_parameter_monotonicity(case):
    """Numerically test whether f is monotone in the varied parameter.

    The test evaluates the actual parsed metric over a parameter grid and a
    logarithmic grid of exterior radii. No expression spelling or family name
    is used; ambiguous or numerically flat behavior is left uncertified.
    """
    interval = case.get("interval", {})
    parameter = interval.get("parameter")
    bounds = interval.get("bounds", [])
    params = case.get("params", {})
    if (parameter == "b" or len(bounds) != 2 or bounds[0] >= bounds[1]
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) for value in bounds)):
        return None
    parameter_values = [float(value) for value in __import__("numpy").linspace(bounds[0], bounds[1], 9)]
    metrics = []
    try:
        for value in parameter_values:
            varied = dict(params)
            varied[parameter] = value
            metrics.append(Metric(case["metric"], varied))
        exterior_start = max(metric.horizon() for metric in metrics) * (1.0 + 1e-5)
        scales = [exterior_start, *[abs(float(value)) for value in params.values()
                                    if isinstance(value, (int, float)) and not isinstance(value, bool)]]
        exterior_end = max(scales) * 1e5
        radii = __import__("numpy").geomspace(exterior_start, exterior_end, 96)
        values = __import__("numpy").asarray(
            [[float(__import__("numpy").real(metric.f(float(radius)))) for radius in radii]
             for metric in metrics])
    except (ValueError, ArithmeticError, TypeError, OverflowError):
        return None
    if not __import__("numpy").isfinite(values).all():
        return None
    differences = __import__("numpy").diff(values, axis=0)
    tolerance = 1e-10 * __import__("numpy").maximum(1.0, __import__("numpy").max(__import__("numpy").abs(values), axis=0))
    positive = differences > tolerance
    negative = differences < -tolerance
    has_positive = bool(positive.any())
    has_negative = bool(negative.any())
    if has_positive == has_negative:
        return None
    direction = 1 if has_positive else -1
    direction_text = "increases" if direction > 0 else "decreases"
    return (direction,
            f"Numerical metric evaluations on a parameter grid and logarithmic exterior-radius grid show f varies monotonically ({direction_text}) throughout the sampled domain; endpoint deflection enclosures are used for the interval verdict.")


def _has_interval_endpoints(case, samples):
    low, high = map(float, case["interval"]["bounds"])
    values = [float(parameter) for parameter, _ in samples]
    return low in values and high in values


def _verdict(case, samples):
    outcomes = [sample[1] for sample in samples]
    monotonicity = _metric_parameter_monotonicity(case)
    # Actual captured and escaping outcomes at parameter values inside the
    # interval prove that both behaviors occur. Agreement among samples, on
    # the other hand, cannot prove what happens between them.
    known = [item for item in outcomes if item is not None]
    captured = [item["captured"] for item in known]
    if any(captured) and not all(captured):
        if monotonicity and _has_interval_endpoints(case, samples):
            return ({"verdict": "mixed"},
                    monotonicity[1] + " The lower- and upper-parameter endpoint outcomes witness capture and escape respectively (in either order); the transition therefore lies within the interval, which is mixed.")
        return ({"verdict": "mixed"},
                "At least one evaluated parameter value is captured and another is escaping. Those witnessed values lie in the requested interval, so both behaviors occur and the interval is mixed.")
    if any(item is None for item in outcomes):
        return ({"verdict": "undetermined", "n_min": 0, "n_max": None},
                "At least one parameter value could not be evaluated reliably, and the available outcomes do not certify the whole interval. The conservative winding-number enclosure is [0, unbounded].")
    if all(captured) and _proves_b_interval_captured(case):
        return ({"verdict": "captured"},
                "The analytic photon-barrier criterion, using the metric-derived critical impact value, shows the interval's largest absolute impact parameter is below the barrier. No exterior turning point exists anywhere in the interval, so every ray is captured.")
    if (all(captured) and monotonicity and _has_interval_endpoints(case, samples)):
        weakest_endpoint = "lower" if monotonicity[0] > 0 else "upper"
        return ({"verdict": "captured"},
                monotonicity[1] + f" Both endpoint rays are captured. The {weakest_endpoint}-parameter endpoint has the weakest barrier, so its captured state certifies capture throughout the interval.")
    if (case.get("interval", {}).get("parameter") == "b"
            and all(not item["captured"] for item in known)):
        low_b, high_b = map(float, case["interval"]["bounds"])
        try:
            barrier = critical_impact(Metric(case["metric"], case["params"]))
        except (ValueError, ArithmeticError, TypeError):
            barrier = float("nan")
        ordered = sorted(samples, key=lambda sample: float(sample[0]))
        angles = [sample[1]["alpha"] for sample in ordered]
        increasing = all(right >= left - 1e-10 for left, right in zip(angles, angles[1:]))
        decreasing = all(right <= left + 1e-10 for left, right in zip(angles, angles[1:]))
        if (low_b > barrier + 1e-10 * max(1.0, barrier)
                and high_b > barrier and (increasing != decreasing)):
            endpoint_values = [sample[1] for sample in (ordered[0], ordered[-1])]
            alpha_min = min(item["alpha"] - item["error"] for item in endpoint_values)
            alpha_max = max(item["alpha"] + item["error"] for item in endpoint_values)
            n_min = max(0, math.floor(alpha_min / (2.0 * math.pi)))
            n_max = max(0, math.floor(alpha_max / (2.0 * math.pi)))
            explanation = ("The interval lies above the metric-derived critical impact value. Deflection evaluations across the interval are numerically monotone in impact parameter, so endpoint error enclosures bound the winding numbers throughout.")
            if n_min == n_max:
                return ({"verdict": "determined", "n": n_min},
                        explanation + " The enclosure lies in one winding bin.")
            return ({"verdict": "undetermined", "n_min": n_min, "n_max": n_max},
                    explanation + " The endpoint uncertainty enclosures span a winding threshold.")
    if (monotonicity and _has_interval_endpoints(case, samples)
            and all(not item["captured"] for item in known)):
        low, high = map(float, case["interval"]["bounds"])
        by_parameter = {float(parameter): outcome for parameter, outcome in samples}
        endpoint_values = [by_parameter[value] for value in (low, high)]
        alpha_min = min(item["alpha"] - item["error"] for item in endpoint_values)
        alpha_max = max(item["alpha"] + item["error"] for item in endpoint_values)
        n_min = max(0, math.floor(alpha_min / (2.0 * math.pi)))
        n_max = max(0, math.floor(alpha_max / (2.0 * math.pi)))
        explanation = (monotonicity[1] + " Both endpoint rays escape; their error-enclosed values bound the deflection over the interval.")
        if n_min == n_max:
            return ({"verdict": "determined", "n": n_min},
                    explanation + " The enclosure lies in one winding bin, so the whole interval has that winding number.")
        return ({"verdict": "undetermined", "n_min": n_min, "n_max": n_max},
                explanation + " The resulting finite winding enclosure spans a threshold, so the interval is undetermined.")
    # Endpoint outcomes (or any finite set of interior samples) cannot rule
    # out transitions between evaluated values when no analytic interval
    # argument is available. Abstain conservatively.
    return ({"verdict": "undetermined", "n_min": 0, "n_max": None},
            "The evaluated parameter values do not provide a rigorous interval-wide enclosure and cannot rule out an unsampled capture or winding transition. The conservative winding-number enclosure is [0, unbounded]; endpoint outcomes are reported separately.")


def evaluate_case(case):
    low, high = map(float, case["interval"]["bounds"])
    lower = _endpoint(case, low)
    upper = lower if low == high else _endpoint(case, high)
    samples = [(low, lower)] if low == high else [(low, lower), (high, upper)]
    if (case["interval"]["parameter"] == "b" and low < high
            and not lower["captured"] and not upper["captured"]):
        for fraction in (0.25, 0.5, 0.75):
            value = low + fraction * (high - low)
            samples.append((value, _endpoint(case, value)))
        samples.sort(key=lambda sample: sample[0])
    diagnostics = [item for item in (lower, upper) if not item["captured"]]
    numerical_warnings = [warning for item in diagnostics for warning in item.get("_warnings", [])]
    turning_uncertainties = [item.get("_turning_radius_uncertainty", 0.0) for item in diagnostics]
    endpoints = {}
    for name, outcome in (("lower", lower), ("upper", upper)):
        endpoints[name] = {key: value for key, value in outcome.items() if not key.startswith("_")}
    verdict, justification = _verdict(case, samples)
    valid = not numerical_warnings
    validation_message = "All endpoint quadratures completed without unresolved numerical warnings; finite error estimates include a turning-radius uncertainty allowance."
    if numerical_warnings:
        validation_message = "Unresolved quadrature warning(s): " + " | ".join(numerical_warnings)
    for endpoint in endpoints.values():
        if not endpoint["captured"] and endpoint["error"] > _VALIDATION_TOLERANCE:
            valid = False
            validation_message = "An endpoint quadrature error exceeds the 1e-8 absolute validation tolerance."
    return {
        "case_id": case["id"],
        "case": case,
        "definition_hash": definition_hash(case),
        "endpoints": endpoints,
        "verdict": verdict,
        "justification": justification,
        "validation": {
            "status": "passed" if valid else "failed",
            "tolerance": _VALIDATION_TOLERANCE,
            "method": validation_message,
            "warnings": numerical_warnings,
            "turning_radius_uncertainty_max": max(turning_uncertainties, default=0.0),
        },
    }


def run_census(cases_path, out_dir):
    cases = load_cases(cases_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    all_passed = True
    summary_path = out / "summary.json"
    # Invalidate any prior successful summary before starting work. Persist
    # progress as failed until every requested case has completed validation.
    _atomic_json(summary_path, {"status": "failed", "cases": []})
    for case in cases:
        path = out / (case["id"] + ".json")
        try:
            if _status(case, out) == "cached":
                with path.open(encoding="utf-8") as stream:
                    result = json.load(stream)
            else:
                result = evaluate_case(case)
                _atomic_json(path, result)
        except Exception as exc:
            results.append({"id": case["id"], "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}"})
            _atomic_json(summary_path, {"status": "failed", "cases": results})
            return 1
        results.append({"id": case["id"], "verdict": result["verdict"], "validation": result["validation"]})
        all_passed = all_passed and result["validation"].get("status") == "passed"
        _atomic_json(summary_path, {"status": "failed", "cases": results})
    summary = {"status": "passed" if all_passed and len(results) == len(cases) else "failed", "cases": results}
    _atomic_json(summary_path, summary)
    return 0 if summary["status"] == "passed" else 1
