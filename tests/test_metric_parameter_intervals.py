from geod.census import evaluate_case


def _case(family, parameter, bounds, impact):
    metric = {
        "R": "1 - 2*M/r + Q**2/r**2",
        "H": "1 - 2*M*r**2/(r**3 + 2*M*l**2)",
    }[family]
    return {
        "id": f"{family}-interval-{bounds[0]}-{bounds[1]}",
        "metric": metric,
        "params": {"M": 1},
        "impact": impact,
        "interval": {"parameter": parameter, "bounds": bounds},
    }


def test_reissner_nordstrom_parameter_interval_verdicts():
    cases = [
        (_case("R", "Q", [0.0, 0.2], 4.9), {"verdict": "captured"}),
        (_case("R", "Q", [0.3, 0.4], 4.9), {"verdict": "captured"}),
        (_case("R", "Q", [0.5, 0.6], 4.9), {"verdict": "mixed"}),
        (_case("R", "Q", [0.6, 0.7], 4.9), {"verdict": "determined", "n": 0}),
    ]
    for case, expected in cases:
        result = evaluate_case(case)
        assert result["verdict"] == expected
        assert "monoton" in result["justification"].lower()
        assert result["validation"]["status"] == "passed"


def test_equivalent_metric_spellings_have_the_same_parameter_verdicts():
    cases = [
        (_case("R", "Q", [0.0, 0.2], 4.9), "1 - (2*M)/r + (Q/r)**2", {"verdict": "captured"}),
        (_case("H", "l", [0.6, 0.7], 5.1), "1 - (2*M*r*r)/(r*r*r + 2*M*l*l)", {"verdict": "determined", "n": 0}),
    ]
    for case, expression, expected in cases:
        case["metric"] = expression
        result = evaluate_case(case)
        assert result["verdict"] == expected
        assert result["validation"]["status"] == "passed"


def test_hayward_parameter_interval_verdicts():
    cases = [
        (_case("H", "l", [0.2, 0.4], 5.1), {"verdict": "captured"}),
        (_case("H", "l", [0.4, 0.5], 5.1), {"verdict": "mixed"}),
        (_case("H", "l", [0.5, 0.6], 5.1),
         {"verdict": "undetermined", "n_min": 0, "n_max": 1}),
        (_case("H", "l", [0.6, 0.7], 5.1), {"verdict": "determined", "n": 0}),
    ]
    for case, expected in cases:
        result = evaluate_case(case)
        assert result["verdict"] == expected
        assert "monoton" in result["justification"].lower()
        assert result["validation"]["status"] == "passed"
