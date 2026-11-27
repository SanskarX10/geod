"""Photon-sphere and critical-impact discovery."""
import ast

import numpy as np
from scipy.optimize import brentq, minimize_scalar


def _search_domain(metric, horizon):
    scales = [abs(horizon)] + [abs(float(v)) for v in metric.params.values() if np.isscalar(v) and float(v) != 0]
    # Metric expressions can encode coordinate scales as numeric literals,
    # independently of their named parameters (for example, a broad feature
    # centered at r=1e9). Include those literals when choosing the search
    # extent so the logarithmic scan covers such features as well.
    tree = ast.parse(metric.expression, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            value = abs(float(node.value))
            if np.isfinite(value) and value > 0:
                scales.append(value)
    return horizon * (1.0 + 1e-9), max(max(scales) * 1e8, horizon * 1e8)


def photon_orbits(metric):
    horizon = metric.horizon()
    lo, hi = _search_domain(metric, horizon)
    grid = np.geomspace(lo, hi, 18000)

    def condition(r):
        return r * metric.df(r) - 2.0 * metric.f(r)

    vals = np.asarray([float(np.real(condition(float(r)))) for r in grid])
    roots = []
    for i in range(len(grid) - 1):
        if vals[i] == 0:
            roots.append(float(grid[i]))
        elif vals[i] * vals[i + 1] < 0:
            roots.append(brentq(condition, grid[i], grid[i + 1], xtol=5e-324))

    # A photon orbit can be an even-multiplicity root, so the condition need
    # not change sign there. Search sampled local extrema in log-radius; an
    # extremum whose condition is zero is a root even when no grid point lands
    # exactly on it.
    log_grid = np.log(grid)
    for i in range(1, len(grid) - 1):
        is_minimum = vals[i] < vals[i - 1] and vals[i] < vals[i + 1]
        is_maximum = vals[i] > vals[i - 1] and vals[i] > vals[i + 1]
        if not (is_minimum or is_maximum):
            continue
        sign = 1.0 if is_minimum else -1.0
        optimum = minimize_scalar(
            lambda x: sign * float(np.real(condition(np.exp(x)))),
            bounds=(log_grid[i - 1], log_grid[i + 1]),
            method="bounded",
            options={"xtol": 1e-14},
        )
        candidate = float(np.exp(optimum.x))
        value = float(np.real(condition(candidate)))
        scale = max(
            1.0,
            abs(candidate * float(np.real(metric.df(candidate)))),
            abs(2.0 * float(np.real(metric.f(candidate)))),
        )
        if abs(value) <= 1e-10 * scale:
            roots.append(candidate)

    roots.sort()
    unique_roots = []
    for root in roots:
        if not unique_roots or abs(root - unique_roots[-1]) > 1e-9 * max(abs(root), abs(unique_roots[-1]), np.finfo(float).tiny):
            unique_roots.append(root)
    roots = unique_roots
    result = []
    for r in roots:
        v = float(np.real(metric.potential(r)))
        if v <= 0:
            continue
        step = 1e-5 * r
        curvature = (metric.potential(r + step) - 2 * metric.potential(r) + metric.potential(r - step)) / step**2
        result.append({"r": float(r), "b": float(1 / np.sqrt(v)), "stable": bool(curvature > 0)})
    return sorted(result, key=lambda orbit: orbit["r"])


def critical_impact(metric):
    orbits = photon_orbits(metric)
    if not orbits:
        raise ValueError("no circular photon orbit found outside the horizon")
    return min(item["b"] for item in orbits)
