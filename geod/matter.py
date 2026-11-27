"""Circular timelike-orbit analysis."""
import ast

import numpy as np
from scipy.optimize import brentq


def _search_domain(metric, horizon):
    scales = [abs(horizon)]
    for value in metric.params.values():
        if np.isscalar(value):
            value = abs(float(value))
            if np.isfinite(value) and value > 0:
                scales.append(value)
    tree = ast.parse(metric.expression, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            value = abs(float(node.value))
            if np.isfinite(value) and value > 0:
                scales.append(value)
    return horizon * (1.0 + 1e-9), max(max(scales) * 1e8, horizon * 1e8)


def _roots(function, grid):
    values = np.asarray([float(np.real(function(float(r)))) for r in grid])
    roots = []
    for index in range(len(grid) - 1):
        left, right = values[index], values[index + 1]
        if left == 0:
            roots.append(float(grid[index]))
        elif np.isfinite(left) and np.isfinite(right) and np.signbit(left) != np.signbit(right):
            roots.append(brentq(function, grid[index], grid[index + 1], xtol=5e-324))
    if values[-1] == 0:
        roots.append(float(grid[-1]))
    roots.sort()
    unique = []
    for root in roots:
        if not unique or abs(root - unique[-1]) > 1e-10 * max(abs(root), abs(unique[-1]), np.finfo(float).tiny):
            unique.append(root)
    return unique


def _second_derivative(metric, r):
    # Differentiate the metric's complex-step first derivative with a
    # fourth-order centered stencil, avoiding cancellation in a direct
    # second-difference of f itself.
    step = np.finfo(float).eps ** 0.2 * abs(r)
    return (metric.df(r - 2 * step) - 8 * metric.df(r - step)
            + 8 * metric.df(r + step) - metric.df(r + 2 * step)) / (12 * step)


def isco_radii(metric):
    """Return (ISCO radius, marginally-bound radius), or None if absent.

    Circular timelike orbits satisfy L^2 = r^3 f'/(2f-rf') and
    E^2 = 2f^2/(2f-rf'). Marginal stability is the zero of the second
    derivative of the effective radial potential at fixed angular momentum;
    marginal binding is E^2 = 1.
    """
    horizon = metric.horizon()
    lower, upper = _search_domain(metric, horizon)
    grid = np.geomspace(lower, upper, 24000)

    def circular_data(r):
        f = float(np.real(metric.f(r)))
        fp = float(np.real(metric.df(r)))
        denominator = 2.0 * f - r * fp
        return f, fp, denominator

    def stability(r):
        f, fp, denominator = circular_data(r)
        fpp = _second_derivative(metric, r)
        # V_eff'' at a circular orbit, multiplied by the positive denominator
        # and r/2; its sign is the radial stability sign.
        return r * f * fpp - 2.0 * r * fp * fp + 3.0 * f * fp

    def marginal_binding(r):
        f, fp, _ = circular_data(r)
        return 2.0 * f * f - 2.0 * f + r * fp

    def is_timelike(r):
        f, fp, denominator = circular_data(r)
        return f > 0 and denominator > 0 and fp > 0

    isco = None
    for root in _roots(stability, grid):
        if not is_timelike(root):
            continue
        # The ISCO is the inner boundary of a stable circular-orbit region.
        delta = max(1e-5 * root, 1e-8 * (root - horizon))
        outside = root + delta
        if is_timelike(outside) and stability(outside) > 0:
            isco = float(root)
            break

    marginally_bound = None
    for root in _roots(marginal_binding, grid):
        if is_timelike(root):
            marginally_bound = float(root)
            break

    return isco, marginally_bound
