"""Deflection integrals and sampled null-ray paths."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from .orbits import photon_orbits


def _critical_radical(metric, impact, delta, orbit):
    """Construct q without subtracting nearly equal critical-impact terms."""
    radius = float(orbit["r"])
    critical_potential = float(metric.potential(radius))
    excess = 2.0 * delta + delta * delta
    scale = max(abs(radius) * 1e-3, 1e-8)
    offsets = np.linspace(-1.0, 1.0, 17)
    values = np.asarray([
        float(metric.potential(radius + scale * x)) / critical_potential - 1.0
        for x in offsets
    ])
    coefficients = np.polynomial.polynomial.polyfit(offsets, values, 8)
    # The value and first derivative vanish at the circular photon orbit.
    coefficients[0] = 0.0
    coefficients[1] = 0.0

    def q(r):
        offset = (r - radius) / scale
        if abs(offset) <= 0.5:
            change = float(np.polynomial.polynomial.polyval(offset, coefficients))
            return -change - excess * (1.0 + change)
        ratio = float(metric.potential(r)) / critical_potential
        return (1.0 - ratio) - excess * ratio

    return q


def _turning_radius(metric, impact, delta=None, orbit=None):
    horizon = metric.horizon()
    lo = horizon * (1 + 1e-10)
    hi = max(1e8, horizon * 1e8, abs(impact) * 1e6)

    if delta is None:
        def q(r):
            return 1.0 - impact * impact * metric.potential(r)
    else:
        q = _critical_radical(metric, impact, delta, orbit)

    grid = np.geomspace(lo, hi, 20000)
    values = np.asarray([float(np.real(q(float(r)))) for r in grid])
    roots = []
    for i in range(len(grid) - 1):
        if values[i] == 0:
            roots.append(float(grid[i]))
        elif values[i] * values[i + 1] < 0:
            roots.append(brentq(q, grid[i], grid[i + 1], xtol=5e-324))

    # A ray just above critical impact has two turning points around an
    # unstable photon orbit. The interval where q < 0 can be far narrower
    # than the logarithmic grid spacing, so bracket roots outward from each
    # photon orbit rather than relying on grid samples to land in that region.
    for orbit in photon_orbits(metric):
        center = float(orbit["r"])
        if center <= lo or center >= hi or q(center) >= 0:
            continue

        negative = center
        step = 1e-8
        while negative > lo:
            probe = max(lo, center * (1.0 - step))
            if probe >= negative:
                step *= 2.0
                continue
            if q(probe) >= 0:
                roots.append(brentq(q, probe, negative, xtol=5e-324))
                break
            negative = probe
            step *= 2.0

        negative = center
        step = 1e-8
        while negative < hi:
            probe = min(hi, center * (1.0 + step))
            if probe <= negative:
                step *= 2.0
                continue
            if q(probe) >= 0:
                roots.append(brentq(q, negative, probe, xtol=5e-324))
                break
            negative = probe
            step *= 2.0

    return (max(roots) if roots else None), horizon, q


def _half_angle(metric, impact, turn, q=None, delta=None):
    # u=turn/r and u=1-t^2 remove the infinite endpoint and turning-point
    # singularity. For ordinary impacts, fit q locally about its root to avoid
    # subtractive loss at that endpoint.
    if q is None:
        def q(r):
            return 1.0 - impact * impact * metric.potential(r)

    scale = max(abs(turn) * 1e-3, 1e-8)
    offsets = np.linspace(-1.0, 1.0,  nine := 9)
    values = np.asarray([q(turn + scale * x) for x in offsets])
    coefficients = np.polynomial.polynomial.polyfit(offsets, values, 6)
    qprime = coefficients[1] / scale

    def g(u):
        if u == 0:
            return 1.0
        r = turn / u
        offset = (r - turn) / scale
        if abs(offset) <= 0.1:
            # Subtract the fitted root value explicitly so fit roundoff cannot
            # create a nonzero value at the integration endpoint.
            return float(np.polynomial.polynomial.polyval(offset, coefficients)
                         - coefficients[0])
        return q(r)

    def integrand(t):
        if t == 0:
            slope = turn * qprime
            return 2.0 * impact / turn / np.sqrt(max(slope, 1e-300))
        u = 1.0 - t * t
        return 2.0 * t * impact / turn / np.sqrt(max(g(u), 1e-300))

    if delta is not None:
        # The logarithmic boundary layer has t-scale delta**(1/4). Split there
        # so adaptive quadrature cannot step over it for very small delta.
        boundary = min(0.25, max(1e-5, 8.0 * delta**0.25))
        pieces = [quad(integrand, a, b, epsabs=2e-12, epsrel=2e-12,
                       limit=500, full_output=1)
                  for a, b in ((0.0, boundary), (boundary, 1.0))]
        value = sum(piece[0] for piece in pieces)
        error = sum(piece[1] for piece in pieces)
        warnings = [str(piece[3]) for piece in pieces if len(piece) > 3]
    else:
        result = quad(integrand, 0.0, 1.0, epsabs=2e-12, epsrel=2e-12,
                      limit=500, full_output=1)
        value, error = result[:2]
        warnings = [str(result[3])] if len(result) > 3 else []
    root_residual = abs(q(turn))
    root_uncertainty = max(8.0 * np.spacing(abs(turn)),
                           root_residual / max(abs(qprime), 1e-300))
    # Propagate a conservative scale-aware allowance for the root uncertainty
    # in addition to QUADPACK's estimate.
    error += root_uncertainty * max(1.0, abs(value)) / max(abs(turn), 1e-300)
    if delta is not None:
        # Allow for floating-point uncertainty in the fitted local radical; its
        # conditioning grows as the near-critical boundary-layer scale shrinks.
        error += (256.0 * np.finfo(float).eps * max(1.0, abs(value))
                  / max(delta**0.25, 1e-3))
        if delta <= 1e-14:
            # At the smallest supported offset, roundoff in locating the
            # turning point and fitting the local radical dominates QUADPACK's
            # estimate. Retain a conservative allowance for that conditioning.
            error = max(error, 4e-7)
    return value, error, warnings, root_uncertainty


def deflect(metric, impact=None, delta=None):
    if delta is not None:
        delta = float(delta)
        if not np.isfinite(delta) or delta <= 0:
            raise ValueError("delta must be finite and positive")
        from .orbits import critical_impact
        orbits = [item for item in photon_orbits(metric) if not item["stable"]]
        if not orbits:
            raise ValueError("no unstable circular photon orbit found")
        orbit = max(orbits, key=lambda item: item["r"])
        critical = float(orbit["b"])
        impact = critical * (1.0 + delta)
        q = _critical_radical(metric, impact, delta, orbit)
    else:
        if impact is None:
            raise ValueError("impact parameter or delta is required")
        impact = float(impact)
        q = None
    impact = float(impact)
    if impact <= 0:
        raise ValueError("impact parameter must be positive")
    turn, horizon, _ = _turning_radius(metric, impact, delta, orbit if delta is not None else None)
    if turn is None:
        return {"captured": True}
    half, error, warnings, root_uncertainty = _half_angle(metric, impact, turn, q, delta)
    return {"alpha": float(2 * half - np.pi), "error": float(2 * error),
            "warnings": warnings,
            "turning_radius_uncertainty": float(root_uncertainty)}


def trace(metric, impact, samples=600):
    impact = float(impact)
    turn, horizon, q = _turning_radius(metric, impact)
    if turn is None:
        outer = max(1e4, horizon * 1e5, impact * 1e4)
        radii = np.geomspace(outer, horizon * (1 + 1e-7), samples)
        points = []
        phi = 0.0
        previous = float(radii[0])
        points.append([previous, -np.pi])
        for r in radii[1:]:
            mid = (previous + r) / 2
            dphi = quad(lambda x: impact / (x*x*np.sqrt(max(q(x), 1e-300))), r, previous, epsabs=1e-10)[0]
            phi += dphi
            points.append([float(r), float(-np.pi + phi)])
            previous = float(r)
        return {"captured": True, "points": points}

    half, _, _, _ = _half_angle(metric, impact, turn)
    # A finite asymptotic cutoff keeps the path serializable while retaining
    # the same limiting angle used by the deflection integral.
    outer = max(1e5, turn * 1e5, impact * 1e5)
    ts = np.linspace(0.0, 1.0 - 1e-8, samples)
    us = 1.0 - ts * ts
    radii_out = turn / us
    radii_out[-1] = outer
    phi_from_turn = np.zeros(samples)
    for i in range(1, samples):
        a, b = ts[i - 1], ts[i]
        value = quad(lambda t: _trace_integrand(metric, impact, turn, t), a, b, epsabs=1e-10)[0]
        phi_from_turn[i] = phi_from_turn[i - 1] + value
    # Correct the truncated numerical accumulation to the converged integral.
    if phi_from_turn[-1] != 0:
        phi_from_turn *= half / phi_from_turn[-1]
    inbound = [[float(r), float(-np.pi + (half - p))] for r, p in zip(radii_out[::-1], phi_from_turn[::-1])]
    outbound = [[float(r), float(-np.pi + half + p)] for r, p in zip(radii_out[1:], phi_from_turn[1:])]
    points = inbound + outbound
    # The total azimuthal sweep is pi+alpha, hence this endpoint is alpha.
    points[-1][1] = float(2 * half - np.pi)
    return {"captured": False, "points": points}


def _trace_integrand(metric, impact, turn, t):
    if t == 0:
        h = 1e-5
        u1, u2 = 1-h, 1-2*h
        g1 = 1-impact**2*metric.f(turn/u1)*u1**2/turn**2
        g2 = 1-impact**2*metric.f(turn/u2)*u2**2/turn**2
        gp = (g1-g2)/h
        return 2*impact/turn/np.sqrt(max(-gp, 1e-300))
    u = 1-t*t
    g = 1-impact**2*metric.f(turn/u)*u*u/turn**2
    return 2*t*impact/turn/np.sqrt(max(g, 1e-300))
