"""Metric-derived strong-deflection coefficients for spherical metrics."""
import math

import numpy as np
from scipy.integrate import quad

from .orbits import photon_orbits


def strong_deflection(metric):
    """Return the outermost unstable photon orbit and its strong coefficients.

    The constant coefficient is evaluated from a subtracted critical-orbit
    integral; no deflection data are fitted.
    """
    unstable = [orbit for orbit in photon_orbits(metric) if not orbit["stable"]]
    if not unstable:
        raise ValueError("no unstable circular photon orbit found outside the horizon")
    orbit = max(unstable, key=lambda item: item["r"])
    radius = float(orbit["r"])
    critical_b = float(orbit["b"])
    potential = metric.potential
    v_ph = float(np.real(potential(radius)))

    # At the critical orbit, H(z)=1-V(r_ph/(1-z))/V(r_ph)=z^2 h(z).
    # Fitting h near zero avoids subtracting nearly equal potentials when
    # evaluating the regularized integral. The two fit orders also provide a
    # useful numerical sensitivity estimate.
    z_scale = 0.004
    z_samples = np.linspace(0.0005, z_scale, 12)
    h_samples = np.asarray([
        (1.0 - float(np.real(potential(radius / (1.0 - z)))) / v_ph) / z**2
        for z in z_samples
    ])

    def fit_h(degree):
        scaled = z_samples / z_scale
        return np.polynomial.polynomial.polyfit(scaled, h_samples, degree)

    coeff = fit_h(5)
    lower_order = fit_h(4)
    h0 = float(coeff[0])
    if not np.isfinite(h0) or h0 <= 0:
        raise ValueError("photon orbit does not have a positive quadratic deflection barrier")

    def h_fit(z):
        return float(np.polynomial.polynomial.polyval(z / z_scale, coeff))

    abar = critical_b / (radius * math.sqrt(h0))
    z_cut = 1e-4

    def regularized_small(z):
        if z == 0:
            h1 = float(coeff[1] / z_scale)
            return -abar * h1 / h0
        hz = h_fit(z)
        if hz <= 0:
            raise ValueError("invalid local expansion at the photon orbit")
        return (2.0 * critical_b / (radius * math.sqrt(hz)) - 2.0 * abar) / z

    def regularized_exact(z):
        r = radius / (1.0 - z)
        h = (1.0 - float(np.real(potential(r))) / v_ph) / z**2
        if h <= 0 or not np.isfinite(h):
            raise ValueError("metric has a non-positive deflection radicand outside the photon orbit")
        return (2.0 * critical_b / (radius * math.sqrt(h)) - 2.0 * abar) / z

    local, local_error = quad(regularized_small, 0.0, z_cut, epsabs=2e-12, epsrel=2e-12, limit=100)
    outer, outer_error = quad(regularized_exact, z_cut, 1.0, epsabs=2e-12, epsrel=2e-12, limit=300)
    h0_alt = float(lower_order[0])
    abar_alt = critical_b / (radius * math.sqrt(h0_alt)) if h0_alt > 0 else abar
    integral_constant = local + outer
    bbar = integral_constant + 2.0 * abar * math.log(2.0) + abar * math.log(h0 / 2.0) - math.pi

    # Include quadrature error and fit-order sensitivity in the reported
    # estimates; orbit and impact errors are bounded conservatively by the
    # root-finder precision and the metric-derived coefficient sensitivity.
    abar_error = abs(abar - abar_alt) + 2e-12 * max(1.0, abs(abar))
    bbar_error = local_error + outer_error + abs(abar - abar_alt) * (1.0 + abs(math.log(h0 / 2.0)))
    orbit_error = 2e-10 * max(1.0, abs(radius))
    impact_error = abs(critical_b / radius) * orbit_error + 2e-12 * max(1.0, abs(critical_b))
    return {
        "b_c": critical_b,
        "r_ph": radius,
        "abar": float(abar),
        "bbar": float(bbar),
        "errors": {
            "b_c": float(impact_error),
            "r_ph": float(orbit_error),
            "abar": float(abar_error),
            "bbar": float(bbar_error),
        },
    }
