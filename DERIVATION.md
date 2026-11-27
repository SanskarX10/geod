# Strong-deflection coefficients

Assume the accepted metric describes a static, spherically symmetric line
 element with radial and temporal functions `f(r)` and `1/f(r)`, and angular
factor `r^2`. Define `V(r)=f(r)/r^2`. The exact circular-photon condition is
`V'(r_ph)=0`, equivalently `r_ph f'(r_ph)-2 f(r_ph)=0`; its critical impact
parameter is exactly `b_c=1/sqrt(V(r_ph))`. The code finds photon-orbit roots
numerically and selects the outermost orbit classified as unstable. Thus the
reported orbit and `b_c` are numerical root results, not closed-form roots.

For a turning point `r_0`, set `z=1-r_0/r`. The exact half-ray integral
becomes

```
I = (b/r_0) integral_0^1 dz / sqrt(1 - V(r_0/(1-z))/V(r_0)),
alpha = 2 I - pi.
```

At the critical orbit write
`H(z)=1-V(r_ph/(1-z))/V(r_ph)=z^2 h(z)`. Its quadratic coefficient is
`h(0)=-r_ph^2 V''(r_ph)/(2 V(r_ph))`. The logarithmic coefficient is then
`abar=b_c/(r_ph sqrt(h(0)))`, equivalent to
`sqrt(2/(2 f(r_ph)-r_ph^2 f''(r_ph)))`. This is the metric-derived
coefficient; no deflection curve is fitted.

To compute the constant coefficient, subtract the critical singularity from
the critical integral. With `h_0=h(0)`,

```
C = integral_0^1 [2 b_c/(r_ph z sqrt(h(z))) - 2 abar/z] dz,
bbar = C + 2 abar ln(2) + abar ln(h_0/2) - pi.
```

These expressions follow by matching the critical integral to a turning point
whose fractional radial displacement is `x=(r_0-r_ph)/r_ph`. Locally,
`delta=b/b_c-1=(h_0/2)x^2+O(x^3)`, while the un-subtracted integral has
singular part `-2 abar ln(x)+2 abar ln(2)`. Hence the deflection is
`-abar ln(delta)+bbar+O(sqrt(delta))` in general; a more symmetric metric or
higher-order cancellation can make the remainder smaller. The asymptotic form
is useful arbitrarily close to the critical impact parameter, where direct
quadrature is poorly conditioned. It is not asserted to be an exact formula
at finite delta; use direct deflection away from the asymptotic regime.

The orbit roots and the integral are numerical. Near `z=0`, direct evaluation
of `1-V/V_ph` loses digits, so the implementation fits `h(z)=H(z)/z^2` on a
small interval and integrates the subtracted, finite integrand there. It uses
the metric directly for the remaining interval and adaptive QUADPACK
quadrature with absolute and relative tolerances `2e-12`. The reported
coefficient error estimates include quadrature error and sensitivity to the
local-fit order; orbit and impact estimates include conservative root and
floating-point margins. They are numerical estimates, not formal interval
proofs. The local fit is restricted to `z<=1e-4`; outside it the original
metric expression is evaluated. For comparisons with direct deflection, the
asymptotic prediction should only be treated as accurate when its remainder
is below the requested tolerance.
