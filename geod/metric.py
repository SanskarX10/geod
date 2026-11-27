"""Safe expression evaluation and basic metric-domain discovery."""
import ast

import numpy as np
from scipy.optimize import brentq

_ALLOWED_FUNCS = {"exp": np.exp, "sqrt": np.sqrt, "log": np.log}
_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult,
                  ast.Div, ast.Pow, ast.Mod, ast.USub, ast.UAdd, ast.Constant,
                  ast.Name, ast.Load, ast.Call)


class Metric:
    def __init__(self, expression, params=None):
        self.expression = str(expression)
        self.params = dict(params or {})
        tree = ast.parse(self.expression, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_NODES):
                raise ValueError("unsupported syntax in metric expression")
            if isinstance(node, ast.Name) and node.id not in (set(self.params) | {"r"} | set(_ALLOWED_FUNCS)):
                raise ValueError("unknown name in metric expression: " + node.id)
            if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS or node.keywords):
                raise ValueError("only exp, sqrt, and log calls are supported")
        self._code = compile(tree, "<metric>", "eval")
        self._globals = {"__builtins__": {}, **_ALLOWED_FUNCS}

    def f(self, r):
        return eval(self._code, self._globals, {**self.params, "r": r})

    def df(self, r):
        h = 1e-20
        return float(np.imag(self.f(complex(r, h))) / h)

    def potential(self, r):
        return self.f(r) / (r * r)

    def horizon(self):
        scales = [abs(float(v)) for v in self.params.values() if np.isscalar(v) and float(v) != 0]
        scale = max(scales, default=1.0)
        # Numeric literals can set a radial scale independently of named
        # parameters, so include them when choosing the outer search bound.
        tree = ast.parse(self.expression, mode="eval")
        literal_scales = [
            abs(float(node.value))
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and np.isfinite(float(node.value))
            and float(node.value) != 0
        ]
        upper_scale = max([scale, *literal_scales])
        # Parameter magnitudes are not a reliable lower bound for the horizon:
        # a large-scale contribution can coexist with a much smaller horizon.
        # Start with a conservative lower bound, then expand downwards if the
        # sampled domain contains no root. The largest bracketed root is the
        # outer horizon.
        lower = max(min(scale * 1e-8, 1e-8), np.finfo(float).tiny)
        upper = max(upper_scale * 1e8, lower * 1e16)
        roots = []
        for _ in range(40):
            radii = np.geomspace(lower, upper, 16000)
            vals = np.asarray([float(np.real(self.f(float(r)))) for r in radii])
            roots = []
            for i in range(len(radii) - 1):
                if vals[i] == 0:
                    roots.append(float(radii[i]))
                elif vals[i] * vals[i + 1] < 0:
                    roots.append(brentq(lambda x: float(np.real(self.f(x))), radii[i], radii[i + 1], xtol=5e-324))
            if roots or lower <= np.finfo(float).tiny:
                break
            lower = max(lower / 1e8, np.finfo(float).tiny)
        if not roots:
            raise ValueError("no positive horizon found in the searched domain")
        return max(roots)
