"""Independent check of the variance series at the critical order.

sigma_d^2 = sum_{j>=2} j [ (1+d^{1-j})^2 (alpha_j - beta_j/d)^2
                          + (1-d^{1-j})^2 (alpha_j + beta_j/d)^2 ],
alpha_j = a_j(F_{p,d^-2}), beta_j = a_j(F_{p,1}),
a_j(f) = (1/pi) int_0^pi f(1+c+2 sqrt(c) cos t) cos(j t) dt.

Written directly from the formula.
"""
import json
import numpy as np
from scipy.optimize import brentq

N = 4096
T = (np.arange(N) + 0.5) * np.pi / N          # Chebyshev nodes


def mp(p, c):
    """M_p(c) and dM_p/dp: integrals of x^p and x^p log x against MP(c)."""
    x = 1 + c + 2 * np.sqrt(c) * np.cos(T)
    w = 2 / x * np.sin(T) ** 2 / N            # dMP = (2/(pi x)) sin^2 t dt
    xp = x ** p
    return float(np.sum(w * xp)), float(np.sum(w * xp * np.log(x)))


def phi(p, c):
    m, dm = mp(p, c)
    return np.log(m) - p * dm / m


def gap(p, d):
    return 2 * (phi(p, 1.0) - phi(p, d ** -2.0)) + 2 * np.log(d)


def coeffs(p, c, J):
    m, dm = mp(p, c)
    x = 1 + c + 2 * np.sqrt(c) * np.cos(T)
    f = ((1 + p * dm / m) * x ** p - p * x ** p * np.log(x)) / m
    return np.array([np.sum(f * np.cos(j * T)) / N for j in range(J + 1)])


def variance(p, d, J=200):
    a = coeffs(p, d ** -2.0, J)
    b = coeffs(p, 1.0, J) / d
    j = np.arange(J + 1)
    r = float(d) ** (1.0 - j)
    term = j * ((1 + r) ** 2 * (a - b) ** 2 + (1 - r) ** 2 * (a + b) ** 2)
    return float(term[2:].sum()), term, a, b


if __name__ == "__main__":
    out = {}
    for d in (2, 3, 4, 8):
        p = brentq(gap, 3.8, 60.0, args=(d,), xtol=1e-14)
        v, term, a, b = variance(p, d)
        h = 1e-5
        slope = (gap(p + h, d) - gap(p - h, d)) / (2 * h)
        x = d ** -2.0
        al2 = -p ** 2 / 2 * (mp(p + 1, x)[1] / mp(p, x)[0] - mp(p + 1, x)[0] * mp(p, x)[1] / mp(p, x)[0] ** 2)
        out[d] = dict(P=p, variance=v, sd=v ** 0.5, slope=slope, root_sd=v ** 0.5 / abs(slope),
                      first_mode=[float(a[1]), float(b[1] * d)],
                      modes_2_to_5=[float(t) for t in term[2:6]],
                      mode2_alpha=[float(a[2]), float(al2)],
                      mode2_beta=[float(b[2] * d), -3 * p ** 2 / (p + 2) ** 2])
    print(json.dumps(out, indent=1))
