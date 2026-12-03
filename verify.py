#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify.py
=========

Numerical computations for

    M. Khuddush, J. Z. Lobo, S. Tikare,
    "Conditional Ulam Stability of a Generalized Logistic Growth Model"

Reduced model
-------------
    R'(t) = f(R(t)),      f(x) = x^beta (1 - x^gamma)^delta,
    beta in (0,1],  gamma > 0,  delta in {1,2,3,...}.

Comparison equations (common initial value R0)

    L' = f(L) - xi,     B' = f(B) + q(t),  |q| <= xi,     H' = f(H) + xi.

What is checked
---------------
 (V1)  Lemmas 1, 2: closed forms for rho, F_max, f', f'' and x_*
 (V2)  Lemma 3: power inequalities
 (V3)  Lemmas 4, 5: two-sided bounds  c1 xi^(1/d) <= 1-R_xi <= c2 xi^(1/d)
                                          c3 xi^(1/d) <= H_xi-1 <= c4 xi^(1/d)
 (V4)  Theorem 1  (order barrier): sup(R-L) = 1-R_xi >= c1 xi^(1/d)
 (V5)  Theorem 3  (trapping) and Corollary 2 (fixed class D={1}, odd delta)
 (V5b) Theorem 2  (even delta): q = +xi makes B blow up, so sup|B-R| = infinity
       so for even delta only the one-sided bounds of Theorems 3(b) and 4 hold
 (V6)  Theorem 4  (monotone gap): R-L nondecreasing and <= 1-R_xi; and the
       sign test showing R-B < 0 for q = +xi
 (V7)  Theorem 5  (finite-horizon linear estimate) + Example 5 table
 (V8)  Proposition 2 (finite-time blow-up, delta even) and its bounds
 (V9)  the measured stability exponent (log-log slopes) equals 1/delta
 (V10) figures

The computations evaluate the closed forms on parameter grids and along computed
trajectories. They complement, and are not a substitute for, the proofs in the
paper, which cover all admissible residuals and all comparison solutions.

Usage:  python3 verify.py            full run
        python3 verify.py --fast     coarser grids / shorter horizons

Outputs: results/*.json, results/*.tex, figures/*.pdf, figures/*.png
Requires: numpy, scipy, matplotlib.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
RES = HERE / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

import sys as _sys
import time as _time

FAST = "--fast" in _sys.argv
ODE = dict(method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
TOL = 1e-9
NGRID = 40_001 if FAST else 400_001        # dense-output sample count
T_LONG = 60.0 if FAST else 300.0           # long-horizon integrations


# --------------------------------------------------------------------------
# Model data
# --------------------------------------------------------------------------
class Model:
    """All closed-form quantities attached to (beta, gamma, delta)."""

    def __init__(self, beta: float, gamma: float, delta: int):
        assert 0 < beta <= 1 and gamma > 0 and int(delta) == delta and delta >= 1
        self.beta, self.gamma, self.delta = float(beta), float(gamma), int(delta)
        b, g, d = self.beta, self.gamma, self.delta
        self.p = b + d * g                      # p = beta + delta*gamma
        self.rho = (b / self.p) ** (1.0 / g)    # argmax of f on [0,1]
        self.Fmax = (b / self.p) ** (b / g) * (d * g / self.p) ** d

        # inflection: f'' = x^{b-2}(1-x^g)^{d-2} Q(x^g),  Q(u)=A u^2 + B u + C
        self.A = self.p * (self.p - 1.0)
        self.B = -2.0 * b * (self.p - 1.0) + d * g * (1.0 - g)
        self.C = b * (b - 1.0)
        if d == 1:
            u = 1.0  # boundary marker; Lemma 2 concerns d >= 2
        elif self.A == 0:
            u = -self.C / self.B
        else:
            disc = np.sqrt(self.B ** 2 - 4 * self.A * self.C)
            if self.B > 0:
                u = -2 * self.C / (self.B + disc)
            else:
                u = (disc - self.B) / (2 * self.A)
        self.ustar = u
        self.xstar = u ** (1.0 / g) if u > 0 else 0.0

        # constants of Lemmas 3, 4, 5
        mrho = g * min(1.0, self.rho ** (g - 1.0))
        Mrho = g * max(1.0, self.rho ** (g - 1.0))
        m2 = g * min(1.0, 2.0 ** (g - 1.0))
        M2 = g * max(1.0, 2.0 ** (g - 1.0))
        self.c1 = 1.0 / Mrho
        self.c2 = self.rho ** (-b / d) / mrho
        self.c3 = 2.0 ** (-b / d) / M2
        self.c4 = 1.0 / m2
        self.xi2 = 2.0 ** b * (2.0 ** g - 1.0) ** d   # guarantees H_xi <= 2

    # -- the nonlinearity and its derivatives -----------------------------
    def f(self, x):
        x = np.asarray(x, dtype=float)
        return x ** self.beta * (1.0 - x ** self.gamma) ** self.delta

    def fp(self, x):
        b, g, d = self.beta, self.gamma, self.delta
        return x ** (b - 1.0) * (1.0 - x ** g) ** (d - 1.0) * (b - (b + d * g) * x ** g)

    def fpp(self, x):
        b, g, d = self.beta, self.gamma, self.delta
        u = x ** g
        return x ** (b - 2.0) * (1.0 - u) ** (d - 2.0) * (self.A * u * u + self.B * u + self.C)

    # -- perturbed equilibria ---------------------------------------------
    def R_xi(self, xi):
        """unique root of f = xi in (rho, 1)."""
        assert 0 < xi < self.Fmax
        return brentq(lambda x: self.f(x) - xi, self.rho, 1.0 - 1e-16, xtol=1e-15, rtol=8.9e-16)

    def H_xi(self, xi):
        """unique root of f = -xi in (1, 2]; delta odd only."""
        assert self.delta % 2 == 1 and 0 < xi <= self.xi2
        return brentq(lambda x: self.f(x) + xi, 1.0 + 1e-16, 2.0, xtol=1e-15, rtol=8.9e-16)

    # -- flows -------------------------------------------------------------
    def flow(self, R0, T, q=None):
        q = (lambda t: 0.0) if q is None else q
        return solve_ivp(lambda t, y: [float(self.f(y[0])) + q(t)], [0.0, T], [float(R0)], **ODE)


def tail_to_infinity(M, Y, xi):
    """int_Y^infty ds/(f(s)+xi) for even delta, via the substitution u = 1/s.

    A direct quad() call with a lower limit of order 1e8 is unreliable: the
    integrand is concentrated in a relative neighbourhood of Y that the adaptive
    subdivision never resolves, and scipy returns an answer smaller than its own
    error estimate.  Under u = 1/s the integral becomes a proper integral on
    [0, 1/Y] with a smooth integrand:

        int_0^{1/Y} u^{p-2} / ( (1-u^gamma)^delta + xi u^p ) du .
    """
    p, g, d = M.p, M.gamma, M.delta
    val, err = quad(lambda u: u ** (p - 2.0)
                    / ((1.0 - u ** g) ** d + xi * u ** p),
                    0.0, 1.0 / Y, epsabs=1e-30, epsrel=1e-12, limit=600)
    return val, err


def sci(x, sig=4):
    """LaTeX scientific notation, e.g. 3.525\\times10^{-1}."""
    t = f"{x:.{sig-1}e}"
    m, e = t.split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def banner(s):
    print("\n" + "=" * 74)
    print(s)
    print("=" * 74)


REPORT = {}
FAILURES = []


def check(name, ok, info=""):
    ok = bool(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}   {info}")
    if not ok:
        FAILURES.append(name)
    return ok


# ==========================================================================
# V1  closed forms
# ==========================================================================
def v1():
    banner("V1  closed forms for f', f'', rho, F_max, x_*")
    ok = True
    for (b, g, d) in [(0.5, 1, 2), (0.5, 1, 3), (1, 1, 2), (0.5, 2, 2),
                      (0.8, 0.5, 3), (0.3, 1.5, 4), (1, 0.5, 1), (0.5, 1, 5), (0.5, 0.125, 2), (0.5, 0.25, 2)]:
        M = Model(b, g, d)
        xs = np.linspace(0.05, 0.95, 91)
        h = 1e-6
        d1 = (M.f(xs + h) - M.f(xs - h)) / (2 * h)
        d2 = (M.f(xs + h) - 2 * M.f(xs) + M.f(xs - h)) / h ** 2
        e1 = np.max(np.abs(d1 - M.fp(xs)))
        e2 = np.max(np.abs(d2 - M.fpp(xs)))
        # rho is the max of f on [0,1]
        grid = np.linspace(1e-6, 1 - 1e-9, 2_000_001)
        emax = abs(M.f(grid).max() - M.Fmax)
        # x_* really separates concave from convex on (0,1)  [delta >= 2]
        sgn_ok = True
        if M.delta >= 2:
            sgn_ok &= M.rho < M.xstar < 1
            if M.xstar > 1e-6:
                sgn_ok &= M.fpp(0.5 * M.xstar) < 0
            sgn_ok &= M.fpp(0.5 * (M.xstar + 1.0)) > 0
        else:
            sgn_ok &= abs(M.xstar - 1.0) < 1e-12   # delta = 1: f concave on (0,1)
        o = (e1 < 1e-6) and (e2 < 5e-4) and (emax < 1e-8) and sgn_ok
        ok &= check(f"(b,g,d)=({b},{g},{d})", o,
                    f"|f'-num|={e1:.1e} |f''-num|={e2:.1e} |Fmax-max f|={emax:.1e} x*={M.xstar:.6f}")
    return ok


# ==========================================================================
# V2  power inequalities of Lemma 3
# ==========================================================================
def v2():
    banner("V2  Lemma 3   power inequalities")
    ok = True
    for g in [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
        for a in [0.05, 0.2, 0.5, 0.9]:
            x = np.linspace(a, 1.0, 20001)
            lo = g * min(1.0, a ** (g - 1)) * (1 - x)
            hi = g * max(1.0, a ** (g - 1)) * (1 - x)
            v = 1 - x ** g
            o1 = np.all(lo <= v + 1e-14) and np.all(v <= hi + 1e-14)
            y = np.linspace(1.0, 2.0, 20001)
            lo2 = g * min(1.0, 2.0 ** (g - 1)) * (y - 1)
            hi2 = g * max(1.0, 2.0 ** (g - 1)) * (y - 1)
            w = y ** g - 1
            o2 = np.all(lo2 <= w + 1e-14) and np.all(w <= hi2 + 1e-14)
            ok &= check(f"gamma={g}, a={a}", o1 and o2)
    return ok


# ==========================================================================
# V3  two-sided bounds on the perturbed equilibria
# ==========================================================================
def v3():
    banner("V3  Lemmas 4 / 5   c1 xi^(1/d) <= 1-R_xi <= c2 xi^(1/d)  (and H_xi)")
    ok = True
    rows = []
    for (b, g, d) in [(0.5, 1, 2), (0.5, 1, 3), (0.5, 2, 2), (1, 1, 2),
                      (0.3, 1.5, 4), (0.8, 0.5, 3), (1, 0.5, 1), (0.5, 1, 5), (0.5, 0.125, 2), (0.5, 0.25, 2),
                      (1, 1, 1)]:
        M = Model(b, g, d)
        good = True
        for xi in [0.5 * M.Fmax, 1e-2, 1e-4, 1e-6, 1e-8]:
            if xi >= M.Fmax:
                continue
            Rx = M.R_xi(xi)
            good &= (M.c1 * xi ** (1 / d) <= 1 - Rx + 1e-14 <= M.c2 * xi ** (1 / d) + 2e-14)
            if d % 2 == 1 and xi <= M.xi2:
                Hx = M.H_xi(xi)
                good &= (M.c3 * xi ** (1 / d) <= Hx - 1 + 1e-14 <= M.c4 * xi ** (1 / d) + 2e-14)
        rows.append(dict(beta=b, gamma=g, delta=d, c1=M.c1, c2=M.c2, c3=M.c3, c4=M.c4))
        ok &= check(f"(b,g,d)=({b},{g},{d})", good,
                    f"c1={M.c1:.4f} c2={M.c2:.4f} c3={M.c3:.4f} c4={M.c4:.4f}")
    # constants quoted in Example 7
    M111 = Model(1, 1, 1)
    ok &= check("Example 7 constants  (beta,gamma,delta)=(1,1,1)",
                abs(M111.rho - 0.5) < 1e-15 and abs(M111.c1 - 1.0) < 1e-15
                and abs(M111.c2 - 2.0) < 1e-15,
                f"rho={M111.rho} c1={M111.c1} c2={M111.c2} (c2 is 2, not sqrt2)")
    # and the sqrt(2) value really does fail, near xi = 1/4
    xi = 0.249
    Rx = M111.R_xi(xi)
    ok &= check("  1-R_xi <= c2*xi holds but <= sqrt2*xi fails at xi=0.249",
                (1 - Rx <= M111.c2 * xi) and (1 - Rx > np.sqrt(2) * xi),
                f"1-R_xi={1-Rx:.6f}, c2*xi={M111.c2*xi:.6f}, "
                f"sqrt2*xi={np.sqrt(2)*xi:.6f}")
    REPORT["equilibrium_constants"] = rows
    return ok


# ==========================================================================
# V4  Theorem 1  order barrier
# ==========================================================================
def v4():
    banner("V4  Theorem 1   sup_t (R - L) = 1 - R_xi >= c1 xi^(1/delta)")
    print("  note: 1 - R(t) ~ ((delta-1) gamma^delta t)^{-1/(delta-1)} for delta >= 2,")
    print("        so the supremum is approached algebraically; the table reports the")
    print("        exact limit 1-R_xi (root finding) and the measured gap at t = T.")
    ok = True
    tab = []
    for (b, g, d) in [(0.5, 1, 1), (0.5, 1, 2), (0.5, 1, 3), (0.3, 1.5, 4)]:
        M = Model(b, g, d)
        for xi in [1e-2, 1e-4, 1e-6]:
            if xi >= M.Fmax:
                continue
            Rx = M.R_xi(xi)
            R0 = 0.9 if 0.9 > M.rho else 0.5 * (M.rho + 1)
            # integrate long enough that both trajectories are close to their limits
            T = 2.0e3 / max(xi ** (1 - 1 / d), 1e-6)
            R = M.flow(R0, T)
            L = M.flow(R0, T, q=lambda t: -xi)
            tg = np.linspace(0, T, NGRID)
            yr, yl = R.sol(tg)[0], L.sol(tg)[0]
            gap = yr - yl
            # (i) R increases to 1;  L moves monotonically to R_xi
            mono = bool(np.all(np.diff(yr) >= -1e-10)
                        and np.all(np.diff(np.abs(yl - Rx)) <= 1e-10))
            lim_ok = (yr[-1] <= 1.0 + 1e-9) and (abs(yl[-1] - Rx) <= abs(R0 - Rx) + 1e-9)
            # (ii) the gap never exceeds the limit and converges up to it
            below = bool(gap.max() <= (1 - Rx) * (1 + 1e-5) + 1e-9)
            frac = gap.max() / (1 - Rx)
            o = mono and lim_ok and below and frac > 0.5
            tab.append(dict(beta=b, gamma=g, delta=d, xi=xi, one_minus_Rxi=1 - Rx,
                            c1xi=M.c1 * xi ** (1 / d), measured_gap_at_T=float(gap.max()),
                            T=T, fraction_of_limit=float(frac),
                            required_HUS_constant=(1 - Rx) / xi))
            ok &= check(f"d={d}, xi={xi:g}", o,
                        f"1-R_xi={1-Rx:.4e} >= c1 xi^(1/d)={M.c1*xi**(1/d):.4e}; "
                        f"gap(T)={gap.max():.4e} ({100*frac:.1f}% of limit); "
                        f"any HUS const must exceed {(1-Rx)/xi:.1f}")
    REPORT["order_barrier"] = tab
    return ok


# ==========================================================================
# V5  Theorem 3 / Corollary 2  trapping; fixed class D={1} for odd delta
# ==========================================================================
def v5():
    banner("V5  Theorem 3 / Corollary 2   trapping; fixed class D={1} for odd delta")
    ok = True
    tab = []
    for (b, g, d) in [(0.5, 1, 3), (1, 2, 3), (0.8, 0.5, 3), (0.5, 1, 5)]:
        M = Model(b, g, d)
        for xi in [1e-2, 1e-4]:
            if xi >= min(M.Fmax, M.xi2):
                continue
            Rx, Hx = M.R_xi(xi), M.H_xi(xi)
            band = Hx - Rx
            bound = (M.c2 + M.c4) * xi ** (1 / d)
            worst = 0.0
            worst_sin = 0.0          # Example 2 quotes this one separately
            for R0 in [Rx, 0.5 * (Rx + Hx), 1.0, Hx]:
                for qname, q in [("sin", lambda t: xi * np.sin(3 * t)),
                                 ("cos3", lambda t: xi * np.cos(11 * t) ** 3),
                                 ("minus", lambda t: -xi),
                                 ("plus", lambda t: xi)]:
                    T = T_LONG
                    R = M.flow(R0, T)
                    B = M.flow(R0, T, q=q)
                    tg = np.linspace(0, T, NGRID)
                    yb, yr = B.sol(tg)[0], R.sol(tg)[0]
                    dev = np.abs(yb - yr).max()
                    worst = max(worst, dev)
                    if qname == "sin":
                        worst_sin = max(worst_sin, dev)
                    # trapping itself
                    ok &= check(f"trap d={d} xi={xi:g} R0={R0:.4f}",
                                (yb.min() >= Rx - 1e-9) and (yb.max() <= Hx + 1e-9), "")
            o = worst <= band + 1e-9 <= bound + 1e-9
            tab.append(dict(beta=b, gamma=g, delta=d, xi=xi, band=band,
                            max_on_T_LONG=worst,
                            max_on_T_LONG_sinusoidal=worst_sin,
                            T_LONG=T_LONG, bound=bound))
            ok &= check(f"|B-R| <= H_xi-R_xi  (d={d}, xi={xi:g})", o,
                        f"worst={worst:.3e} band={band:.3e} (c2+c4)xi^(1/d)={bound:.3e}")
    # ---- Corollary 2: fixed class D = {1}, fixed error set, odd delta ----
    fixed = []
    for (b, g, d) in [(0.5, 1, 3), (1, 2, 3), (0.5, 1, 5)]:
        M = Model(b, g, d)
        for xi in [1e-2, 1e-4, 1e-6]:
            if xi > min(M.Fmax, M.xi2):
                continue
            Rx, Hx = M.R_xi(xi), M.H_xi(xi)
            bound = max(1 - Rx, Hx - 1)
            cbound = max(M.c2, M.c4) * xi ** (1 / d)
            worst = 0.0
            for q in [lambda t: xi, lambda t: -xi,
                      lambda t: xi * np.sin(3 * t),
                      lambda t: xi * np.cos(7 * t) ** 3]:
                B = M.flow(1.0, T_LONG, q=q)
                tg = np.linspace(0, T_LONG, NGRID)
                worst = max(worst, np.abs(B.sol(tg)[0] - 1.0).max())
            fixed.append(dict(beta=b, gamma=g, delta=d, xi=xi,
                              max_on_T_LONG=worst, T_LONG=T_LONG,
                              exact_sup=bound, cbound=cbound))
            ok &= check(f"Corollary 2  D={{1}}  d={d} xi={xi:g}",
                        worst <= bound + 1e-9 <= cbound + 1e-9,
                        f"max|B-1|={worst:.4e} <= max(1-R_xi,H_xi-1)={bound:.4e} "
                        f"<= max(c2,c4)xi^(1/d)={cbound:.4e}")
    REPORT["fixed_class"] = fixed

    # ---- Theorem 3(b), even delta: one-sided bound ----
    for (b, g, d) in [(0.5, 1, 2), (0.5, 2, 2), (0.3, 1.5, 4)]:
        M = Model(b, g, d)
        for xi in [1e-2, 1e-4]:
            Rx = M.R_xi(xi)
            for R0 in [Rx, 0.5 * (Rx + 1), 1.0]:
                T = T_LONG
                R = M.flow(R0, T)
                L = M.flow(R0, T, q=lambda t: -xi)
                tg = np.linspace(0, T, NGRID)
                w = R.sol(tg)[0] - L.sol(tg)[0]
                ok &= check(f"Thm 3(b) even d={d} xi={xi:g} R0={R0:.4f}",
                            (w.max() <= (1 - Rx) + 1e-9)
                            and (L.sol(tg)[0].min() >= Rx - 1e-9),
                            f"max(R-L)={w.max():.3e} <= 1-R_xi={1-Rx:.3e}")
                # q <= 0 (e.g. q = -xi|sin|) really does give 0 <= R-B
                Bn = M.flow(R0, T, q=lambda t: -xi * abs(np.sin(4 * t)))
                yb, yr = Bn.sol(tg)[0], R.sol(tg)[0]
                ok &= check(f"  q<=0 gives 0<=R-B  (d={d} xi={xi:g} R0={R0:.4f})",
                            np.all(yr - yb >= -1e-12)
                            and np.all(yr - yb <= (1 - Rx) + 1e-9))
    REPORT["trapping"] = tab
    return ok


# ==========================================================================
# V5b  Theorem 2  even delta: q = +xi destroys every positive Ulam order
# ==========================================================================
def v5b():
    banner("V5b  Theorem 2   even delta, q = +xi : B blows up, sup|B-R| = infinity")
    print("  Theorems 3(b), 4 and 7 for even delta: for q=+xi the difference R-B")
    print("  becomes negative, and only the positive part (R-B)_+ is bounded.")
    ok = True
    tab = []
    for (b, g, d) in [(0.5, 1, 2), (0.5, 2, 2), (0.3, 1.5, 4)]:
        M = Model(b, g, d)
        for xi in [1e-2, 1e-4]:
            Rx = M.R_xi(xi)
            for R0 in [Rx, 0.5 * (Rx + 1.0), 1.0]:
                # exact blow-up time of B = H by quadrature (Proposition 2)
                TB = quad(lambda z: 1.0 / (float(M.f(z)) + xi), R0, np.inf,
                          limit=600)[0]

                sol = solve_ivp(lambda t, y: [float(M.f(y[0])) + xi],
                                [0.0, TB], [R0], method="DOP853",
                                rtol=1e-12, atol=1e-14, dense_output=True)
                t_end = float(sol.t[-1])
                y_end = float(sol.y[0, -1])
                # analytic tail: the time still needed to reach +infinity
                # from the computed state is a tiny fraction of T_B
                tail, tail_err = tail_to_infinity(M, y_end, xi)
                # elementary bracket: on u in [0,1/Y] the transformed integrand
                # u^{p-2}/((1-u^g)^d + xi u^p) lies between
                #   u^{p-2}/(1 + xi Y^{-p})   and   u^{p-2}/(1 - Y^{-g})^d ,
                # and int_0^{1/Y} u^{p-2} du = Y^{1-p}/(p-1) =: tail_asym.
                tail_asym = y_end ** (1.0 - M.p) / (M.p - 1.0)
                tail_lo = tail_asym / (1.0 + xi * y_end ** (-M.p))
                tail_hi = tail_asym / (1.0 - y_end ** (-M.gamma)) ** M.delta
                R = M.flow(R0, t_end)
                tg = np.linspace(0.0, t_end, 20001)
                diff = R.sol(tg)[0] - sol.sol(tg)[0]          # R - B
                sep = y_end - float(R.sol(t_end)[0])          # B - R at t_end
                tab.append(dict(beta=b, gamma=g, delta=d, xi=xi, R0=R0,
                                T_blowup=TB, t_end=t_end, B_end=y_end,
                                tail_time_to_infinity=tail,
                                tail_asymptotic=tail_asym,
                                tail_lower_bound=tail_lo,
                                tail_upper_bound=tail_hi,
                                tail_quad_abserr=tail_err,
                                max_B_minus_R=sep,
                                min_R_minus_B=float(diff.min())))
                ok &= check(f"even d={d} xi={xi:g} R0={R0:.4f}",
                            (y_end > 50.0) and (diff.min() < -1e-9)
                            and (tail < 1e-6 * TB),
                            f"T_B={TB:.4f}; B({t_end:.4f})={y_end:.3e} while R<=1; "
                            f"B-R={sep:.3e}; remaining time to infinity "
                            f"={tail:.6e} (so sup|B-R|=infinity and '0<=R-B' fails)")
                # scale-sensitive validation of the tail itself
                ok &= check(f"  tail bracketed by elementary bounds  "
                            f"(d={d} xi={xi:g})",
                            (tail_lo * (1 - 1e-12) <= tail
                             <= tail_hi * (1 + 1e-12))
                            and tail_err <= 1e-8 * tail,
                            f"tail={tail:.10e} in [{tail_lo:.10e},{tail_hi:.10e}]; "
                            f"leading term Y^(1-p)/(p-1)={tail_asym:.10e}; "
                            f"quad err={tail_err:.1e}")
                # the one-sided bound of Theorem 3(b)
                L = M.flow(R0, t_end, q=lambda t: -xi)
                pos = np.maximum(diff, 0.0)
                ok &= check(f"  (R-B)_+ <= R-L <= 1-R_xi  (d={d} xi={xi:g})",
                            np.all(pos <= (R.sol(tg)[0] - L.sol(tg)[0]) + 1e-12)
                            and np.all(pos <= (1 - Rx) + 1e-9))
    # Example 3 uses the fixed, solver-independent truncation point Y = 1e8
    # (the last accepted solver state y_end above varies between SciPy builds).
    M = Model(0.5, 1, 2)
    xi, Y = 1e-2, 1.0e8
    tailY, tailY_err = tail_to_infinity(M, Y, xi)
    lead = Y ** (1.0 - M.p) / (M.p - 1.0)                # (2/3) 1e-12
    loY = lead / (1.0 + xi * Y ** (-M.p))
    hiY = lead / (1.0 - Y ** (-M.gamma)) ** M.delta
    REPORT["example3_fixed_Y_tail"] = dict(
        beta=0.5, gamma=1, delta=2, xi=xi, Y=Y, tail=tailY,
        tail_quad_abserr=tailY_err, leading_term=lead, lower_bound=loY,
        upper_bound=hiY, upper_over_leading=hiY / lead)
    ok &= check("Example 3 fixed Y=1e8 tail (beta=1/2, gamma=1, delta=2)",
                abs(lead - (2.0 / 3.0) * 1e-12) <= 1e-24
                and abs(hiY / lead - (1.0 - 1e-8) ** -2) <= 1e-14
                and loY * (1 - 1e-12) <= tailY <= hiY * (1 + 1e-12),
                f"leading term={lead:.10e}; tail={tailY:.10e} in "
                f"[{loY:.10e},{hiY:.10e}]; upper/leading={hiY/lead:.12f}")
    # Remark 2: when p <= 1 there is no finite-time blow-up, yet the
    # obstruction survives because H still escapes, in infinite time.
    slow = []
    for (b, g, d) in [(0.1, 0.1, 2), (0.2, 0.3, 2)]:
        M = Model(b, g, d)
        assert M.p <= 1.0, "this sub-block is for p <= 1"
        xi = 1e-2
        R0 = 0.9
        T = 1.0e4
        H = M.flow(R0, T, q=lambda t: xi)
        R = M.flow(R0, T)
        yH, yR = float(H.sol(T)[0]), float(R.sol(T)[0])
        # T_H is infinite: the defining integral diverges since f(s) ~ s^p, p<=1
        far = quad(lambda z: 1.0 / (float(M.f(z)) + xi), 1e6, 1e9, limit=600)[0]
        slow.append(dict(beta=b, gamma=g, delta=d, p=M.p, xi=xi, T=T,
                         H_at_T=yH, R_at_T=yR, linear_floor=R0 + xi * T,
                         tail_1e6_to_1e9=far))
        ok &= check(f"p={M.p:.2f}<=1: H escapes without finite-time blow-up "
                    f"(b={b}, g={g}, d={d})",
                    (yH >= R0 + xi * T - 1e-6) and (yR <= 1.0 + 1e-9)
                    and (far > 1.0),
                    f"H({T:.0e})={yH:.4e} >= R0+xi*T={R0+xi*T:.4e}; "
                    f"R({T:.0e})={yR:.6f}<=1; the blow-up integral over "
                    f"[1e6,1e9] alone is {far:.3e}, so T_H is not finite")
    REPORT["p_le_1_escape"] = slow
    REPORT["even_delta_impossibility"] = tab
    return ok


# ==========================================================================
# V6  Theorem 4  monotone gap  (R0 > x_*, xi < f(x_*))
# ==========================================================================
def v6():
    banner("V6  Theorem 4   R-L nondecreasing and bounded by 1-R_xi (one-sided)")
    ok = True
    tab = []
    for (b, g, d) in [(0.5, 1, 2), (0.5, 1, 3), (0.5, 2, 2), (1, 1, 2), (0.3, 1.5, 4)]:
        M = Model(b, g, d)
        fxs = float(M.f(M.xstar)) if M.xstar > 0 else M.Fmax
        for R0 in [min(M.xstar + 0.02, 0.99), 0.5 * (M.xstar + 1.0), 0.95]:
            for xi in [1e-2, 1e-4]:
                if xi >= fxs or R0 <= M.xstar:
                    continue
                Rx = M.R_xi(xi)
                T = 2.0 * T_LONG
                R = M.flow(R0, T)
                L = M.flow(R0, T, q=lambda t: -xi)
                tg = np.linspace(0, T, NGRID)
                w = R.sol(tg)[0] - L.sol(tg)[0]
                mono = bool(np.all(np.diff(w) >= -1e-11))
                o = mono and (w.max() <= (1 - Rx) + 1e-9) and (w.max() <= M.c2 * xi ** (1 / d) + 1e-9)
                tab.append(dict(beta=b, gamma=g, delta=d, R0=R0, xi=xi,
                                xstar=M.xstar, max_gap=w.max(), one_minus_Rxi=1 - Rx,
                                c2xi=M.c2 * xi ** (1 / d), monotone=mono))
                ok &= check(f"d={d} R0={R0:.3f} xi={xi:g}", o,
                            f"max(R-L)={w.max():.6f} <= 1-R_xi={1-Rx:.6f} <= c2 xi^(1/d)="
                            f"{M.c2*xi**(1/d):.6f}, monotone={mono}")
    # Example 6: the upper gap H-R is NOT monotone for odd delta >= 3 and can
    # exceed H_xi - 1, though it was never observed to exceed H_xi - R_xi.
    upper = []
    for (b, g, d, xi, R0) in [(0.5, 1, 3, 1e-2, 0.384), (0.5, 1, 3, 1e-4, 0.9),
                              (1, 2, 3, 1e-2, 0.7), (0.5, 1, 5, 1e-2, 0.5)]:
        M = Model(b, g, d)
        if xi > min(M.Fmax, M.xi2):
            continue
        Rx, Hx = M.R_xi(xi), M.H_xi(xi)
        T = 4.0 * T_LONG
        R = M.flow(R0, T)
        H = M.flow(R0, T, q=lambda t: xi)
        tg = np.linspace(0, T, NGRID)
        w = H.sol(tg)[0] - R.sol(tg)[0]
        i = int(np.argmax(w))
        upper.append(dict(beta=b, gamma=g, delta=d, xi=xi, R0=R0, T=T,
                          max_on_T=float(w.max()), t_at_max=float(tg[i]),
                          H_xi_minus_1=Hx - 1.0, band=Hx - Rx,
                          exceeds_H_minus_1=bool(w.max() > Hx - 1.0)))
        ok &= check(f"upper gap  d={d} xi={xi:g} R0={R0}",
                    w.max() <= (Hx - Rx) + 1e-9,
                    f"max_[0,{T:.0f}](H-R)={w.max():.6f} at t={tg[i]:.4f}; "
                    f"H_xi-1={Hx-1:.6f}; H_xi-R_xi={Hx-Rx:.6f}; "
                    f"exceeds H_xi-1: {w.max() > Hx - 1.0}")
    REPORT["upper_gap"] = upper

    # the bound is one-sided: q = +xi gives R-B < 0
    M = Model(0.5, 1, 2)
    R0, xi = 0.763, 1e-4
    R = M.flow(R0, 5.0)
    Bp = M.flow(R0, 5.0, q=lambda t: xi)
    tg = np.linspace(0, 5.0, 5001)
    d_ = R.sol(tg)[0] - Bp.sol(tg)[0]
    ok &= check("one-sidedness: q=+xi gives R-B < 0", d_.min() < -1e-9,
                f"min(R-B)={d_.min():+.3e}; the bound must be stated for (R-B)_+")
    REPORT["monotone_gap"] = tab
    return ok


# ==========================================================================
# V7  Theorem 5  finite-horizon linear estimate + worked example
# ==========================================================================
def finite_horizon_data(M, R0, Rmax, xi):
    Phi = ((M.beta + M.delta * M.gamma) * Rmax ** (M.beta - 1.0)
           * (1.0 - Rmax ** M.gamma) ** (M.delta - 1.0)
           * (R0 ** M.gamma - M.rho ** M.gamma))
    tau_star = (Rmax - R0) / (M.Fmax + xi)
    tau_max = quad(lambda s: 1.0 / (float(M.f(s)) + xi), R0, Rmax,
                   epsabs=1e-13, epsrel=1e-13, limit=400)[0]
    return Phi, tau_star, tau_max


def v7():
    banner("V7  Theorem 5   finite-horizon estimate  |B-R| <= (xi/Phi)(1-e^{-Phi t})")
    ok = True
    M = Model(0.5, 1, 2)
    R0, Rmax, xi = 0.3, 0.6, 0.05
    Phi, ts, tm = finite_horizon_data(M, R0, Rmax, xi)
    E = lambda t: (xi / Phi) * (1.0 - np.exp(-Phi * np.asarray(t, float)))
    Rx = M.R_xi(xi)
    cap = quad(lambda s: 1.0 / (float(M.f(s)) + xi), R0, Rx, limit=400)[0]

    print(f"  rho={M.rho:.16f}  Fmax={M.Fmax:.16f}  x*={M.xstar:.16f}")
    print(f"  f(Rmax)={float(M.f(Rmax)):.16f}   xi<f(Rmax): {xi < float(M.f(Rmax))}")
    print(f"  tau*={ts:.16f}  tau_max={tm:.16f}  Phi={Phi:.16f}  U=1/Phi={1/Phi:.16f}")
    print(f"  xi/Phi={xi/Phi:.16f}  E(tau*)={float(E(ts)):.16f}")
    print(f"  R_xi={Rx:.16f}   horizon cap sup_Rmax tau_max = {cap:.16f}")

    T = tm * 1.05
    R = M.flow(R0, T)
    L = M.flow(R0, T, q=lambda t: -xi)
    H = M.flow(R0, T, q=lambda t: xi)
    B = M.flow(R0, T, q=lambda t: xi * np.sin(5 * t))

    ok &= check("H(tau_max) = Rmax", abs(float(H.sol(tm)[0]) - Rmax) < 1e-10,
                f"|H(tau_max)-Rmax|={abs(float(H.sol(tm)[0])-Rmax):.2e}")

    tg = np.linspace(0, ts, 20001)
    r, l, h, bb = R.sol(tg)[0], L.sol(tg)[0], H.sol(tg)[0], B.sol(tg)[0]
    ok &= check("ordering L<=B<=H", np.all(l <= bb + 1e-12) and np.all(bb <= h + 1e-12))
    ok &= check("confinement rho<=X<Rmax",
                min(l.min(), r.min(), bb.min(), h.min()) >= M.rho and h.max() <= Rmax + 1e-12)
    ok &= check("envelope R-L <= E", np.all(r - l <= E(tg) + 1e-12))
    ok &= check("envelope H-R <= E", np.all(h - r <= E(tg) + 1e-12))
    ok &= check("envelope |Bosc-R| <= E", np.all(np.abs(bb - r) <= E(tg) + 1e-12))

    rows = []
    for t in [0.0, 0.2, 0.4, 0.6, 0.8, ts]:
        rr, ll, hh, b2 = (float(s.sol(t)[0]) for s in (R, L, H, B))
        rows.append(dict(t=t, R=rr, L=ll, H=hh, B=b2, RmL=rr - ll, HmR=hh - rr,
                         absB=abs(b2 - rr), E=float(E(t))))
    i = int(np.argmax(np.abs(bb - r)))
    REPORT["finite_horizon"] = dict(
        beta=M.beta, gamma=M.gamma, delta=M.delta, R0=R0, Rmax=Rmax, xi=xi,
        rho=M.rho, Fmax=M.Fmax, xstar=M.xstar, f_Rmax=float(M.f(Rmax)),
        tau_star=ts, tau_max=tm, Phi=Phi, U=1 / Phi, xi_over_Phi=xi / Phi,
        E_tau_star=float(E(ts)), R_xi=Rx, horizon_cap=cap,
        H_at_tau_max=float(H.sol(tm)[0]),
        max_RmL=float((r - l).max()), max_HmR=float((h - r).max()),
        max_absB=float(np.abs(bb - r).max()), t_at_max_absB=float(tg[i]),
        E_at_max_absB=float(E(tg[i])), table=rows)

    # LaTeX table (a complete tabular, so that it can be \input at top level)
    with open(RES / "table_finite_horizon.tex", "w") as fh:
        fh.write("% auto-generated by verify.py -- do not edit\n")
        fh.write("\\begin{tabular}{ccccccccc}\n\\toprule\n")
        fh.write("$t$ & $\\mathcal{R}(t)$ & $\\mathcal{L}(t)$ & $\\mathcal{H}(t)$ & "
                 "$\\mathcal{B}_{\\mathrm{osc}}(t)$ & $\\mathcal{R}-\\mathcal{L}$ & "
                 "$\\mathcal{H}-\\mathcal{R}$ & $|\\mathcal{B}_{\\mathrm{osc}}-\\mathcal{R}|$ & "
                 "$E(t)$\\\\\n\\midrule\n")
        for row in rows:
            lab = (r"$t^\ast\approx%.5f$" % ts if abs(row["t"] - ts) < 1e-12
                   else "$%.1f$" % row["t"])
            fh.write(f"{lab} & ${row['R']:.5f}$ & ${row['L']:.5f}$ & ${row['H']:.5f}$ & "
                     f"${row['B']:.5f}$ & ${row['RmL']:.5f}$ & ${row['HmR']:.5f}$ & "
                     f"${row['absB']:.5f}$ & ${row['E']:.5f}$\\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    return ok


# ==========================================================================
# V8  blow-up (delta even)
# ==========================================================================
def v8():
    banner("V8  Proposition 2   finite-time blow-up of H for delta even")
    ok = True
    M = Model(0.5, 1, 2)
    R0, xi = 0.3, 0.05
    Texact = quad(lambda s: 1.0 / (float(M.f(s)) + xi), R0, np.inf, limit=600)[0]
    a_grid = np.linspace(1.001, 40, 40000)
    ub = [(max(a - R0, 0.0) / xi + a ** (1 - M.p) / ((1 - a ** (-M.gamma)) ** 2 * (M.p - 1)))
          for a in a_grid]
    ub_best = float(np.min(ub)); a_best = float(a_grid[int(np.argmin(ub))])
    ub2 = (2 - R0) / xi + 2 ** (-(M.p - 1)) / ((1 - 2 ** (-M.gamma)) ** 2 * (M.p - 1))
    # Proposition 2 lower bound, from  f(s) <= F_max + s^p  for all s >= 0
    lb = quad(lambda s: 1.0 / (M.Fmax + s ** M.p + xi), R0, np.inf, limit=600)[0]
    # sanity: the integrand really does dominate f on a grid
    _g = np.linspace(1e-6, 60.0, 200001)
    dom = bool(np.all(M.f(_g) <= M.Fmax + _g ** M.p + 1e-12))
    # numerical blow-up: integrate until it escapes
    sol = solve_ivp(lambda t, y: [float(M.f(y[0])) + xi], [0, Texact * 0.999], [R0],
                    method="DOP853", rtol=1e-12, atol=1e-14)
    print(f"  T_H (exact quadrature) = {Texact:.10f}")
    print(f"  upper bound (a=2)      = {ub2:.10f}")
    print(f"  upper bound (inf over a) = {ub_best:.10f}  at a = {a_best:.4f}")
    print(f"  lower bound            = {lb:.10f}")
    print(f"  H(0.999 T_H)           = {float(sol.y[0,-1]):.6f}")
    ok &= check("f(s) <= F_max + s^p  (integrand of the lower bound)", dom)
    ok &= check("lb <= T_H <= ub", lb <= Texact <= min(ub2, ub_best) + 1e-12)
    ok &= check("solution large near T_H", float(sol.y[0, -1]) > 10.0)
    REPORT["blowup"] = dict(T_exact=Texact, ub_a2=ub2, ub_best=ub_best, a_best=a_best, lb=lb)
    return ok


# ==========================================================================
# V9  measured stability exponent
# ==========================================================================
def v9():
    banner("V9  measured exponent of  sup_t (R-L)  in xi  (should be 1/delta)")
    ok = True
    tab = {}
    xis = np.logspace(-2, -8, 13)
    for d in [1, 2, 3, 4]:
        M = Model(0.5, 1.0, d)
        vals = []
        for xi in xis:
            Rx = M.R_xi(xi)
            vals.append(1 - Rx)             # = sup_t (R - L), attained as t -> infinity
        vals = np.array(vals)
        slope = np.polyfit(np.log(xis), np.log(vals), 1)[0]
        ratio = vals / xis ** (1 / d)
        o = abs(slope - 1.0 / d) < 5e-3 and np.all(ratio >= M.c1 - 1e-12) and np.all(ratio <= M.c2 + 1e-12)
        tab[str(d)] = dict(slope=float(slope), target=1.0 / d,
                           ratio_min=float(ratio.min()), ratio_max=float(ratio.max()),
                           c1=M.c1, c2=M.c2,
                           xis=list(map(float, xis)), gaps=list(map(float, vals)))
        ok &= check(f"delta={d}", o,
                    f"fitted slope={slope:.6f} (target {1/d:.6f}); "
                    f"ratio in [{ratio.min():.4f},{ratio.max():.4f}] subset [c1,c2]=[{M.c1:.4f},{M.c2:.4f}]")
    REPORT["exponent"] = tab

    with open(RES / "table_exponent.tex", "w") as fh:
        fh.write("% auto-generated by verify.py -- do not edit\n")
        fh.write("\\begin{tabular}{ccccc}\n\\toprule\n")
        fh.write("$\\xi$ & $R_\\xi$ & $1-R_\\xi$ & $(1-R_\\xi)/\\xi^{1/2}$ & "
                 "$K\\geq(1-R_\\xi)/\\xi$\\\\\n\\midrule\n")
        M2 = Model(0.5, 1.0, 2)
        for xi in [1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8]:
            Rx = M2.R_xi(xi)
            fh.write(f"$10^{{{int(round(np.log10(xi)))}}}$ & ${Rx:.10f}$ & "
                     f"${sci(1-Rx)}$ & ${(1-Rx)/np.sqrt(xi):.5f}$ & "
                     f"${sci((1-Rx)/xi,3)}$\\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    return ok


# ==========================================================================
# V10 figures
# ==========================================================================
def v10():
    banner("V10  figures")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator

    # ---- global style: pure white background everywhere (figure, axes,
    # legend, saved file; no transparency), 600 dpi raster copies, Type 42 fonts.
    # Regions with a meaning are marked by boundary lines or hatching on white,
    # never by a coloured fill.
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 600,
        "figure.facecolor": "white", "figure.edgecolor": "white",
        "savefig.facecolor": "white", "savefig.edgecolor": "white",
        "savefig.transparent": False,
        "axes.facecolor": "white", "legend.facecolor": "white",
        "savefig.bbox": "tight", "hatch.linewidth": 0.6,
        "font.size": 10.5, "axes.labelsize": 11, "axes.titlesize": 11.5,
        "legend.fontsize": 9, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.grid": True, "grid.alpha": 0.35, "grid.linestyle": ":",
        "grid.linewidth": 0.7, "grid.color": "#9aa3ad",
        "axes.edgecolor": "#5b6470", "axes.linewidth": 0.9,
        "axes.axisbelow": True, "legend.framealpha": 0.94,
        "legend.edgecolor": "#c3c9d1", "lines.solid_capstyle": "round",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    # colour-blind-safe palette on white
    BLUE, ORANGE, TEAL = "#1f6fb4", "#e07b28", "#0f9b8e"
    CRIM, PURPLE, GREY = "#c62839", "#7048a8", "#5b6470"
    DCOL = {1: BLUE, 2: ORANGE, 3: TEAL, 4: CRIM, 5: PURPLE}

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=600, facecolor="white",
                        edgecolor="white", transparent=False)
        plt.close(fig)
        # store the raster copy as opaque RGB (no alpha channel at all)
        from PIL import Image
        with Image.open(FIG / f"{name}.png") as im:
            im.convert("RGB").save(FIG / f"{name}.png", dpi=(600, 600))

    def finish(ax):
        ax.set_facecolor("white")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # ======================================================================
    # Figure 1  --  the drift, and the multiplicity of its zero at x = 1
    # ======================================================================
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.6, 3.9),
                                   gridspec_kw={"width_ratios": [1.32, 1]})

    x = np.linspace(0, 1.34, 3000)
    for d in (1, 2, 3, 4):
        M = Model(0.5, 1.0, d)
        y = x ** M.beta * (1 - x ** M.gamma) ** d
        axL.plot(x, y, color=DCOL[d], lw=2.0, label=rf"$\delta={d}$", zorder=3)
        axL.plot([M.rho], [M.Fmax], "o", ms=5.5, mfc="white",
                 mec=DCOL[d], mew=1.6, zorder=5)
    axL.axhline(0, color=GREY, lw=1.0, zorder=2)
    axL.axvline(1, color=GREY, lw=1.0, ls="--", zorder=2)
    axL.fill_between([1, 1.34], -0.42, 0.72, facecolor="white",
                     edgecolor="#eeb4bb", hatch="/", lw=0, zorder=0)
    axL.text(1.165, 0.60, "above capacity", ha="center", fontsize=9, color=CRIM,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    axL.text(1.165, 0.52, r"$\delta$ even: $f>0$", ha="center", fontsize=8.5, color=CRIM,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    axL.text(1.165, 0.45, r"$\delta$ odd: $f<0$", ha="center", fontsize=8.5, color=CRIM,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    axL.annotate(r"$(\rho,F_{\max})$", xy=(0.20, 0.2862), xytext=(0.30, 0.60),
                 fontsize=9.5, color="#2d3540",
                 arrowprops=dict(arrowstyle="->", color=GREY, lw=1.0,
                                 connectionstyle="arc3,rad=-0.25"))
    axL.set_xlim(0, 1.34); axL.set_ylim(-0.42, 0.72)
    axL.set_xlabel("$x$")
    axL.set_ylabel(r"$f(x)=x^{\beta}(1-x^{\gamma})^{\delta}$")
    axL.set_title(r"(a) drift, $\beta=1/2$, $\gamma=1$")
    axL.legend(loc="lower left", ncol=2)
    finish(axL)

    eps = np.logspace(-6, -0.7, 400)          # eps = 1 - x
    for d in (1, 2, 3, 4):
        M = Model(0.5, 1.0, d)
        axR.loglog(eps, np.abs(M.f(1 - eps)), color=DCOL[d], lw=2.0,
                   label=rf"$\delta={d}$", zorder=3)
    axR.loglog(eps, eps, color=GREY, lw=0.9, ls="--", zorder=2)
    axR.loglog(eps, eps ** 4, color=GREY, lw=0.9, ls="--", zorder=2)
    axR.text(3e-6, 1.1e-5, r"slope $1$", fontsize=8.5, color=GREY, rotation=20)
    axR.text(1.1e-2, 1.4e-9, r"slope $4$", fontsize=8.5, color=GREY, rotation=48)
    axR.set_xlabel(r"$1-x$")
    axR.set_ylabel(r"$|f(x)|$")
    axR.set_title(r"(b) $x=1$ is a zero of multiplicity $\delta$")
    axR.legend(loc="lower right")
    axR.xaxis.set_major_locator(LogLocator(numticks=7))
    axR.yaxis.set_major_locator(LogLocator(numticks=7))
    finish(axR)

    fig.tight_layout()
    save(fig, "drift")

    # ======================================================================
    # Figure 2  --  how the perturbation displaces the equilibria
    # ======================================================================
    M3 = Model(0.5, 1.0, 3)
    xi = 0.02
    Rx, Hx = M3.R_xi(xi), M3.H_xi(xi)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.6, 3.9),
                                   gridspec_kw={"width_ratios": [1.25, 1]})

    xx = np.linspace(0.45, 1.32, 3000)
    ff = M3.f(xx)
    for yv in (-xi, xi):                   # band |drift| <= xi: boundary lines
        axA.axhline(yv, color=ORANGE, lw=0.9, ls=":", zorder=1)
    axA.plot(xx, ff, color=BLUE, lw=2.2, label=r"$f$", zorder=4)
    axA.plot(xx, ff - xi, color=TEAL, lw=1.5, ls="--",
             label=r"$f-\xi$  (drift of $\mathcal{L}$)", zorder=3)
    axA.plot(xx, ff + xi, color=CRIM, lw=1.5, ls="-.",
             label=r"$f+\xi$  (drift of $\mathcal{H}$)", zorder=3)
    axA.axhline(0, color=GREY, lw=1.0, zorder=2)
    for xv in (Rx, Hx):                    # trapping band J_xi: boundary lines
        axA.axvline(xv, color=PURPLE, lw=1.0, ls=":", zorder=1)
    for xv, cc in ((Rx, TEAL), (1.0, BLUE), (Hx, CRIM)):
        axA.plot([xv], [0], "o", ms=6, mfc="white", mec=cc, mew=1.8, zorder=6)
    axA.annotate("", xy=(Rx, -0.052), xytext=(1.0, -0.052),
                 arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.3))
    axA.text((Rx + 1) / 2, -0.068, r"$1-R_{\xi}$", ha="center",
             fontsize=9.5, color=TEAL)
    axA.annotate("", xy=(1.0, 0.060), xytext=(Hx, 0.060),
                 arrowprops=dict(arrowstyle="<->", color=CRIM, lw=1.3))
    axA.text((1 + Hx) / 2, 0.070, r"$H_{\xi}-1$", ha="center",
             fontsize=9.5, color=CRIM)
    axA.text((Rx + Hx) / 2, -0.115, r"trapping band $J_{\xi}$",
             ha="center", fontsize=9, color=PURPLE)
    axA.set_xlim(0.45, 1.32); axA.set_ylim(-0.13, 0.13)
    axA.set_xlabel("$x$"); axA.set_ylabel("drift")
    axA.set_title(rf"(a) $\delta=3$, $\xi={xi}$: roots of $f\mp\xi$")
    axA.legend(loc="lower left")
    finish(axA)

    xis = np.logspace(-8, -1.2, 90)
    for d, mk in zip((2, 3), ("s", "^")):
        Md = Model(0.5, 1.0, d)
        gap = np.array([1 - Md.R_xi(t) for t in xis if t < Md.Fmax])
        tt = np.array([t for t in xis if t < Md.Fmax])
        for cc in (Md.c1, Md.c2):          # band [c1, c2] xi^(1/d): boundaries
            axB.loglog(tt, cc * tt ** (1 / d), color=DCOL[d], lw=0.9,
                       alpha=0.85, zorder=2)
        axB.loglog(tt, gap, color=DCOL[d], lw=1.9, zorder=3,
                   label=rf"$1-R_{{\xi}}$, $\delta={d}$")
        if d == 3:
            Hgap = np.array([Md.H_xi(t) - 1 for t in tt if t <= Md.xi2])
            th = np.array([t for t in tt if t <= Md.xi2])
            axB.loglog(th, Hgap, color=PURPLE, lw=1.6, ls="--", zorder=3,
                       label=r"$H_{\xi}-1$, $\delta=3$")
    axB.set_xlabel(r"$\xi$"); axB.set_ylabel("displacement")
    axB.set_title(r"(b) displacement law; bands $[c_{1}\xi^{1/\delta},c_{2}\xi^{1/\delta}]$")
    axB.legend(loc="upper left")
    finish(axB)

    fig.tight_layout()
    save(fig, "equilibria")

    # ======================================================================
    # Figure 3  --  the exponent 1/delta, log-log, with local slopes
    # ======================================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    xis = np.logspace(-8, -1, 70)
    for d, mk in zip((1, 2, 3, 4), ("o", "s", "^", "D")):
        M = Model(0.5, 1.0, d)
        tt = np.array([t for t in xis if t < M.Fmax])
        gap = np.array([1 - M.R_xi(t) for t in tt])
        ax.loglog(tt, gap, mk, ms=4.2, color=DCOL[d], mfc="white", mew=1.2,
                  zorder=4, label=rf"$\delta={d}$")
        ax.loglog(tt, M.c1 * tt ** (1 / d), color=DCOL[d], lw=0.9, alpha=0.85,
                  zorder=2)
        ax.loglog(tt, M.c2 * tt ** (1 / d), color=DCOL[d], lw=0.9, alpha=0.85,
                  zorder=2)
    ax.set_xlabel(r"perturbation size $\xi$")
    ax.set_ylabel(r"$\sup_{t\geq 0}\,(\mathcal{R}-\mathcal{L})=1-R_{\xi}$")
    ax.set_title(r"displacement $\asymp\xi^{1/\delta}$ inside the bands of Lemma 4")
    ax.legend(loc="upper left", ncol=2, title=r"$\beta=1/2$, $\gamma=1$")
    finish(ax)

    axi = fig.add_axes([0.185, 0.175, 0.29, 0.25])
    for d in (1, 2, 3, 4):
        M = Model(0.5, 1.0, d)
        tt = np.array([t for t in xis if t < M.Fmax])
        gap = np.array([1 - M.R_xi(t) for t in tt])
        sl = np.diff(np.log(gap)) / np.diff(np.log(tt))
        axi.semilogx(np.sqrt(tt[1:] * tt[:-1]), sl, color=DCOL[d], lw=1.5)
        axi.axhline(1 / d, color=DCOL[d], lw=0.8, ls=":")
    axi.set_ylim(0, 1.15); axi.set_title("local slope", fontsize=8.5, pad=3)
    axi.tick_params(labelsize=7.5); axi.grid(alpha=0.3)
    axi.set_facecolor("white")

    save(fig, "order")

    # ======================================================================
    # Figure 4  --  trapping band, delta = 3
    # ======================================================================
    xi3 = 1e-2
    Rx, Hx = M3.R_xi(xi3), M3.H_xi(xi3)
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    T = 60.0
    tg = np.linspace(0, T, 6000)
    ax.axhline(Rx, color=PURPLE, lw=1.2, ls=":", zorder=2)
    ax.axhline(Hx, color=PURPLE, lw=1.2, ls=":", zorder=2)
    ax.axhline(1.0, color=GREY, lw=1.0, ls="--", zorder=2)
    combos = [(Rx, lambda t: xi3 * np.sin(3 * t), BLUE, r"$R_{0}=R_{\xi}$"),
              (1.0, lambda t: xi3 * np.cos(7 * t) ** 3, ORANGE, r"$R_{0}=1$"),
              (Hx, lambda t: -xi3 * np.sin(2 * t), CRIM, r"$R_{0}=H_{\xi}$")]
    for R0, q, cc, lab in combos:
        B = M3.flow(R0, T, q=q)
        R = M3.flow(R0, T)
        ax.plot(tg, R.sol(tg)[0], color=cc, lw=2.6, alpha=0.28, zorder=3)
        ax.plot(tg, B.sol(tg)[0], color=cc, lw=1.4, zorder=4, label=lab)
    ax.plot([], [], color=GREY, lw=2.6, alpha=0.4, label=r"exact $\mathcal{R}$")
    ax.text(T * 0.985, Hx + 0.008, r"$H_{\xi}$", ha="right", color=PURPLE, fontsize=10)
    ax.text(T * 0.985, Rx - 0.028, r"$R_{\xi}$", ha="right", color=PURPLE, fontsize=10)
    ax.annotate("", xy=(4.0, Rx), xytext=(4.0, Hx),
                arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=1.2))
    ax.text(5.2, 0.945,
            rf"$H_{{\xi}}-R_{{\xi}}={Hx-Rx:.4f}$" "\n"
            rf"$\leq(c_{{2}}+c_{{4}})\xi^{{1/3}}={(M3.c2+M3.c4)*xi3**(1/3):.4f}$",
            fontsize=9, color=PURPLE, va="center")
    ax.set_facecolor("white")
    ax.set_xlim(0, T); ax.set_ylim(Rx - 0.05, Hx + 0.05)
    ax.set_xlabel("$t$"); ax.set_ylabel("state")
    ax.set_title(rf"trapping band is invariant: $\delta=3$, $\xi={xi3}$")
    ax.legend(loc="center right", ncol=1)
    finish(ax)
    fig.tight_layout()
    save(fig, "trapping")

    # ======================================================================
    # Figure 5: finite horizon, trajectories and the envelope E(t)
    # ======================================================================
    M = Model(0.5, 1, 2)
    R0, Rmax, xi = 0.3, 0.6, 0.05
    Phi, ts, tm = finite_horizon_data(M, R0, Rmax, xi)
    T = tm * 1.02
    R = M.flow(R0, T); L = M.flow(R0, T, q=lambda t: -xi)
    H = M.flow(R0, T, q=lambda t: xi)
    B = M.flow(R0, T, q=lambda t: xi * np.sin(5 * t))
    tg = np.linspace(0, ts, 4000)
    r, l, h, b = R.sol(tg)[0], L.sol(tg)[0], H.sol(tg)[0], B.sol(tg)[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.0))
    ax1.fill_between(tg, l, h, facecolor="white", edgecolor="#9fc2e2",
                     hatch="///", lw=0, zorder=1,
                     label=r"admissible cone $[\mathcal{L},\mathcal{H}]$")
    ax1.plot(tg, h, color=CRIM, lw=1.7, zorder=4, label=r"$\mathcal{H}$  ($q=+\xi$)")
    ax1.plot(tg, r, color=BLUE, lw=2.3, zorder=5, label=r"$\mathcal{R}$  (exact)")
    ax1.plot(tg, l, color=TEAL, lw=1.7, zorder=4, label=r"$\mathcal{L}$  ($q=-\xi$)")
    ax1.plot(tg, b, color=ORANGE, lw=1.4, ls="--", zorder=6,
             label=r"$\mathcal{B}$  ($q=\xi\sin 5t$)")
    ax1.axhline(M.rho, color=GREY, lw=1.0, ls=":")
    ax1.axhline(Rmax, color=GREY, lw=1.0, ls=":")
    ax1.text(0.015, M.rho + 0.006, r"$\rho$", color=GREY, fontsize=10)
    ax1.text(0.015, Rmax - 0.022, r"$R_{\max}$", color=GREY, fontsize=10)
    ax1.set_xlim(0, ts); ax1.set_ylim(0.175, 0.635)
    ax1.set_xlabel("$t$"); ax1.set_ylabel("state")
    ax1.set_title(r"(a) confinement on $[0,t^{\ast}]$, $\xi=0.05$")
    ax1.legend(loc="lower right", fontsize=8.4)
    finish(ax1)

    E = (xi / Phi) * (1 - np.exp(-Phi * tg))
    ax2.plot(tg, E, color="#2d3540", lw=2.2, zorder=5,
             label=r"envelope $E(t)=\frac{\xi}{\Phi}(1-e^{-\Phi t})$")
    ax2.plot(tg, r - l, color=TEAL, lw=1.6, zorder=4, label=r"$\mathcal{R}-\mathcal{L}$")
    ax2.plot(tg, h - r, color=CRIM, lw=1.6, ls="-.", zorder=4,
             label=r"$\mathcal{H}-\mathcal{R}$")
    ax2.plot(tg, np.abs(b - r), color=ORANGE, lw=1.5, ls="--", zorder=4,
             label=r"$|\mathcal{B}-\mathcal{R}|$")
    i = int(np.argmax(np.abs(b - r)))
    ax2.plot([tg[i]], [abs(b - r)[i]], "o", ms=6, mfc="white", mec=ORANGE, mew=1.6,
             zorder=6)
    ax2.annotate(rf"$\max|\mathcal{{B}}-\mathcal{{R}}|={abs(b-r)[i]:.5f}$",
                 xy=(tg[i], abs(b - r)[i]), xytext=(tg[i] * 0.30, 0.0295),
                 fontsize=8.8, color=ORANGE,
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0,
                                 connectionstyle="arc3,rad=0.25"))
    ax2.set_xlim(0, ts); ax2.set_ylim(0, 0.046)
    ax2.set_xlabel("$t$"); ax2.set_ylabel("deviation")
    ax2.set_title(r"(b) computed deviation and the envelope $E(t)$")
    ax2.legend(loc="upper left", fontsize=8.4)
    finish(ax2)

    fig.tight_layout()
    save(fig, "trajectories")

    # ======================================================================
    # Figure 6  --  the parity dichotomy in one picture
    # ======================================================================
    fig, (axE, axO) = plt.subplots(1, 2, figsize=(9.8, 4.0), sharex=True)
    xi = 1e-2

    Me = Model(0.5, 1, 2)
    Rxe = Me.R_xi(xi)
    Te = 26.0
    tge = np.linspace(0, Te, 6000)
    Hb = solve_ivp(lambda t, y: [float(Me.f(y[0])) + xi], [0, Te], [Rxe],
                   method="DOP853", rtol=1e-11, atol=1e-13, dense_output=True)
    Re = Me.flow(Rxe, Te); Le = Me.flow(Rxe, Te, q=lambda t: -xi)
    yh = np.clip(Hb.sol(tge)[0], None, 8.0)
    axE.plot(tge, yh, color=CRIM, lw=2.2, zorder=4, label=r"$\mathcal{H}$  ($q=+\xi$)")
    axE.plot(tge, Re.sol(tge)[0], color=BLUE, lw=2.2, zorder=5,
             label=r"$\mathcal{R}$  (exact)")
    axE.plot(tge, Le.sol(tge)[0], color=TEAL, lw=1.8, zorder=4,
             label=r"$\mathcal{L}$  ($q=-\xi$)")
    axE.axhline(1.0, color=GREY, lw=1.0, ls="--")
    axE.text(1.0, 1.06, "capacity level", fontsize=8.8, color=GREY)
    axE.annotate(r"blow-up: $T_{\mathcal{H}}\approx22.57$",
                 xy=(22.0, 6.2), xytext=(9.0, 5.6), fontsize=9.5, color=CRIM,
                 arrowprops=dict(arrowstyle="->", color=CRIM, lw=1.2))
    axE.set_ylim(0.82, 8.0); axE.set_xlim(0, Te)
    axE.set_xlabel("$t$"); axE.set_ylabel("state")
    axE.set_title(r"(a) $\delta=2$ even: no positive Ulam order")
    axE.legend(loc="upper left", fontsize=8.6)
    finish(axE)

    Rxo, Hxo = M3.R_xi(xi), M3.H_xi(xi)
    tgo = np.linspace(0, Te, 6000)
    for yv in (Rxo, Hxo):                  # trapping band: boundary lines
        axO.axhline(yv, color=PURPLE, lw=1.0, ls=":", zorder=2)
    Ho = M3.flow(1.0, Te, q=lambda t: xi)
    Lo = M3.flow(1.0, Te, q=lambda t: -xi)
    Bo = M3.flow(1.0, Te, q=lambda t: xi * np.sin(4 * t))
    axO.plot(tgo, Ho.sol(tgo)[0], color=CRIM, lw=2.0, zorder=4,
             label=r"$\mathcal{H}$  ($q=+\xi$)")
    axO.plot(tgo, Bo.sol(tgo)[0], color=ORANGE, lw=1.4, ls="--", zorder=5,
             label=r"$\mathcal{B}$  ($q=\xi\sin 4t$)")
    axO.plot(tgo, Lo.sol(tgo)[0], color=TEAL, lw=2.0, zorder=4,
             label=r"$\mathcal{L}$  ($q=-\xi$)")
    axO.axhline(1.0, color=BLUE, lw=1.8, zorder=3, label=r"$\mathcal{R}\equiv1$")
    axO.set_ylim(0.70, 1.36); axO.set_xlim(0, Te)
    axO.text(Te * 0.985, Hxo + 0.014, r"$H_{\xi}$", ha="right", color=PURPLE)
    axO.text(0.5, Rxo - 0.037, r"$R_{\xi}$", ha="left", color=PURPLE)
    axO.set_xlabel("$t$"); axO.set_ylabel("state")
    axO.set_title(r"(b) $\delta=3$ odd: exact order $1/3$ on $\mathcal{D}=\{1\}$")
    axO.legend(loc="upper left", fontsize=8.6, ncol=2)
    finish(axO)

    fig.tight_layout()
    save(fig, "envelope")

    print("  wrote figures/{drift,equilibria,order,trapping,trajectories,"
          "envelope}.{pdf,png}")
    return True


# ==========================================================================
def main():
    t0 = _time.time()
    allok = True
    for fn in (v1, v2, v3, v4, v5, v5b, v6, v7, v8, v9, v10):
        allok &= bool(fn())
    banner("SUMMARY")
    print(f"  mode: {'fast' if FAST else 'full'};  elapsed {_time.time()-t0:.1f} s")
    if FAILURES:
        print("  FAILED CHECKS:")
        for f in FAILURES:
            print("   -", f)
    else:
        print("  all checks passed")
    REPORT["all_checks_passed"] = not FAILURES
    REPORT["elapsed_seconds"] = round(_time.time() - t0, 1)
    REPORT["mode"] = "fast" if FAST else "full"
    with open(RES / "verification_results.json", "w") as fh:
        json.dump(REPORT, fh, indent=2)
    try:
        _shown = (RES / "verification_results.json").relative_to(HERE)
    except ValueError:
        _shown = RES / "verification_results.json"
    print(f"  wrote {_shown}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    raise SystemExit(main())
