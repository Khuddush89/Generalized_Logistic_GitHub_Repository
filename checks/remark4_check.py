"""Numerical check of Remark 4 (two-sided bound below capacity, odd delta).
Checks (a) the supersolution inequality f(x) - f(x+d) >= xi for x in [R0, R_xi),
d = H_xi - R_xi, and (b) sup_t (H - R) <= d and sup_t (R - L) <= 1 - R_xi along
trajectories, on long time intervals, for parameter sets with x* < R0 <= 1,
0 < xi < f(x*), xi <= xi2."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def model(b, g, d):
    p = b + d*g
    f = lambda x: np.sign(x)*np.abs(x)**b*(1-np.abs(x)**g)**d if np.isscalar(x) else np.abs(x)**b*(1-np.abs(x)**g)**d
    A = p*(p-1); B = -2*b*(p-1) + d*g*(1-g); C = b*(b-1)
    if abs(A) < 1e-14: u = -C/B
    else:
        disc = np.sqrt(B*B-4*A*C); u = -2*C/(B+disc) if B > 0 else (disc-B)/(2*A)
    rho = (b/p)**(1/g)
    return p, rho, u**(1/g), (lambda x: x**b*(1-x**g)**d)

worst = 0.0; n = 0; fails = 0
cases = [(0.5,1,3), (1,2,3), (0.5,1,5), (0.8,0.5,3), (0.3,1.5,5), (0.2,0.3,3), (0.2,0.2,3), (0.1,0.3,3)]  # last two: p<1, p=1
for (b,g,d) in cases:
    p, rho, xs, f = model(b,g,d)
    fxs = f(xs); xi2 = 2**b*(2**g-1)**d
    for xi in [1e-2*fxs, 0.3*fxs, 0.9*fxs]:
        if xi > xi2: continue
        Rx = brentq(lambda x: f(x)-xi, rho, 1, xtol=1e-15)
        Hx = brentq(lambda x: f(x)+xi, 1, 2, xtol=1e-15)
        dd = Hx - Rx
        for R0 in [xs + 0.02*(1-xs), 0.5*(xs+1), 0.95, 1.0]:
            if not (xs < R0 <= 1): continue
            # (a) supersolution inequality on a fine grid of x in [R0, R_xi)
            if R0 < Rx:
                xg = np.linspace(R0, Rx, 2001)[:-1]
                ineq = f(xg) - f(xg+dd) - xi
                if ineq.min() < -1e-12: fails += 1; print('ineq fail', b,g,d,xi,R0, ineq.min())
            # (b) trajectories
            T = 4000.0
            sol = lambda q: solve_ivp(lambda t,y: [f(y[0])+q], [0,T], [R0], method='DOP853',
                                      rtol=1e-11, atol=1e-13, dense_output=True)
            tg = np.linspace(0, T, 200001)
            R = sol(0).sol(tg)[0]; H = sol(xi).sol(tg)[0]; L = sol(-xi).sol(tg)[0]
            up = (H-R).max(); lo = (R-L).max()
            n += 1
            ratio = max(up/dd, lo/(1-Rx)); worst = max(worst, up/dd)
            if up > dd*(1+1e-8) or lo > (1-Rx)*(1+1e-8):
                fails += 1; print('traj fail', b,g,d,xi,R0, up, dd, lo, 1-Rx)
print(f"cases={n}  failures={fails}  max sup(H-R)/(H_xi-R_xi)={worst:.4f}")
