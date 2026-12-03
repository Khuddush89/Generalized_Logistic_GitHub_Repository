"""Remark 2: for delta = 1, the lower bound (1-rho)/F_max on any HUS constant
(Corollary 1) does not exceed the explicit constant max{U1,U2,U3} of
D. R. Anderson and M. Onitsuka, Nonlinear Anal. Real World Appl. 89 (2026)
104530, Theorems 1 and 2. Evaluated on a finite parameter grid."""
import numpy as np
from scipy.optimize import brentq

def ao_constant(b, g):
    s = b + g
    U1 = 1/(min(s/2, 1)*(1 - (b/s)**((s-1)/g)))
    if s >= 2:
        U2 = max(U1, ((s/b)**((s-1)/g) - 1)/((b/s)**((s-1)/g) + s - 2))
        return max(U1, U2)
    Ua = 1/((1 - (b/s)**((s-1)/g))*(s-1))
    Ub = ((s/b)**((s-1)/g) - 1)*(s/b)**((s-1)/g)
    return max(U1, Ua, Ub)

def rho_F(b, g):
    s = b + g
    return (b/s)**(1/g), (g/s)*(b/s)**(b/g)

def sup_ratio(b, g, n=4000):
    r, F = rho_F(b, g)
    f = lambda x: x**b*(1 - x**g)
    xs = F*np.linspace(1e-6, 1 - 1e-9, n)
    R = np.array([brentq(lambda x: f(x) - xi, r, 1) for xi in xs])
    return ((1 - R)/xs).max()

if __name__ == "__main__":
    worst, cnt = np.inf, 0
    for b in np.linspace(0.05, 1, 20):
        for g in np.linspace(0.05, 4, 40):
            if b + g <= 1.0001:
                continue
            r, F = rho_F(b, g); lb = (1 - r)/F
            K = ao_constant(b, g); cnt += 1
            assert K >= sup_ratio(b, g) - 1e-9 and K >= lb
            worst = min(worst, K/lb)
    print(f"pairs={cnt}  min K_AO/((1-rho)/F_max) = {worst:.4f}")
    r, F = rho_F(1, 1); print("beta=gamma=1: lower bound", (1-r)/F, " K_AO", ao_constant(1, 1))
    r, F = rho_F(0.5, 1); print("tissue beta=1/2,gamma=1: lower bound", (1-r)/F, " K_AO", ao_constant(0.5, 1))
    r, F = rho_F(2/3, 1/3); print("von Bertalanffy: lower bound", (1-r)/F, " Onitsuka (reduced)", 3*(19/12)**2.5)
