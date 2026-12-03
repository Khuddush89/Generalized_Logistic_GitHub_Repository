"""Constants and identities quoted in the paper: the von Bertalanffy and Gompertz
cases, the horizon-cap identity for Phi, the tissue-type example (Theorem 7),
the Example 3 tail at Y = 1e8, and the classical logistic case."""
import numpy as np, sympy as sp
from scipy.optimize import brentq
# von Bertalanffy reduced: beta=2/3, gamma=1/3, delta=1
b,g=sp.Rational(2,3),sp.Rational(1,3); p=b+g
rho=(b/p)**(1/g); F=rho**b*(1-rho**g)
print('vB rho',rho,'Fmax',sp.nsimplify(F),'(1-rho)/F',sp.nsimplify((1-rho)/F),'Onitsuka',float(3*sp.Rational(19,12)**sp.Rational(5,2)))
# Gompertz: lower bound (1-R_xi)/xi -> e-1
for xi in [0.3,0.36,0.3678]:
    R=brentq(lambda x:-x*np.log(x)-xi,1/np.e,1); print('Gompertz xi',xi,'(1-R)/xi',(1-R)/xi)
print('e-1',np.e-1,'e(e-1)',np.e*(np.e-1))
# Phi_cap identity
for (bb,gg,dd,R0,xi) in [(0.5,1,2,0.5,1e-3),(0.3,1.5,3,0.6,1e-2),(1,0.5,4,0.7,1e-4)]:
    pp=bb+dd*gg; rh=(bb/pp)**(1/gg); f=lambda x:x**bb*(1-x**gg)**dd
    Rx=brentq(lambda x:f(x)-xi,rh,1,xtol=1e-15)
    Phi=pp*Rx**(bb-1)*(1-Rx**gg)**(dd-1)*(R0**gg-rh**gg)
    ident=pp*(R0**gg-rh**gg)*Rx**(bb/dd-1)*xi**((dd-1)/dd)
    print('Phi_cap',Phi,ident,abs(Phi-ident)/Phi)
# tissue: beta=1/2,gamma=1,delta=2
x=sp.symbols('x'); u=sp.Rational(3,15)+2*sp.sqrt(6)/15
A,B,C=sp.Rational(15,4),sp.Rational(-3,2),sp.Rational(-1,4)
print('tissue Q(x*)=',sp.simplify(A*u**2+B*u+C),'x*',float(u),'c2',float(sp.Rational(1,5)**sp.Rational(-1,4)),'5^(1/4)',5**0.25)
# tail bound Example 3 with Y=1e8, p=5/2, gamma=1, delta=2
Y=1e8; lead=Y**(-1.5)/1.5; print('lead',lead,'2/3e-12',2/3*1e-12,'ratio upper/lead',1/(1-1e-8)**2)
# classical logistic endpoint witness phi=1/2
print('residual of phi=1/2:',-(0.5*(1-0.5)),'-> K >= (1-1/2)/(1/4)=',0.5/0.25)
