import sympy as sp, numpy as np
x,b,g,d,u=sp.symbols('x beta gamma delta u',positive=True)
p=b+d*g
f=x**b*(1-x**g)**d
fp=sp.diff(f,x); fpp=sp.diff(f,x,2)
# identity f' = x^(b-1)(1-u)^(d-1)(b-p u)
print('fprime', sp.simplify(fp - x**(b-1)*(1-x**g)**(d-1)*(b-p*x**g))==0)
Q=(b-1)*(1-u)*(b-p*u)-g*(d-1)*u*(b-p*u)-g*p*u*(1-u)
ratio=sp.simplify(fpp/(x**(b-2)*(1-x**g)**(d-2)) - Q.subs(u,x**g))
print('fpp factor', sp.simplify(ratio)==0 or sp.simplify(sp.expand(ratio))==0)
P=sp.Poly(sp.expand(Q),u); A,B,C=P.all_coeffs()
print('A', sp.factor(A - p*(p-1)), 'B', sp.simplify(B-(-2*b*(p-1)+d*g*(1-g))), 'C', sp.simplify(C-b*(b-1)))
print('Q0',sp.simplify(Q.subs(u,0)-b*(b-1)),'Q1',sp.simplify(Q.subs(u,1)-d*(d-1)*g**2),'Qbp',sp.simplify(Q.subs(u,b/p)+d*g**2*b/p))
# numeric check of root selection & ordering rho<x*<1, f''<0 on (0,x*), >0 on (x*,1)
rng=np.random.default_rng(1); bad=0; n=0
for _ in range(20000):
    bb=rng.uniform(0.01,1); gg=rng.uniform(0.01,4); dd=int(rng.integers(2,7))
    if rng.random()<0.1: bb=1.0
    pp=bb+dd*gg; AA=pp*(pp-1); BB=-2*bb*(pp-1)+dd*gg*(1-gg); CC=bb*(bb-1)
    if abs(AA)<1e-12: us=-CC/BB
    else:
        disc=np.sqrt(BB*BB-4*AA*CC)
        us=-2*CC/(BB+disc) if BB>0 else (disc-BB)/(2*AA)
    if bb==1.0 and AA>0: us=max(us,-BB/AA) if CC==0 else us
    xs=us**(1/gg); rho=(bb/pp)**(1/gg)
    Qf=lambda uu: AA*uu*uu+BB*uu+CC
    grid=np.linspace(1e-6,1-1e-6,2001)
    sgn=np.sign(Qf(grid)); 
    ok = rho<xs<1 and np.all(sgn[grid<us-1e-6]<=0) and np.all(sgn[grid>us+1e-6]>=0)
    n+=1; bad+= (not ok)
    if not ok and bad<5: print('fail',bb,gg,dd,us,rho,xs)
print('random param sets',n,'failures',bad)
