# E2: the 7 binary benchmarks, current alpha vs the alpha Theorem 9 actually demands.
import os,sys,time
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from lib import prob
from v2 import develop
E0=np.e; CST=3*E0**2
def evo(pb,B,rule,N=300,g=1.3,cap=6.,ridge=.05,win=4000,seed=0):
    n,f,_=pb;r=np.random.default_rng(seed)
    S=np.where(r.random((N,n))<.5,1.,-1.);iu=np.triu_indices(n,1);k=n+len(iu[0])
    lam=np.zeros(k);X=[];Y=[];b=None;best=1e9;at=0;ev=0;als=[]
    while ev+N<=B:
        L=f(S);i=L.argmin()
        if L[i]<best-1e-9:best=L[i];at=ev+i+1
        ev+=N
        X.append(np.c_[S,S[:,iu[0]]*S[:,iu[1]]]);Y.append(L)
        X=X[-(win//N):];Y=Y[-(win//N):]
        A=np.concatenate(X);y=np.concatenate(Y)
        b=1/y.std() if b is None else max(b,min(g*b,cap/max(L.std(),1e-12)))
        mu=A.mean(0);Ac=A-mu;yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(k),Ac.T@yc) if k<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        res=yc-Ac@th; e_max=np.abs(res[-N:]).max(); e_sd=res[-N:].std()
        gg=np.abs(Ac[-N:]@(lam+b*th)).max()
        if   rule=='fixed':  a=.5
        elif rule=='code':   a=min(.5,1/(1+b*e_sd))
        elif rule=='thm_sd': a=min(.5,1/(1+CST*b*e_sd),1/max(gg,1e-12))
        elif rule=='thm':    a=min(.5,1/(1+CST*b*e_max),1/max(gg,1e-12))
        als.append(a)
        lam=(1-a)*lam-a*b*th
        W=np.zeros((n,n));W[iu]=lam[n:];W=W+W.T
        S=develop(W,lam[:n],S.copy(),4,r)
    return best,at,float(np.median(als))
ref={'OneMax':0.,'LeadingOnes':0.,'SK':-38.288,'SpinGlass2D':-64.,'MaxCut':-93.,'NK':7.815,'Trap5':0.}
t0=time.time()
for kind in sys.argv[1:]:
    pb=prob(kind,2026);out=[]
    for rule in ('fixed','code','thm_sd','thm'):
        bst,at,am=evo(pb,12000,rule,seed=0)
        out.append("%s gap %.3f @%d (med a %.1e)"%(rule,bst-ref[kind],at,am))
    print("%-12s | %s | %.0fs"%(kind," | ".join(out),time.time()-t0),flush=True)
