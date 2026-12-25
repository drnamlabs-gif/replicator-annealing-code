# E4: how large may the constant C in  alpha <= 1/(1+C*beta*sd(eps))  be before the 7 benchmarks break?
import os,sys,time
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from lib import prob
from v2 import develop
def evo(pb,B,C,N=300,g=1.3,cap=6.,ridge=.05,win=4000,seed=0):
    n,f,_=pb;r=np.random.default_rng(seed)
    S=np.where(r.random((N,n))<.5,1.,-1.);iu=np.triu_indices(n,1);k=n+len(iu[0])
    lam=np.zeros(k);X=[];Y=[];b=None;best=1e9;ev=0;als=[]
    while ev+N<=B:
        L=f(S);best=min(best,L.min());ev+=N
        X.append(np.c_[S,S[:,iu[0]]*S[:,iu[1]]]);Y.append(L);X=X[-(win//N):];Y=Y[-(win//N):]
        A=np.concatenate(X);y=np.concatenate(Y)
        b=1/y.std() if b is None else max(b,min(g*b,cap/max(L.std(),1e-12)))
        Ac=A-A.mean(0);yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(k),Ac.T@yc) if k<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        e_sd=(yc-Ac@th)[-N:].std()
        a=min(.5,1/(1+C*b*e_sd));als.append(a)
        lam=(1-a)*lam-a*b*th
        W=np.zeros((n,n));W[iu]=lam[n:];W=W+W.T
        S=develop(W,lam[:n],S.copy(),4,r)
    return best,float(np.median(als))
ref={'OneMax':0.,'LeadingOnes':0.,'SK':-38.288,'SpinGlass2D':-64.,'MaxCut':-93.,'NK':7.815,'Trap5':0.}
ks=sys.argv[1:];t0=time.time()
for C in (0.,1.,3.,6.,11.,22.17):
    out=[]
    for kind in ks:
        pb=prob(kind,2026);bst,am=evo(pb,12000,C,seed=0)
        out.append("%s %.2f"%(kind[:6],bst-ref[kind]))
    print("C=%6.2f | %s | %.0fs"%(C," ".join(out),time.time()-t0),flush=True)
