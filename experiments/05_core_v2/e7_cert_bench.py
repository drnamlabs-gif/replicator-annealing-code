# E7: the certificate on the 7 benchmarks, finite N, HONEST evaluation accounting.
# An accepted step costs N evaluations (reused as the next generation). Only rejections cost extra.
import os,sys,time
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from lib import prob
from v2 import develop
def evo(pb,B,mode,N=300,g=1.3,cap=6.,ridge=.05,win=4000,seed=0):
    n,f,_=pb;r=np.random.default_rng(seed);iu=np.triu_indices(n,1);k=n+len(iu[0])
    ft=lambda S:np.c_[S,S[:,iu[0]]*S[:,iu[1]]]
    S=np.where(r.random((N,n))<.5,1.,-1.);L=f(S);ev=N;best=L.min();at=N
    lam=np.zeros(k);X=[ft(S)];Y=[L];b=None;als=[];rej=0
    while ev+N<=B:
        A=np.concatenate(X);y=np.concatenate(Y)
        b=1/y.std() if b is None else max(b,min(g*b,cap/max(L.std(),1e-12)))
        mu=A.mean(0);Ac=A-mu;yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(k),Ac.T@yc) if k<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        ybar=y.mean();a=.5
        while True:
            lam2=(1-a)*lam-a*b*th
            W=np.zeros((n,n));W[iu]=lam2[n:];W=W+W.T
            S2=develop(W,lam2[:n],S.copy(),4,r);F2=ft(S2);L2=f(S2);ev+=N
            if L2.min()<best-1e-9:best=L2.min();at=ev
            J=float((lam2-lam)@(F2.mean(0)-mu))
            Ee=float(np.mean(L2-ybar-(F2-mu)@th))
            if mode=='fixed' or (1/a-1)*J>=b*Ee or a<1e-4 or ev+N>B: break
            a/=2;rej+=1
        als.append(a);lam=lam2;S=S2;L=L2
        X.append(F2);Y.append(L2);X=X[-(win//N):];Y=Y[-(win//N):]
    return best,at,float(np.median(als)),rej
ref={'OneMax':0.,'LeadingOnes':0.,'SK':-38.288,'SpinGlass2D':-64.,'MaxCut':-93.,'NK':7.815,'Trap5':0.}
t0=time.time()
for kind in sys.argv[1:]:
    pb=prob(kind,2026);out=[]
    for mode in ('fixed','cert'):
        bst,at,am,rj=evo(pb,12000,mode,seed=0)
        out.append("%-5s gap %6.3f @%5d (a %.2e, %d reject)"%(mode,bst-ref[kind],at,am,rj))
    print("%-12s | %s | %.0fs"%(kind," | ".join(out),time.time()-t0),flush=True)
