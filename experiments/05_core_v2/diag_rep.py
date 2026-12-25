# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Separate three causes on Trap5: resampling, over-annealing, budget.
import os
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from lib import prob
from v2 import develop
import base as BL
from run_rep import ess_w

def ra(pb,B,N=300,alpha=1.0,resample=True,bcap=None,bgrow=1.3,ridge=.05,win=4000,k=3,seed=0):
    n,f,_=pb;r=np.random.default_rng(seed);iu=np.triu_indices(n,1);kk=n+len(iu[0])
    ft=lambda S:np.c_[S,S[:,iu[0]]*S[:,iu[1]]]
    R=BL.Rec(B);S=np.where(r.random((N,n))<.5,1.,-1.)
    lam=np.zeros(kk);X=[];Y=[];b=None
    while not R.done():
        L=f(S);R.add(L)
        if R.done():break
        w,m=ess_w(L,N)
        X.append(ft(S));Y.append(L);X=X[-max(1,win//N):];Y=Y[-max(1,win//N):]
        A=np.concatenate(X);y=np.concatenate(Y)
        if b is None: b=1/max(y.std(),1e-12)
        else: b=b*bgrow if bcap is None else max(b,min(bgrow*b,bcap/max(L.std(),1e-12)))
        mu=A.mean(0);Ac=A-mu;yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(kk),Ac.T@yc) if kk<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        lam=(1-alpha)*lam+alpha*(-b*th)
        W=np.zeros((n,n));W[iu]=lam[n:];W=W+W.T
        S2=S[r.choice(N,N,p=w)] if resample else S.copy()
        S=develop(W,lam[:n],S2,k,r)
    return R.best

pb=prob('Trap5',2026)
print("%-9s %-10s %-7s  %s"%("budget","resample","b cap","Trap5 gap  mean +- sd"))
for B in (12000,50000):
    for res in (True,False):
        for cap in (None,6.):
            v=[ra(pb,B,resample=res,bcap=cap,seed=s) for s in range(5)]
            print("%-9d %-10s %-7s  %.3f +- %.3f"%(B,res,cap,np.mean(v),np.std(v)),flush=True)
