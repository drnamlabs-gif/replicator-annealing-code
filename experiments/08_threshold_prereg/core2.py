import numpy as np
from core import feats
def run(L,X,T,beta,N=None,seed=0,a=.5):
    M=X.shape[1];lam=np.zeros(M);r=np.random.default_rng(seed);s2=[]
    for t in range(T):
        z=(X@lam).astype(np.float64);z-=z.max();p=np.exp(z);p/=p.sum()
        if N is None:
            C=X-(p@X);G=(C*p[:,None]).T@C;v=C.T@(p*(L-p@L));th=np.linalg.lstsq(G,v,rcond=None)[0]
            s2.append(float(max((p@(L-p@L)**2)-th@G@th,0)))
        else:
            i=np.minimum(np.searchsorted(np.cumsum(p),r.random(N)),len(L)-1);A=X[i];y=L[i];A=A-A.mean(0);y=y-y.mean()
            th=np.linalg.lstsq(A.T@A/N,A.T@y/N,rcond=None)[0]
        lam=(1-a)*lam-a*beta*th
    z=(X@lam).astype(np.float64);z-=z.max();p=np.exp(z);p/=p.sum()
    return float(p@L),float(np.mean(s2)) if N is None else 0.
