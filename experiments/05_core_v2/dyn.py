import numpy as np
from cont import ack,ros,feats,step
def gradn(Z,L):
    F,i,j=feats(Z);G=F.T@F;th=np.linalg.solve(G+1e-9*len(Z)*np.eye(len(G)),F.T@L);d=Z.shape[1];H=np.zeros((d,d));H[i,j]=th[1+d:];return th[1:1+d],H+H.T,L-F@th
def path(v,G,warm,R=1.5):   # optimum shift: still for warm generations, then a circle through 0 at speed v per generation
    t=np.maximum(0,np.arange(G)-warm)*v/R;return np.c_[R*np.sin(t),R*(1-np.cos(t))]
def run(f,opt,c,m0,s0,N,seed,mode,bmax=np.inf,keep=False,mut=0.):
    r=np.random.default_rng(seed);d=2;m=np.array(m0,float);L0=np.eye(d)/s0**2;La=L0.copy();mm=m.copy();b=None;h=[]
    for t in range(len(c)):
        C=np.linalg.inv(La);C=(C+C.T)/2;A=np.linalg.cholesky(C);Z=r.standard_normal((N,d));X=m+Z@A.T;L=f(X-c[t]);sd=max(L.std(),1e-12)
        h.append((np.linalg.norm(m-opt-c[t]),f((m-opt*0-c[t])[None])[0],L.mean(),np.sqrt(np.trace(C)/2),b or 0,m.copy(),C,X if keep else None))
        if b is None:b=1/sd
        else:
            tgt=min(1.3*b,6/sd,bmax);b=max(b,tgt) if mode=='mono' else tgt
        g,H,e=gradn(Z,L);k=6;a=min(.5,1/(1+b*np.sqrt(e@e/(N-k))))
        for _ in range(40):
            q=step(m,La,A,g,H,b,a,mm,L0)
            if q is not None and np.linalg.eigvalsh(A.T@q[1]@A)[0]>.3:m,La=q;break
            a/=2
        if mut:
            Cn=np.linalg.inv(La);sg=np.sqrt(np.trace(Cn)/d)
            La=np.linalg.inv(Cn+mut**2*np.eye(d)) if mode!="shape" else (La*(sg/mut)**2 if sg<mut else La)
    return h
