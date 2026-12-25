# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Per-seed evaluations-to-optimum and final gap, for statistical testing.
import os,json,time
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from lib import prob
from v2 import develop
import base as BL

class Rec2(BL.Rec):
    def __init__(s,B,opt=None):
        super().__init__(B); s.opt=opt; s.hit=None
    def add(s,L):
        for v in np.atleast_1d(L):
            s.ev+=1
            if v<s.best: s.best=v
            if s.hit is None and s.opt is not None and s.best<=s.opt+1e-9: s.hit=s.ev
            s.tr.append(s.best)
        return s.ev<s.B

def ra(pb,B,opt,N=300,alpha=.5,cert=False,g=1.3,cap=6.,ridge=.05,win=4000,k=4,seed=0,floor=1e-4):
    n,f,_=pb;r=np.random.default_rng(seed);iu=np.triu_indices(n,1);kk=n+len(iu[0])
    ft=lambda S:np.c_[S,S[:,iu[0]]*S[:,iu[1]]]
    R=Rec2(B,opt);S=np.where(r.random((N,n))<.5,1.,-1.);L=f(S);R.add(L)
    lam=np.zeros(kk);X=[ft(S)];Y=[L];b=None
    while not R.done():
        A=np.concatenate(X);y=np.concatenate(Y)
        b=1/max(y.std(),1e-12) if b is None else max(b,min(g*b,cap/max(L.std(),1e-12)))
        mu=A.mean(0);Ac=A-mu;yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(kk),Ac.T@yc) if kk<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        a=alpha;ybar=y.mean()
        while True:
            lam2=(1-a)*lam-a*b*th
            W=np.zeros((n,n));W[iu]=lam2[n:];W=W+W.T
            S2=develop(W,lam2[:n],S.copy(),k,r);L2=f(S2);R.add(L2);F2=ft(S2)
            if not cert: break
            J=float((lam2-lam)@(F2.mean(0)-mu));Ee=float(np.mean(L2-ybar-(F2-mu)@th))
            if (1/a-1)*J>=b*Ee or a<floor or R.done(): break
            a/=2
        lam=lam2;S=S2;L=L2;X.append(F2);Y.append(L2);X=X[-(win//N):];Y=Y[-(win//N):]
    return R

def wrap(fn,pb,B,opt,seed):
    n,f,_=pb;R=Rec2(B,opt)
    orig=BL.Rec; BL.Rec=lambda BB: R
    try: fn(f,n,B,300,seed)
    finally: BL.Rec=orig
    return R

B=50000;OUT={}
for kind in ('Trap5','SpinGlass2D','NK'):
    pb=prob(kind,2026)
    # reference optimum: best value any method attains
    probe=[ra(pb,B,None,seed=s).best for s in range(5)]+[wrap(BL.ltgomea,pb,B,None,s).best for s in range(5)]
    opt=min(probe)
    d={}
    for name,kw in [('RA-fixed',dict(cert=False)),('RA-test',dict(cert=True))]:
        rs=[ra(pb,B,opt,seed=s,**kw) for s in range(5)]
        d[name]=dict(gap=[r.best-opt for r in rs],hit=[r.hit for r in rs])
    for name,fn in [('UMDA',BL.umda),('LT-GOMEA',BL.ltgomea)]:
        rs=[wrap(fn,pb,B,opt,s) for s in range(5)]
        d[name]=dict(gap=[r.best-opt for r in rs],hit=[r.hit for r in rs])
    OUT[kind]=d
    print(kind,{k:(np.round(v['gap'],3).tolist(),v['hit']) for k,v in d.items()},flush=True)
json.dump(OUT,open('stats_raw.json','w'))
print("done")
