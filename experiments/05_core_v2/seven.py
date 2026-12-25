# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Current algorithm vs baselines on all seven standard binary landscapes.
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
    lam=np.zeros(kk);X=[ft(S)];Y=[L];b=None;gens=0;acc=0;tries=[];jneg=0;ntry=0
    while not R.done():
        A=np.concatenate(X);y=np.concatenate(Y)
        b=1/max(y.std(),1e-12) if b is None else max(b,min(g*b,cap/max(L.std(),1e-12)))
        mu=A.mean(0);Ac=A-mu;yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(kk),Ac.T@yc) if kk<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        a=alpha;ybar=y.mean();t=0;ok=False
        while True:
            t+=1
            lam2=(1-a)*lam-a*b*th
            W=np.zeros((n,n));W[iu]=lam2[n:];W=W+W.T
            S2=develop(W,lam2[:n],S.copy(),k,r);L2=f(S2);R.add(L2);F2=ft(S2)
            if not cert: ok=True;break
            J=float((lam2-lam)@(F2.mean(0)-mu));Ee=float(np.mean(L2-ybar-(F2-mu)@th))
            ntry+=1
            if J<0: jneg+=1
            if (1/a-1)*J>=b*Ee: ok=True;break
            if a<floor or R.done(): break
            a/=2
        gens+=1;acc+=ok;tries.append(t)
        lam=lam2;S=S2;L=L2;X.append(F2);Y.append(L2);X=X[-(win//N):];Y=Y[-(win//N):]
    R.gens=gens;R.acc=acc;R.tries=float(np.mean(tries));R.jneg=(jneg/ntry if ntry else 0.)
    return R

def wrap(fn,pb,B,opt,seed,**kw):
    n,f,_=pb;R=Rec2(B,opt);orig=BL.Rec;BL.Rec=lambda BB: R
    try: fn(f,n,B,300,seed,**kw)
    finally: BL.Rec=orig
    return R

LAND=['OneMax','LeadingOnes','SK','SpinGlass2D','MaxCut','NK','Trap5']
B=50000;SEEDS=range(5);OUT={}
t0=time.time()
for kind in LAND:
    pb=prob(kind,2026)
    probe=[ra(pb,B,None,seed=s).best for s in range(5)]
    probe+=[wrap(f,pb,B,None,s).best for f in (BL.ltgomea,BL.sa,BL.ga2pt,BL.umda,BL.pbil) for s in range(5)]
    opt=min(probe) if pb[2] is None else pb[2]
    d={}
    for nm,kw in [('RA',dict(cert=False)),('RA-audit',dict(cert=True))]:
        rs=[ra(pb,B,opt,seed=s,**kw) for s in SEEDS]
        d[nm]=dict(gap=[r.best-opt for r in rs],hit=[r.hit for r in rs],
                   gens=sum(r.gens for r in rs),acc=sum(r.acc for r in rs),
                   tries=float(np.mean([r.tries for r in rs])),
                   jneg=float(np.mean([r.jneg for r in rs])))
    for nm,fn in [('UMDA',BL.umda),('PBIL',BL.pbil),('GA-2pt',BL.ga2pt),('SA',BL.sa),('LT-GOMEA',BL.ltgomea)]:
        rs=[wrap(fn,pb,B,opt,s) for s in SEEDS]
        d[nm]=dict(gap=[r.best-opt for r in rs],hit=[r.hit for r in rs])
    d['opt']=float(opt);d['n']=pb[0];OUT[kind]=d
    print("%-12s "%kind+"  ".join("%s %.3f"%(k,np.median(v['gap'])) for k,v in d.items()
          if isinstance(v,dict)),"[%.0fs]"%(time.time()-t0),flush=True)
json.dump(OUT,open('seven_results.json','w'))
print("done",time.time()-t0)
