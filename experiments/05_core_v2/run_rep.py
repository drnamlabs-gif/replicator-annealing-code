# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Faithful replicator annealing: Boltzmann resampling of survivors + learned development.
import os,json,time
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from lib import prob
from v2 import develop
import base as BL

def ess_w(L,N,frac=.4):
    """Selection intensity set so the effective number of survivors is frac*N."""
    z=L-L.min();lo,hi=0.,1e6
    for _ in range(40):
        m=(lo+hi)/2;w=np.exp(-m*z)
        if w.sum()**2/(w@w)>frac*N: lo=m
        else: hi=m
    w=np.exp(-lo*z);return w/w.sum(),lo

def ra(pb,B,N=300,alpha=1.0,cert=False,bgrow=1.3,ridge=.05,win=4000,k=3,seed=0,floor=1e-4):
    n,f,_=pb;r=np.random.default_rng(seed);iu=np.triu_indices(n,1);kk=n+len(iu[0])
    ft=lambda S:np.c_[S,S[:,iu[0]]*S[:,iu[1]]]
    R=BL.Rec(B);S=np.where(r.random((N,n))<.5,1.,-1.)
    lam=np.zeros(kk);X=[];Y=[];b=None
    gens=0;acc=0;tries=[]
    while not R.done():
        L=f(S);R.add(L)
        if R.done():break
        w,m=ess_w(L,N)                               # replicator weights
        X.append(ft(S));Y.append(L);X=X[-max(1,win//N):];Y=Y[-max(1,win//N):]
        A=np.concatenate(X);y=np.concatenate(Y)
        b=1/max(y.std(),1e-12) if b is None else b*bgrow
        mu=A.mean(0);Ac=A-mu;yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(kk),Ac.T@yc) if kk<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        tgt=-b*th                                    # the replicator step in field coordinates
        a=alpha;t=0;ok=False;ybar=y.mean()
        while True:
            t+=1
            lam2=(1-a)*lam+a*tgt
            W=np.zeros((n,n));W[iu]=lam2[n:];W=W+W.T
            S2=S[r.choice(N,N,p=w)]                  # replicator on individuals
            S2=develop(W,lam2[:n],S2,k,r)            # survivors re-developed under the field
            L2=f(S2);R.add(L2);F2=ft(S2)
            if not cert: ok=True;break
            J=float((lam2-lam)@(F2.mean(0)-mu));Ee=float(np.mean(L2-ybar-(F2-mu)@th))
            if (1/a-1)*J>=b*Ee: ok=True;break
            if a<floor or R.done(): break
            a/=2
        gens+=1;acc+=ok;tries.append(t)
        lam=lam2;S=S2
    return R,gens,acc,float(np.mean(tries)) if tries else 0.

LAND=['Trap5','SpinGlass2D','NK'];SEEDS=range(5);B=50000
METH={'RA-v2':dict(alpha=1.0,cert=False),'RA-damped':dict(alpha=.5,cert=False),
      'RA-test':dict(alpha=.5,cert=True)}
out={};t0=time.time()
for kind in LAND:
    pb=prob(kind,2026);opt=pb[2]
    out[kind]={}
    for mname,kw in METH.items():
        bs=[];tr=None;G=A=0;T=[]
        for s in SEEDS:
            R,g,a,t=ra(pb,B,seed=s,**kw);bs.append(R.best);G+=g;A+=a;T.append(t)
            if tr is None: tr=np.array(R.tr)
            else: tr=tr+np.array(R.tr)
        out[kind][mname]=dict(best=bs,trace=(tr/len(SEEDS)).tolist(),
                              gens=G,acc_frac=A/G,tries=float(np.mean(T)))
        print("%-12s %-10s best %.3f+-%.3f  acc %.1f%%  tries %.2f  [%.0fs]"%(
            kind,mname,np.mean(bs)-(opt if opt is not None else 0),np.std(bs),
            100*A/G,np.mean(T),time.time()-t0),flush=True)
    for mname,fn in [('UMDA',BL.umda),('LT-GOMEA',BL.ltgomea)]:
        bs=[];tr=None
        for s in SEEDS:
            R=fn(pb[1],pb[0],B,300,s);bs.append(R.best)
            tr=np.array(R.tr) if tr is None else tr+np.array(R.tr)
        out[kind][mname]=dict(best=bs,trace=(tr/len(SEEDS)).tolist())
        print("%-12s %-10s best %.3f+-%.3f  [%.0fs]"%(kind,mname,
            np.mean(bs)-(opt if opt is not None else 0),np.std(bs),time.time()-t0),flush=True)
    out[kind]['opt']=opt if opt is not None else float(min(
        min(out[kind][m]['best']) for m in out[kind] if m!='opt'))
json.dump(out,open('rep_results.json','w'))
print("done",time.time()-t0)
