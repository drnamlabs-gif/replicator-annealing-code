# Three landscapes, four methods, five seeds, equal budget. Plus a stability measurement.
import os,time,json
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from lib import prob
from v2 import develop
import base as BL

B=50000;SEEDS=(0,1,2,3,4)
LAND={'Trap5':0.,'SpinGlass2D':None,'NK':7.815}

def ra(pb,B,cert,N=300,g=1.3,cap=6.,ridge=.05,win=4000,seed=0):
    n,f,_=pb;r=np.random.default_rng(seed);iu=np.triu_indices(n,1);k=n+len(iu[0])
    ft=lambda S:np.c_[S,S[:,iu[0]]*S[:,iu[1]]]
    R=BL.Rec(B)
    S=np.where(r.random((N,n))<.5,1.,-1.);L=f(S);R.add(L)
    lam=np.zeros(k);X=[ft(S)];Y=[L];b=None;held=0;tot=0
    while not R.done():
        A=np.concatenate(X);y=np.concatenate(Y)
        b=1/y.std() if b is None else max(b,min(g*b,cap/max(L.std(),1e-12)))
        mu=A.mean(0);Ac=A-mu;yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(k),Ac.T@yc) if k<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        ybar=y.mean();a=.5
        while True:
            lam2=(1-a)*lam-a*b*th
            W=np.zeros((n,n));W[iu]=lam2[n:];W=W+W.T
            S2=develop(W,lam2[:n],S.copy(),4,r);F2=ft(S2);L2=f(S2);R.add(L2)
            J=float((lam2-lam)@(F2.mean(0)-mu));Ee=float(np.mean(L2-ybar-(F2-mu)@th))
            tot+=1
            if (1/a-1)*J>=b*Ee: held+=1
            if not cert or (1/a-1)*J>=b*Ee or a<1e-4 or R.done(): break
            a/=2
        lam=lam2;S=S2;L=L2;X.append(F2);Y.append(L2);X=X[-(win//N):];Y=Y[-(win//N):]
    return R,(held/max(tot,1))

out={}
t0=time.time()
for kind,ref in LAND.items():
    pb0=prob(kind,2026);opt=pb0[2] if pb0[2] is not None else ref
    out[kind]={'opt':float(opt)}
    for name in ('RA-test','RA-fixed','UMDA','LT-GOMEA'):
        gaps=[];trs=[];hold=[]
        for s in SEEDS:
            pb=prob(kind,2026);n,f,_=pb
            if   name=='RA-test':  R,h=ra(pb,B,True,seed=s);hold.append(h)
            elif name=='RA-fixed': R,h=ra(pb,B,False,seed=s);hold.append(h)
            elif name=='UMDA':     R=BL.umda(f,n,B,300,s)
            else:                  R=BL.ltgomea(f,n,B,200,s)
            gaps.append(R.best-opt);trs.append(np.minimum.accumulate(np.array(R.tr))[:B])
        g=np.array(gaps);m=min(len(t) for t in trs)
        out[kind][name]={'gap_mean':float(g.mean()),'gap_sd':float(g.std()),
                         'gaps':[float(x) for x in g],
                         'trace':np.mean([t[:m] for t in trs],0)[::100].tolist()}
        if hold:out[kind][name]['cert_hold']=float(np.mean(hold))
        print("%-12s %-9s gap %7.3f +/- %6.3f   [%.0fs]"%(kind,name,g.mean(),g.std(),time.time()-t0),flush=True)
json.dump(out,open('tight_results.json','w'))
print("saved tight_results.json  %.0fs"%(time.time()-t0))
