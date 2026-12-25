# Per GENERATION: did it end accepted, or did backtracking hit the floor? How many tries did it cost?
import os,time
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from lib import prob
from v2 import develop
import base as BL
B=50000
def ra(pb,B,N=300,g=1.3,cap=6.,ridge=.05,win=4000,seed=0,floor=1e-4):
    n,f,_=pb;r=np.random.default_rng(seed);iu=np.triu_indices(n,1);k=n+len(iu[0])
    ft=lambda S:np.c_[S,S[:,iu[0]]*S[:,iu[1]]]
    R=BL.Rec(B);S=np.where(r.random((N,n))<.5,1.,-1.);L=f(S);R.add(L)
    lam=np.zeros(k);X=[ft(S)];Y=[L];b=None
    gens=0;acc=0;tries=[];alphas=[];Jneg=0
    while not R.done():
        A=np.concatenate(X);y=np.concatenate(Y)
        b=1/y.std() if b is None else max(b,min(g*b,cap/max(L.std(),1e-12)))
        mu=A.mean(0);Ac=A-mu;yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(k),Ac.T@yc) if k<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        ybar=y.mean();a=.5;t=0;ok=False
        while True:
            t+=1
            lam2=(1-a)*lam-a*b*th
            W=np.zeros((n,n));W[iu]=lam2[n:];W=W+W.T
            S2=develop(W,lam2[:n],S.copy(),4,r);F2=ft(S2);L2=f(S2);R.add(L2)
            J=float((lam2-lam)@(F2.mean(0)-mu));Ee=float(np.mean(L2-ybar-(F2-mu)@th))
            if J<0:Jneg+=1
            if (1/a-1)*J>=b*Ee: ok=True;break
            if a<floor or R.done(): break
            a/=2
        gens+=1;acc+=ok;tries.append(t);alphas.append(a)
        lam=lam2;S=S2;L=L2;X.append(F2);Y.append(L2);X=X[-(win//N):];Y=Y[-(win//N):]
    return gens,acc,float(np.mean(tries)),float(np.median(alphas)),Jneg,sum(tries)
print("%-12s %7s %9s %8s %9s %10s"%("landscape","gens","accepted","tries/gen","median a","J<0 share"),flush=True)
for kind in ('Trap5','SpinGlass2D','NK'):
    G=A=0;T=[];M=[];JN=0;TT=0
    for s in range(5):
        g,a,t,m,jn,tt=ra(prob(kind,2026),B,seed=s)
        G+=g;A+=a;T.append(t);M.append(m);JN+=jn;TT+=tt
    print("%-12s %7d %8.1f%% %9.2f %9.2e %9.1f%%"%(kind,G,100*A/G,np.mean(T),np.median(M),100*JN/TT),flush=True)
