# Two checks: (a) is the Trap5 miss seed noise? (b) is the finite-N certificate permissive
# only because the warm-started Gibbs sample is not a sample from p'?
import os,sys,time
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from lib import prob
from v2 import develop
def evo(pb,B,mode,sweeps=4,N=300,g=1.3,cap=6.,ridge=.05,win=4000,seed=0):
    n,f,_=pb;r=np.random.default_rng(seed);iu=np.triu_indices(n,1);k=n+len(iu[0])
    ft=lambda S:np.c_[S,S[:,iu[0]]*S[:,iu[1]]]
    S=np.where(r.random((N,n))<.5,1.,-1.);L=f(S);ev=N;best=L.min()
    lam=np.zeros(k);X=[ft(S)];Y=[L];b=None;rej=0;gen=0;lhs=[];rhs=[]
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
            S2=develop(W,lam2[:n],S.copy(),sweeps,r);F2=ft(S2);L2=f(S2);ev+=N
            best=min(best,L2.min())
            J=float((lam2-lam)@(F2.mean(0)-mu));Ee=float(np.mean(L2-ybar-(F2-mu)@th))
            lhs.append((1/a-1)*J);rhs.append(b*Ee)
            if mode=='fixed' or (1/a-1)*J>=b*Ee or a<1e-4 or ev+N>B: break
            a/=2;rej+=1
        gen+=1;lam=lam2;S=S2;L=L2;X.append(F2);Y.append(L2);X=X[-(win//N):];Y=Y[-(win//N):]
    return best,rej,gen,float(np.mean([l>=r_ for l,r_ in zip(lhs,rhs)])),float(np.median(rhs))
ref={'Trap5':0.,'NK':7.815,'LeadingOnes':0.}
print("(a) seed check, 3 seeds")
for kind in ('Trap5','NK','LeadingOnes'):
    for mode in ('fixed','cert'):
        gs=[evo(prob(kind,2026),12000,mode,seed=s)[0]-ref[kind] for s in (0,1,2)]
        print("   %-12s %-5s gaps %s"%(kind,mode,[round(x,3) for x in gs]),flush=True)
print("(b) does a better sampler make the certificate bite? Trap5, cert mode")
for sw in (4,12,30):
    bst,rej,gen,frac,medrhs=evo(prob('Trap5',2026),12000,'cert',sweeps=sw,seed=0)
    print("   %2d Gibbs sweeps: gap %.3f  rejects %2d / %2d gens  test passed %.0f%% of trials  median RHS %.3g"
          %(sw,bst-ref['Trap5'],rej,gen,100*frac,medrhs),flush=True)
