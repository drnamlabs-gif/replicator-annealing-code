# Does the learned heredity W recover the problem's TRUE interaction graph,
# which the algorithm is never told?  Ground truth rebuilt by replaying prob()'s own draws.
import os,sys,time
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from lib import prob
from v2 import develop

def truth(kind,seed):
    r=np.random.default_rng(seed)
    if kind=='SpinGlass2D':
        m=7;n=49;H=r.choice([-1,1],(m,m-1));V=r.choice([-1,1],(m-1,m))
        A=np.zeros((n,n));idx=lambda i,j:i*m+j
        for i in range(m):
            for j in range(m-1):A[idx(i,j),idx(i,j+1)]=1
        for i in range(m-1):
            for j in range(m):A[idx(i,j),idx(i+1,j)]=1
        return n,A+A.T,None
    if kind in('SK','MaxCut'):
        n=48 if kind=='SK' else 40
        J=np.triu(r.standard_normal((n,n))/np.sqrt(n) if kind=='SK' else -1.*(r.random((n,n))<.5),1);J=J+J.T
        return n,(np.abs(J)>1e-12).astype(float),J
    if kind=='Trap5':
        n=40;p=r.permutation(n).reshape(-1,5);A=np.zeros((n,n))
        for blk in p:
            for a in blk:
                for b_ in blk:
                    if a!=b_:A[a,b_]=1
        return n,A,None
    if kind=='NK':
        n=40;K=3;nb=np.array([np.r_[i,r.choice(np.delete(np.arange(n),i),K,False)] for i in range(n)])
        A=np.zeros((n,n))
        for i in range(n):
            for j in nb[i][1:]:A[i,j]=1;A[j,i]=1
        return n,A,None
    raise ValueError(kind)

def run(pb,B,N=300,g=1.3,cap=6.,ridge=.05,win=4000,seed=0):
    n,f,_=pb;r=np.random.default_rng(seed);iu=np.triu_indices(n,1);k=n+len(iu[0])
    ft=lambda S:np.c_[S,S[:,iu[0]]*S[:,iu[1]]]
    S=np.where(r.random((N,n))<.5,1.,-1.);lam=np.zeros(k);X=[];Y=[];b=None;ev=0
    while ev+N<=B:
        L=f(S);ev+=N;X.append(ft(S));Y.append(L);X=X[-(win//N):];Y=Y[-(win//N):]
        A=np.concatenate(X);y=np.concatenate(Y)
        b=1/y.std() if b is None else max(b,min(g*b,cap/max(L.std(),1e-12)))
        Ac=A-A.mean(0);yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(k),Ac.T@yc) if k<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        lam=.5*lam-.5*b*th
        W=np.zeros((n,n));W[iu]=lam[n:];W=W+W.T
        Wh=np.zeros((n,n));Wh[iu]=-th[n:];Wh=Wh+Wh.T       # the un-preconditioned Hebb direction
        S=develop(W,lam[:n],S.copy(),4,r)
    return W,Wh

def auc(score,label):
    s=score.ravel();l=label.ravel()
    o=np.argsort(s);rk=np.empty(len(s));rk[o]=np.arange(1,len(s)+1)
    # average ranks for ties
    u,inv,cnt=np.unique(s,return_inverse=True,return_counts=True)
    sums=np.bincount(inv,weights=rk);rk=(sums/cnt)[inv]
    npos=l.sum();nneg=len(l)-npos
    return float((rk[l>0].sum()-npos*(npos+1)/2)/(npos*nneg))

t0=time.time()
print("%-12s %7s %7s %9s   %s"%("problem","RA AUC","Hebb AUC","edges","note"))
for kind in sys.argv[1:]:
    n,A,J=truth(kind,2026)
    W,Wh=run(prob(kind,2026),12000,seed=0)
    iu=np.triu_indices(n,1)
    a1=auc(np.abs(W[iu]),A[iu]);a2=auc(np.abs(Wh[iu]),A[iu])
    note=""
    if J is not None:
        c=np.corrcoef(W[iu],J[iu])[0,1];note="corr(W,J) = %+.3f"%c
    print("%-12s %7.3f %7.3f %4d/%5d   %s"%(kind,a1,a2,int(A[iu].sum()),len(iu[0]),note),flush=True)
print("%.0fs  (AUC 0.5 = no structure recovered, 1.0 = perfect)"%(time.time()-t0))
