import os
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np,time,itertools
from v2 import develop
def prob(kind,seed):
    r=np.random.default_rng(seed)
    if kind=='OneMax':n=50;t=np.where(r.random(n)<.5,1,-1);return n,lambda S:(S!=t).sum(1).astype(float),0.
    if kind=='LeadingOnes':
        n=30;t=np.where(r.random(n)<.5,1,-1);p=r.permutation(n);return n,lambda S:n-np.cumprod(S[:,p]==t[p],1).sum(1).astype(float),0.
    if kind=='SpinGlass2D':
        m=7;n=49;H=r.choice([-1,1],(m,m-1));V=r.choice([-1,1],(m-1,m))
        def f(S):
            G=S.reshape(-1,m,m);return -(G[:,:,:-1]*G[:,:,1:]*H).sum((1,2))-(G[:,:-1]*G[:,1:]*V).sum((1,2))*1.
        R=np.array(list(itertools.product([-1,1],repeat=m)));h=lambda i:-(R[:,:-1]*R[:,1:]*H[i]).sum(1)
        D=h(0)*1.
        for i in range(1,m):D=(D[:,None]-(R*V[i-1])@R.T).min(0)+h(i)
        return n,f,D.min()
    if kind in('SK','MaxCut'):
        n=48 if kind=='SK' else 40
        J=np.triu(r.standard_normal((n,n))/np.sqrt(n) if kind=='SK' else -1.*(r.random((n,n))<.5),1);J=J+J.T
        return n,lambda S:-.5*np.einsum('ij,ij->i',S@J,S),None
    if kind=='Trap5':
        n=40;p=r.permutation(n).reshape(-1,5)
        def f(S):u=(S[:,p]>0).sum(2);return np.where(u==5,0,1+u).sum(1).astype(float)
        return n,f,0.
    n=40;K=3;nb=np.array([np.r_[i,r.choice(np.delete(np.arange(n),i),K,False)] for i in range(n)]);T=r.random((n,16));pw=2**np.arange(4)
    return n,lambda S:n-T[np.arange(n),((S[:,nb]>0)@pw)].sum(1),None
def evo(pb,B,alpha=.5,N=300,g=1.3,ridge=.05,win=4000,seed=0):
    n,f,_=pb;r=np.random.default_rng(seed);S=np.where(r.random((N,n))<.5,1.,-1.);iu=np.triu_indices(n,1);k=n+len(iu[0]);lam=np.zeros(k);X=[];Y=[];b=None;best=1e9;at=0;ev=0
    while ev+N<=B:
        L=f(S);i=L.argmin()
        if L[i]<best-1e-9:best=L[i];at=ev+i+1
        ev+=N;X.append(np.c_[S,S[:,iu[0]]*S[:,iu[1]]]);Y.append(L);X=X[-(win//N):];Y=Y[-(win//N):];A=np.concatenate(X);y=np.concatenate(Y)
        b=1/y.std() if b is None else b*g
        A=A-A.mean(0);y=y-y.mean();rd=ridge*len(A)
        th=np.linalg.solve(A.T@A+rd*np.eye(k),A.T@y) if k<=len(A) else A.T@np.linalg.solve(A@A.T+rd*np.eye(len(A)),y)
        lam=(1-alpha)*lam-alpha*b*th;W=np.zeros((n,n));W[iu]=lam[n:];W=W+W.T
        S=develop(W,lam[:n],S.copy(),4,r)
    return best,at
def sa(pb,B,ln=3000,seed=0):
    n,f,_=pb;r=np.random.default_rng(seed);best=1e9;at=0;ev=0;t0=np.std(f(np.where(r.random((200,n))<.5,1.,-1.)))
    while ev<B:
        s=np.where(r.random((1,n))<.5,1.,-1.);L=f(s)[0];ev+=1
        for t in range(min(ln,B-ev)):
            T=t0*.02**(t/ln);i=r.integers(n);s[0,i]*=-1;L2=f(s)[0];ev+=1
            if L2<=L or r.random()<np.exp((L-L2)/T):
                L=L2
                if L<best-1e-9:best=L;at=ev
            else:s[0,i]*=-1
    return best,at
if __name__!="__main__":raise SystemExit
B=12000;t0=time.time()
for kind in('MaxCut','NK','Trap5'):
    pb=prob(kind,2026);e=evo(pb,B);e0=evo(pb,B,ridge=1e-6);s=sa(pb,B)
    ref=pb[2] if pb[2] is not None else min(e[0],e0[0],s[0],sa(pb,60000,20000,9)[0])
    print("%-12s %-10s ref %.3f | evo gap %.3f @%d | evo ridge~0 gap %.3f @%d | SA gap %.3f @%d  (%.0fs)"%(kind,"exact" if pb[2] is not None else "best-known",ref,e[0]-ref,e[1],e0[0]-ref,e0[1],s[0]-ref,s[1],time.time()-t0),flush=True)
