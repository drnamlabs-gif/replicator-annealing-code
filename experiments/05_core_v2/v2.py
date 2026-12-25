import os
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np,sys,time
def prob(kind,seed):
    r=np.random.default_rng(seed)
    if kind=='SK':
        n=48;J=np.triu(r.standard_normal((n,n)),1);J=(J+J.T)/np.sqrt(n);return n,lambda S:-.5*np.einsum('ij,ij->i',S@J,S)
    if kind=='trap':
        n=40;p=r.permutation(n).reshape(-1,5)
        def f(S):
            u=(S[:,p]>0).sum(2);return np.where(u==5,0,1+u).sum(1).astype(float)
        return n,f
    n=40;K=3;nb=np.array([np.r_[i,r.choice(np.delete(np.arange(n),i),K,False)] for i in range(n)]);T=r.random((n,2**(K+1)));pw=2**np.arange(K+1)
    return n,lambda S:n-T[np.arange(n),((S[:,nb]>0)@pw)].sum(1)
def develop(W,h,S,k,r):
    N,n=S.shape
    for _ in range(k):
        for i in r.permutation(n):
            S[:,i]=np.where(r.random(N)<1/(1+np.exp(np.clip(-2*(S@W[:,i]+h[i]),-50,50))),1.,-1.)
    return S
def run(kind,seed,rule,N,par,B,rs):
    n,f=prob(kind,seed);r=np.random.default_rng(rs);W=np.zeros((n,n));h=np.zeros(n);S=np.where(r.random((N,n))<.5,1.,-1.);iu=np.triu_indices(n,1)
    best=1e9;at=0;ev=0;X=[];Y=[];b=None
    while ev+N<=B:
        L=f(S);ev+=N
        if L.min()<best-1e-9:best=L.min();at=ev
        lo,hi=0,1e6;z=L-L.min()
        for _ in range(40):
            m=(lo+hi)/2;w=np.exp(-m*z)
            if w.sum()**2/(w@w)>.4*N:lo=m
            else:hi=m
        w=np.exp(-lo*z);w/=w.sum()
        if rule=='hebb':
            W+=par*((S*w[:,None]).T@S-S.T@S/N);np.fill_diagonal(W,0);h+=par*(w@S-S.mean(0))
        elif rule=='genes':h+=par*(w@S-S.mean(0))
        else: # Lande-Arnold regression on recent individuals
            X.append(np.c_[S,S[:,iu[0]]*S[:,iu[1]]]);Y.append(L);X=X[-max(1,4000//N):];Y=Y[-max(1,4000//N):]
            A=np.concatenate(X);y=np.concatenate(Y)
            if b is None:b=1/y.std()
            else:b*=par
            mu=A.mean(0);A=A-mu;yy=y-y.mean();lam=.05*len(A)
            th=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@yy) if A.shape[1]<=len(A) else A.T@np.linalg.solve(A@A.T+lam*np.eye(len(A)),yy)
            h=-b*th[:n];W=np.zeros((n,n));W[iu]=-b*th[n:];W=W+W.T
        S=S[r.choice(N,N,p=w)];S=develop(W,h,S,3,r)
    return best,at
def sa(kind,seed,ln,t0,B,rs):
    n,f=prob(kind,seed);r=np.random.default_rng(rs);best=1e9;at=0;ev=0
    while ev<B:
        s=np.where(r.random((1,n))<.5,1.,-1.);L=f(s)[0];ev+=1
        for t in range(min(ln,B-ev)):
            T=t0*(.02)**(t/ln);i=r.integers(n);s[0,i]*=-1;L2=f(s)[0];ev+=1
            if L2<=L or r.random()<np.exp((L-L2)/T):
                L=L2
                if L<best-1e-9:best=L;at=ev
            else:s[0,i]*=-1
    return best,at
if __name__=="__main__":
    B=12000;t0=time.time()
    for kind in('SK','NK','trap'):
        cf={'SA':[(l,t) for l in(1000,4000,12000) for t in(.5,2)],'genes':[(200,.3),(200,1),(500,1)],'hebb':[(200,.03),(200,.1),(500,.1),(500,.3)],'LA':[(200,1.1),(200,1.3),(500,1.3)]}
        go=lambda a,c,s,k:sa(kind,s,c[0],c[1],B,k) if a=='SA' else run(kind,s,a,c[0],c[1],B,k)
        ch={}
        for a in cf:
            sc=[np.mean([go(a,c,s,s)[0] for s in(900,901,902)]) for c in cf[a]];ch[a]=cf[a][int(np.argmin(sc))]
        res={a:[go(a,ch[a],s,50+s) for s in range(10)] for a in cf}
        ref=[0. if kind=='trap' else min([res[a][s][0] for a in cf]+[sa(kind,s,40000,1.,40000,7)[0]]) for s in range(10)]
        for a in cf:
            g=np.array([res[a][s][0]-ref[s] for s in range(10)]);print(kind,a,ch[a],"gap med %.3f mean %.3f hit %d/10 evals-at-best med %.0f"%(np.median(g),g.mean(),(g<1e-6).sum(),np.median([x[1] for x in res[a]])),"%.0fs"%(time.time()-t0),flush=True)
