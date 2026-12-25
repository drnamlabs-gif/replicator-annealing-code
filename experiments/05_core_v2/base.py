# Baselines for binary landscapes. Honest evaluation counting; best-so-far trace vs evaluations.
import numpy as np
from v2 import develop

class Rec:
    def __init__(s,B):s.B=B;s.ev=0;s.best=np.inf;s.tr=[]
    def add(s,L):
        n=len(np.atleast_1d(L))
        for v in np.atleast_1d(L):
            s.ev+=1
            if v<s.best:s.best=v
            s.tr.append(s.best)
        return s.ev<s.B
    def done(s):return s.ev>=s.B

def umda(f,n,B,N,seed):
    r=np.random.default_rng(seed);R=Rec(B);p=np.full(n,.5)
    while not R.done():
        S=np.where(r.random((N,n))<p,1.,-1.);L=f(S);R.add(L)
        sel=S[np.argsort(L)[:max(2,N//2)]];p=np.clip((sel>0).mean(0),1/n,1-1/n)
    return R

def pbil(f,n,B,N,seed,lr=.15,mut=.02,ms=.05):
    r=np.random.default_rng(seed);R=Rec(B);p=np.full(n,.5)
    while not R.done():
        S=np.where(r.random((N,n))<p,1.,-1.);L=f(S);R.add(L)
        b=(S[L.argmin()]>0).astype(float);p=(1-lr)*p+lr*b
        m=r.random(n)<mut;p[m]=(1-ms)*p[m]+ms*r.random(m.sum());p=np.clip(p,1/n,1-1/n)
    return R

def ga2pt(f,n,B,N,seed,pc=.9,tour=3):
    r=np.random.default_rng(seed);R=Rec(B);pm=1./n
    P=np.where(r.random((N,n))<.5,1.,-1.);L=f(P);R.add(L)
    while not R.done():
        idx=r.integers(0,N,(N,tour));win=idx[np.arange(N),L[idx].argmin(1)];Q=P[win].copy()
        for i in range(0,N-1,2):
            if r.random()<pc:
                a,b=sorted(r.integers(0,n+1,2))
                Q[i,a:b],Q[i+1,a:b]=Q[i+1,a:b].copy(),Q[i,a:b].copy()
        Q*=np.where(r.random((N,n))<pm,-1.,1.)
        LQ=f(Q);R.add(LQ)
        A=np.r_[P,Q];LA=np.r_[L,LQ];o=np.argsort(LA)[:N];P=A[o];L=LA[o]
    return R

def sa(f,n,B,seed,ln=3000):
    r=np.random.default_rng(seed);R=Rec(B)
    t0=np.std(f(np.where(r.random((200,n))<.5,1.,-1.)))
    while not R.done():
        s=np.where(r.random((1,n))<.5,1.,-1.);L=f(s)[0];R.add(L)
        for t in range(ln):
            if R.done():break
            T=max(t0*.02**(t/ln),1e-12);i=r.integers(n);s[0,i]*=-1;L2=f(s)[0];R.add(L2)
            if L2<=L or r.random()<np.exp((L-L2)/T):L=L2
            else:s[0,i]*=-1
    return R

def _linkage_tree(P,r):
    # UPGMA on negative pairwise mutual information of the binary population
    N,n=P.shape;X=(P>0).astype(float)
    p1=X.mean(0);p1=np.clip(p1,1e-9,1-1e-9)
    J=(X.T@X)/N                                  # P(xi=1,xj=1)
    def H(p):return -(p*np.log(p)+(1-p)*np.log(1-p))
    MI=np.zeros((n,n))
    for i in range(n):
        for j in range(i+1,n):
            a=J[i,j];b=p1[i]-a;c=p1[j]-a;d=1-a-b-c
            t=np.array([a,b,c,d]);t=np.clip(t,1e-9,1)
            MI[i,j]=MI[j,i]=(t*np.log(t/np.array([p1[i]*p1[j],p1[i]*(1-p1[j]),
                                                  (1-p1[i])*p1[j],(1-p1[i])*(1-p1[j])]))).sum()
    cl={i:[i] for i in range(n)};D={}
    for i in range(n):
        for j in range(i+1,n):D[(i,j)]=MI[i,j]
    subs=[[i] for i in range(n)];nxt=n;act=list(range(n))
    while len(act)>1:
        bi=bj=None;bv=-np.inf
        for ii in range(len(act)):
            for jj in range(ii+1,len(act)):
                a,b=act[ii],act[jj];v=D.get((min(a,b),max(a,b)),0.)
                if v>bv:bv=v;bi,bj=a,b
        m=cl[bi]+cl[bj];cl[nxt]=m;subs.append(m)
        for a in act:
            if a in (bi,bj):continue
            va=D.get((min(a,bi),max(a,bi)),0.);vb=D.get((min(a,bj),max(a,bj)),0.)
            D[(min(a,nxt),max(a,nxt))]=(va*len(cl[bi])+vb*len(cl[bj]))/len(m)
        act=[a for a in act if a not in (bi,bj)]+[nxt];nxt+=1
    return [s for s in subs if 0<len(s)<n]

def ltgomea(f,n,B,N,seed):
    r=np.random.default_rng(seed);R=Rec(B)
    P=np.where(r.random((N,n))<.5,1.,-1.);L=f(P);R.add(L)
    while not R.done():
        F=_linkage_tree(P,r);Pn=P.copy();Ln=L.copy()
        for i in range(N):
            if R.done():break
            for s in F:
                if R.done():break
                d=r.integers(N)
                if np.array_equal(Pn[i,s],P[d,s]):continue
                cand=Pn[i].copy();cand[s]=P[d,s]
                lc=f(cand[None])[0];R.add(lc)
                if lc<=Ln[i]:Pn[i]=cand;Ln[i]=lc
        if np.array_equal(Pn,P):break
        P,L=Pn,Ln
    return R
