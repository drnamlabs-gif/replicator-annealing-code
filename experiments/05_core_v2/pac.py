import numpy as np,itertools
E0=np.e
def space(n):
    X=np.array(list(itertools.product([-1.,1.],repeat=n)));iu=np.triu_indices(n,1);return X,np.c_[X,X[:,iu[0]]*X[:,iu[1]]]
def nk(X,K,r):
    n=X.shape[1];L=np.zeros(len(X))
    for i in range(n):
        nb=np.r_[i,r.choice(np.delete(np.arange(n),i),K,False)];L+=r.random(2**(K+1))[((X[:,nb]>0)@(2**np.arange(K+1))).astype(int)]
    L=L/n;return L-L.min()
P=lambda T,l:(lambda z:np.exp(z-z.max())/np.exp(z-z.max()).sum())(T@l)
KL=lambda p,q:(p*np.log(p/q)).sum()
U=lambda p,L,b:p@L+(KL(p,np.full(len(p),1/len(p))))/b
def reg(p,T,L):
    C=T-p@T;s=np.sqrt(p);th=np.linalg.lstsq(s[:,None]*C,s*(L-p@L),rcond=None)[0];return th,C,L-p@L-C@th
def emp(p,T,L,N,r):
    c=r.multinomial(N,p);i=c>0;w=c[i]/N;C=T[i]-w@T[i];s=np.sqrt(w);return np.linalg.lstsq(s[:,None]*C,s*(L[i]-w@L[i]),rcond=1e-10)[0]
r=np.random.default_rng(0)
# (1) identity + one-generation inequality, theorem step rule
X,T=space(6);k=T.shape[1];idm=0;viol=0;tot=0;eta_ratio=[];slack=[]
for c in range(60):
    L=nk(X,int(r.integers(1,5)),r)*r.choice([1,4]);b=r.uniform(.5,8);l=r.standard_normal(k)*r.choice([0,.15,.3])
    for N in(100,400,2000):
        p=P(T,l);th,C,e=reg(p,T,L);Ch=emp(p,T,L,N,r);eta=Ch-th;eps=abs(e).max();gh=l+b*Ch;g=l+b*th
        a=min(.5,1/(1+6*E0**2*b*eps),1/abs(C@gh).max());q=P(T,l-a*gh);d=U(q,L,b)-U(p,L,b);J=KL(p,q)+KL(q,p)
        idm=max(idm,abs(b*d-(-(1/a-1)*J-KL(p,q)+b*(q@e)-b*eta@(q@T-p@T))));e2=p@(C@eta)**2;g2=p@(C@g)**2
        bd=-a*g2/(16*E0**2*b)+110*a*b*e2;tot+=1;viol+=d>bd+1e-12
        R=1+np.einsum('ij,jk,ik->i',C,np.linalg.inv((C*p[:,None]).T@C),C).max();eta_ratio.append(e2/(8*eps**2*(k+1+2*R*np.log(2/.05))/N) if N>=8*R*np.log(2*(k+1)/.05) else np.nan)
v=np.array(eta_ratio);print("identity err %.1e | generation bound violated %d/%d | regression bound: applicable %d, violated %d, max ratio %.3f"%(idm,viol,tot,np.isfinite(v).sum(),(v>1).sum(),np.nanmax(v)))
# (2) finite vs infinite after T generations, n=8
X,T=space(8);k=T.shape[1];Lnk=nk(X,3,np.random.default_rng(3));J=np.random.default_rng(4).standard_normal(k)/8;Lp=T@J;Lp-=Lp.min()
def traj(L,b,a,G,N=None,s=0):
    r=np.random.default_rng(s);l=np.zeros(k);u=[]
    for t in range(G):
        p=P(T,l);u.append(U(p,L,b));th=reg(p,T,L)[0] if N is None else emp(p,T,L,N,r);l=l-a*(l+b*th)
    return np.array(u)
out={}
for nm,L,b in(('NK',Lnk,20.),('pairwise',Lp,3.)):
    L=L/L.max();b=10.;inf=traj(L,b,.2,40);print(nm,"infinite U0 %.4f U_end %.4f"%(inf[0],inf[-1]));o=[]
    for N in(100,200,400,800,1600,3200,6400,12800):
        g=[traj(L,b,.2,40,N,s)[-1]-inf[-1] for s in range(12)];o.append((N,float(np.mean(g)),float(np.quantile(g,.9))));print("  N=%5d mean gap %.2e  N*gap %.3f"%(N,np.mean(g),N*np.mean(g)),flush=True)
    out[nm]=o
import json;json.dump(out,open('pac.json','w'))
