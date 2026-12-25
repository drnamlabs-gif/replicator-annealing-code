# exact enumeration check of the identity and of the step rule
import numpy as np, itertools
r=np.random.default_rng(0);worst=0;viol=0;tot=0;slack=1e9;rise1=0;big=0
for c in range(400):
    n=int(r.integers(3,7));X=np.array(list(itertools.product([-1.,1.],repeat=n)));iu=np.triu_indices(n,1)
    T=np.c_[X,X[:,iu[0]]*X[:,iu[1]]];k=T.shape[1];L=r.random(len(X))*r.choice([1,5]);beta=10**r.uniform(-1,1.3);lam=r.standard_normal(k)*r.choice([0,.3,1])
    P=lambda l:(lambda z:np.exp(z-z.max())/np.exp(z-z.max()).sum())(T@l)
    KL=lambda p,q:(p*np.log(p/q)).sum()
    U=lambda p:p@L+KL(p,np.ones(len(X))/len(X))/beta
    for a0 in (None,1.):
        l=lam.copy()
        for t in range(25):
            p=P(l);C=T-p@T;th=np.linalg.lstsq(np.sqrt(p)[:,None]*C,np.sqrt(p)*(L-p@L),rcond=None)[0];eps=L-p@L-C@th
            g=C@(l+beta*th);a=a0 or min(1/(1+3*np.e**2*beta*abs(eps).max()),1/max(np.abs(g).max(),1e-12))
            l2=(1-a)*l-a*beta*th
            if abs(l2).sum()>25:break
            q=P(l2);d=U(q)-U(p);J=KL(p,q)+KL(q,p);rhs=(-(1/a-1)*J-KL(p,q)+beta*(q@eps))/beta
            worst=max(worst,abs(d-rhs));
            if a0 is None:tot+=1;viol+=d>1e-12
            else:big+=1;rise1+=d>1e-12
            l=l2
print("identity max error %.1e | rule alpha: %d steps, increases %d | alpha=1: %d steps, increases %d"%(worst,tot,viol,big,rise1))
