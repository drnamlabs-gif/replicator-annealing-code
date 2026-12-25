# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Exact-dynamics checks of the four convergence claims of Section IV-D.
import itertools,numpy as np
rng=np.random.default_rng(7)

def enum(n):
    X=np.array(list(itertools.product([-1.,1.],repeat=n)))
    iu=np.triu_indices(n,1)
    T=np.c_[X,X[:,iu[0]]*X[:,iu[1]]]
    return X,T

def moments(lam,T):
    w=T@lam; w-=w.max(); p=np.exp(w); p/=p.sum()
    mu=p@T; C=(T-mu).T@((T-mu)*p[:,None])
    return p,mu,C

def theta_exact(p,mu,C,T,L):
    return np.linalg.solve(C+1e-12*np.eye(len(mu)),(T-mu).T@((L-p@L)*p))

print("=== Claims 2 and 3: epsilon=0 gives linear rate (1-alpha), independent of conditioning ===")
for n,alpha,beta,scale in [(6,.3,1.5,1.),(6,.5,2.0,1.),(7,.2,1.0,1.),(6,.5,2.0,50.)]:
    X,T=enum(n);k=T.shape[1]
    th_star=rng.normal(size=k)*np.r_[np.ones(n),scale*np.ones(k-n)]  # scale -> conditioning
    L=T@th_star                                   # exactly affine in T  => epsilon == 0
    lam0=rng.normal(size=k)*.3
    lam_inf=lam0-beta*th_star                     # predicted Gibbs parameter
    lam=lam0.copy();errs=[]
    for t in range(60):
        p,mu,C=moments(lam,T)
        th=theta_exact(p,mu,C,T,L)
        errs.append(np.linalg.norm(lam-lam_inf))
        lam=(1-alpha)*lam+alpha*(lam0-beta*th)
    e=np.array(errs);r=e[1:]/np.maximum(e[:-1],1e-300)
    # exact Gibbs check
    w=-beta*L+T@lam0; w-=w.max(); pg=np.exp(w); pg/=pg.sum()
    _,mu_inf,_=moments(lam_inf,T)
    print("  n=%d a=%.1f b=%.1f cond-scale=%4.0f | theta err %.2e | rate %.6f vs 1-a=%.6f | Gibbs match %.2e"%(
        n,alpha,beta,scale,np.max(np.abs(th-th_star)),np.median(r[5:40]),1-alpha,
        np.abs(pg@T-mu_inf).max()))

print("\n=== Claim 4: moving optimum, lag <= v/alpha ===")
for alpha,v in [(.5,.05),(.3,.05),(.2,.02),(.5,.2)]:
    k=12;lam=np.zeros(k);lamstar=np.zeros(k);lags=[]
    d=rng.normal(size=k);d/=np.linalg.norm(d)
    for t in range(4000):
        lamstar=lamstar+v*d                      # moves exactly v per step
        lam=(1-alpha)*lam+alpha*lamstar
        if t>2000: lags.append(np.linalg.norm(lam-lamstar))
    print("  alpha=%.1f v=%.2f | limsup lag %.6f | bound v/alpha %.6f | holds %s"%(
        alpha,v,max(lags),v/alpha,max(lags)<=v/alpha+1e-9))

print("\n=== Claim 1: average squared gradient is O(1/T) (non-affine loss, epsilon != 0) ===")
n=6;X,T=enum(n);k=T.shape[1]
for alpha,beta in [(.3,1.0),(.2,1.5)]:
    L=np.prod(X[:,:3],axis=1)+.5*np.prod(X[:,2:5],axis=1)   # 3-way terms: not in the family
    lam0=np.zeros(k);lam=lam0.copy();g2=[]
    for t in range(400):
        p,mu,C=moments(lam,T)
        th=theta_exact(p,mu,C,T,L)
        g=lam0-lam-beta*th
        g2.append(float(g@C@g))
        lam=(1-alpha)*lam+alpha*(lam0-beta*th)
    g2=np.array(g2);run=np.cumsum(g2)/np.arange(1,len(g2)+1)
    print("  a=%.1f b=%.1f | mean g^2 at T=100 %.3e, T=400 %.3e | ratio %.2f (O(1/T) predicts ~4)"%(
        alpha,beta,run[99],run[-1],run[99]/max(run[-1],1e-300)))
