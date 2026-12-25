"""Replicator Annealing, Gaussian family. All selection weights are exp(-b L), hence nonnegative."""
import numpy as np
from probs import S0
def lw(b,L): a=-b[:,None]*L;a=a-a.max(1,keepdims=True);w=np.exp(a);return w/w.sum(1,keepdims=True)
def ess(b,L): return 1/(lw(b,L)**2).sum(1)
def pick_b(L,b,target,grow,mono=True):
    """largest b in [b_prev, grow*b_prev] with ESS>=target; if even b_prev violates it, keep b_prev (mono) or lower it (free)"""
    lo=np.log(b) if mono else np.log(b)-np.log(grow)*4
    hi=np.log(b)+np.log(grow)
    top=ess(np.exp(hi),L)>=target; l,h=lo.copy(),hi.copy()
    for _ in range(25):
        m=(l+h)/2;ok=ess(np.exp(m),L)>=target;l=np.where(ok,m,l);h=np.where(ok,h,m)
    flat=(L.max(1)-L.min(1))<=0          # no selection differential: leave b alone
    return np.where(flat,b,np.exp(np.where(top,hi,l)))
def ra(P,B,seed,N,rho,alpha,cov="full",mono=True,c0=0.,cdecay=1.,bc=True,grow=2.,trace=None):
    R,d=P.R,P.d;rng=np.random.default_rng([seed,5]);m=np.zeros((R,d));m0=m.copy();I=np.eye(d)
    S=np.tile(S0**2*I,(R,1,1)) if cov=="full" else np.full((R,d),S0**2);S_0=S.copy()
    best=np.full(R,np.inf);hit=np.full(R,np.nan);b=None;c=c0;viol=0;ev=0;T=B//N
    for t in range(T):
        z=rng.standard_normal((R,N,d))
        if cov=="full":
            try:C=np.linalg.cholesky(S)
            except np.linalg.LinAlgError:
                w_,V=np.linalg.eigh(S);C=V*np.sqrt(np.maximum(w_,1e-300))[:,None,:]
            x=m[:,None]+z@C.transpose(0,2,1)
        else:x=m[:,None]+z*np.sqrt(S)[:,None]
        L=P.f(x);ev+=N;best=np.minimum(best,L.min(1));hit=np.where(np.isnan(hit)&(best<1e-6),ev,hit)
        if b is None:                       # start: essentially neutral, then jump straight to the ESS target
            b=1e-3/np.maximum(L.std(1),1e-300);b=pick_b(L,b,rho*N,1e6)
        else:b=pick_b(L,b,rho*N,grow,mono)
        w=lw(b,L);e=1/(w*w).sum(1);viol+=(e<.5*rho*N).mean()
        mq=(w[...,None]*x).sum(1);D=x-mq[:,None];f=1/(1-np.minimum(1/e,.9)) if bc else np.ones(R)
        a0,aq,ac=1-alpha,alpha/(1+c),alpha*c/(1+c)
        mn=a0*m+aq*mq+ac*m0                 # pooled mean; pooled covariance = within + between components
        if cov=="full":
            Sq=(w[...,None]*D).transpose(0,2,1)@D*f[:,None,None];o=lambda u:u[:,:,None]*u[:,None]
            S=a0*(S+o(m-mn))+aq*(Sq+o(mq-mn))+ac*(S_0+o(m0-mn));S=(S+S.transpose(0,2,1))/2
        else:
            Sq=(w[...,None]*D*D).sum(1)*f[:,None];S=a0*(S+(m-mn)**2)+aq*(Sq+(mq-mn)**2)+ac*(S_0+(m0-mn)**2)
        S=S+(1e-30*I if cov=="full" else 1e-30)
        m=mn;c*=cdecay
        if trace is not None:trace.append((ev,np.median(best),np.median(P.f(m[:,None])[:,0]),np.median(np.sqrt(np.trace(S,axis1=1,axis2=2)/d if cov=="full" else S.mean(1))),np.median(b),np.median(e)/N))
    return np.minimum(best,P.f(m[:,None])[:,0]),hit,viol/T
