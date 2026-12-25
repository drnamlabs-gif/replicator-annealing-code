"""Baselines, batched over runs (first axis). Every method knows only N(0,S0^2 I) (point methods start at its mean 0)."""
import numpy as np,cma
from probs import S0
class Rec:
    def __init__(s,R):s.b=np.full(R,np.inf);s.h=np.full(R,np.nan)
    def __call__(s,f,ev):s.b=np.fmin(s.b,f);s.h=np.where(np.isnan(s.h)&(s.b<1e-6),ev,s.h)
def f1(P,x):return P.f(x[:,None])[:,0]
def random_search(P,B,seed):
    r=np.random.default_rng([seed,1]);k=Rec(P.R)
    for t in range(0,B,500):k(P.f(S0*r.standard_normal((P.R,500,P.d))).min(1),t+500)
    return k.b,k.h
def es11(P,B,seed,s0,damp):
    """(1+1)-ES, 1/5 rule: success sigma*=e^{.8/D}, failure sigma*=e^{-.2/D}"""
    r=np.random.default_rng([seed,2]);x=np.zeros((P.R,P.d));f=f1(P,x);k=Rec(P.R);k(f,1);s=np.broadcast_to(np.asarray(s0,float),P.R).copy();D=damp*np.sqrt(P.d+1)
    for t in range(2,B+1):
        y=x+s[:,None]*r.standard_normal(x.shape);g=f1(P,y);a=g<=f
        x=np.where(a[:,None],y,x);f=np.where(a,g,f);s=s*np.exp((a-.2)/D);k(f,t)
    return k.b,k.h
def sa(P,B,seed,T0,T1):
    """continuous SA, geometric cooling T0->T1, Gaussian proposals with step adapted to 25% acceptance"""
    r=np.random.default_rng([seed,3]);x=np.zeros((P.R,P.d));f=f1(P,x);k=Rec(P.R);k(f,1);s=np.ones(P.R);T0=np.broadcast_to(T0,P.R);T1=np.broadcast_to(T1,P.R)
    for t in range(2,B+1):
        T=T0*(T1/T0)**(t/B);y=x+s[:,None]*r.standard_normal(x.shape);g=f1(P,y);a=np.log(r.random(P.R))<(f-g)/T
        x=np.where(a[:,None],y,x);f=np.where(a,g,f);s=np.minimum(s*np.exp((a-.25)/np.sqrt(P.d+1)),2*S0);k(f,t)
    return k.b,k.h
def de(P,B,seed,NP,strat,CR):
    r=np.random.default_rng([seed,4]);R,d=P.R,P.d;x=S0*r.standard_normal((R,NP,d));f=P.f(x);k=Rec(R);k(f.min(1),NP);ii=np.arange(R)[:,None]
    for t in range(1,B//NP):
        p=r.random((R,NP,NP));p[:,np.arange(NP),np.arange(NP)]=2;p=np.argpartition(p,3,-1)[...,:3]
        F=r.uniform(.5,.9,(R,NP,1));base=x[ii,p[...,0]] if strat=="rand" else np.broadcast_to(x[np.arange(R),f.argmin(1)][:,None],x.shape)
        v=base+F*(x[ii,p[...,1]]-x[ii,p[...,2]]);m=r.random(x.shape)<CR;m|=np.arange(d)==r.integers(0,d,(R,NP,1))
        u=np.where(m,v,x);g=P.f(u);a=g<=f;x=np.where(a[...,None],u,x);f=np.where(a,g,f);k(f.min(1),(t+1)*NP)
    return k.b,k.h
def cmaes(P,B,seed,s0,mult,diag=False):
    bb,hh=[],[]
    for i in range(P.R):
        p=P.sub([i]);d=P.d
        es=cma.CMAEvolutionStrategy(np.zeros(d),s0,{'CMA_diagonal':diag,'popsize':int(mult*(4+int(3*np.log(d)))),'verbose':-9,'seed':1000*seed+i+1,'maxfevals':B,'tolfun':0,'tolx':0,'tolfunhist':0,'tolstagnation':10**9,'tolflatfitness':10**9,'tolfacupx':1e30,'tolconditioncov':1e30})
        b=np.inf;h=np.nan;ev=0
        while ev+es.popsize<=B:
            X=np.array(es.ask());f=p.f(X[None])[0];es.tell(X,f.tolist());ev+=len(f);b=min(b,f.min())
            if np.isnan(h) and b<1e-6:h=ev
            if b<1e-14:break          # solved to machine-level; stop early to save compute
        bb.append(b);hh.append(h)
    return np.array(bb),np.array(hh)
def gd(P,B,seed,lr,adam=False,cosine=0,ratio=3):
    """one gradient charged as `ratio` function evaluations; best over iterates (its f is a by-product of the gradient)"""
    n=B//ratio;x=np.zeros((P.R,P.d));k=Rec(P.R);m=v=0*x;lr=np.broadcast_to(lr,P.R)[:,None];cosine=np.broadcast_to(cosine,P.R)[:,None]
    with np.errstate(all="ignore"):
        for t in range(1,n+1):
            k(f1(P,x),ratio*t);g=P.g(x);e=lr*np.where(cosine,.5+.5*np.cos(np.pi*t/n),1)
            if adam:m=.9*m+.1*g;v=.999*v+.001*g*g;x=x-e*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-12)
            else:x=x-e*g
        k(f1(P,x),B)
    return k.b,k.h
