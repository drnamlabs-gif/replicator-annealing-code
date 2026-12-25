import numpy as np
S0=3.0   # initial distribution everywhere: N(0, S0^2 I); optimum x* ~ U[-3,3]^d with ||x*||_inf>=1, per seed
PROBS=["sphere","ellipsoid","rosenbrock","rastrigin","ackley","step"]
class Prob:
    """batch of R instances (one per seed). f: (R,N,d)->(R,N); all losses >=0 with min 0 at xs"""
    def __init__(s,name,d,seeds):
        s.name,s.d,s.R=name,d,len(seeds);xs=[];Q=[]
        for k in seeds:
            r=np.random.default_rng([k,d,77]);xs.append(r.uniform(-3,3,d));Q.append(np.linalg.qr(r.standard_normal((d,d)))[0])
        s.xs=np.array(xs);s.Q=np.array(Q);s.D=10.**(6*np.arange(d)/(d-1))
    def sub(s,idx):
        o=object.__new__(Prob);o.name,o.d=s.name,s.d;o.xs,o.Q,o.D=s.xs[idx],s.Q[idx],s.D;o.R=len(o.xs);return o
    def f(s,x):
        z=x-s.xs[:,None];n=s.name;d=s.d
        if n=="sphere":return (z*z).sum(-1)
        if n=="ellipsoid":y=z@s.Q;return (y*y)@s.D
        if n=="rosenbrock":z=z+1;a=z[...,1:]-z[...,:-1]**2;return (100*a*a+(1-z[...,:-1])**2).sum(-1)
        if n=="rastrigin":return (z*z+10-10*np.cos(2*np.pi*z)).sum(-1)
        if n=="rot-rastrigin":z=z@s.Q;return (z*z+10-10*np.cos(2*np.pi*z)).sum(-1)   # non-separable; fairness check
        if n=="ackley":return np.maximum(0,-20*np.exp(-.2*np.sqrt((z*z).mean(-1)))-np.exp(np.cos(2*np.pi*z).mean(-1))+20+np.e)
        if n=="step":return (np.floor(4*z+.5)**2).sum(-1)/16   # piecewise constant, gradient 0 a.e.
    def g(s,x): # x (R,d)
        z=x-s.xs;n=s.name
        if n=="sphere":return 2*z
        if n=="ellipsoid":y=np.einsum('ri,rij->rj',z,s.Q);return 2*np.einsum('rj,rij->ri',y*s.D,s.Q)
        if n=="rosenbrock":
            z=z+1;a=z[:,1:]-z[:,:-1]**2;g=np.zeros_like(z);g[:,1:]+=200*a;g[:,:-1]+=-400*a*z[:,:-1]-2*(1-z[:,:-1]);return g
        if n=="rastrigin":return 2*z+20*np.pi*np.sin(2*np.pi*z)
        if n=="ackley":
            r=np.sqrt((z*z).mean(-1,keepdims=True))+1e-300;d=s.d
            return 4*np.exp(-.2*r)*z/(d*r)+np.exp(np.cos(2*np.pi*z).mean(-1,keepdims=True))*2*np.pi*np.sin(2*np.pi*z)/d
        return np.zeros_like(z)
if __name__=="__main__":
    for n in PROBS:
        P=Prob(n,10,[1,2]);x=np.random.default_rng(0).normal(size=(2,10));g=P.g(x);h=1e-6
        num=np.stack([(P.f((x+h*e)[:,None])-P.f((x-h*e)[:,None]))[:,0]/(2*h) for e in np.eye(10)],1)
        print(n,"f*",P.f(P.xs[:,None]).max(),"grad relerr",abs(g-num).max()/(abs(g).max()+1e-9))
