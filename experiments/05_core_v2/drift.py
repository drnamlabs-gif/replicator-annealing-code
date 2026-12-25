import sys,numpy as np,time
exec(open('xor.py').read().split("R=[np.random")[0])
def gradn(Z,L):
    F,i,j=feats(Z);G=F.T@F;th=np.linalg.solve(G+1e-9*len(Z)*np.eye(len(G)),F.T@L);d=Z.shape[1];H=np.zeros((d,d));H[i,j]=th[1+d:];return th[1:1+d],H+H.T,L-F@th
def go(act,m0,N,seed,rule,G=200,s0=1.5):
    r=np.random.default_rng(seed);f=L_(act);d=9;m=m0.copy();L0=np.eye(d)/s0**2;La=L0.copy();mm=m.copy();b=None;stall=0
    for t in range(G):
        C=np.linalg.inv(La);A=np.linalg.cholesky((C+C.T)/2);Z=r.standard_normal((N,d));L=f(m+Z@A.T);sd=L.std()
        if L.mean()<.001 or sd<1e-9:break
        b=1/sd if b is None else max(b,min(1.3*b,6/sd));g,H,e=gradn(Z,L)
        a=.5 if rule=='armijo' else min(.5,1/(1+b*e.std()*np.sqrt(N/(N-55))));done=False
        for _ in range(40):
            q=step(m,La,A,g,H,b,a,mm,L0)
            if q is not None:
                if rule=='armijo':
                    B=np.linalg.cholesky(np.linalg.inv(q[1]));done=(f(q[0]+Z@B.T)-L).mean()+(KL(*q,mm,L0)-KL(m,La,mm,L0))/b<=0
                else:done=np.linalg.eigvalsh(A.T@q[1]@A)[0]>.3
                if done:break
            a/=2
        if done:m,La=q
        elif rule=='armijo' and N>5000:break
    A=np.linalg.cholesky(np.linalg.inv(La));EL=f(m+np.random.default_rng(1).standard_normal((20000,d))@A.T).mean()
    return ok(m,act),EL,t+1
S=20;D=[np.random.default_rng(100+s).standard_normal(9) for s in range(S)];act,rule=sys.argv[1:3]
for N in map(int,sys.argv[3:]):
    t0=time.time();v=[go(act,p,N,s,rule) for s,p in enumerate(D)];e=np.array([x[1] for x in v])
    print("%s %s N=%d: mean-net solves %d/%d | pop loss<1/16: %d | median loss %.4f | start0 %.3f | %.0fs"%(act,rule,N,sum(x[0] for x in v),S,(e<1/16).sum(),np.median(e),e[0],time.time()-t0),flush=True)
