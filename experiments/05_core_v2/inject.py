import sys,numpy as np,time
from multiprocessing import Pool
exec(open('xor.py').read().split("R=[np.random")[0])
f=L_('tanh');K=55
def go(a_):
    st,seed,N,neq,shuffle=a_   # neq: inject regression noise of a population of size neq
    m0=np.random.default_rng(100+st).standard_normal(9);r=np.random.default_rng(seed);d=9;m=m0.copy();L0=np.eye(d)/1.5**2;La=L0.copy();mm=m.copy();b=None
    for t in range(200):
        C=np.linalg.inv(La);A=np.linalg.cholesky((C+C.T)/2);Z=r.standard_normal((N,d));L=f(m+Z@A.T);sd=L.std()
        if L.mean()<.001 or sd<1e-9:break
        b=1/sd if b is None else max(b,min(1.3*b,6/sd))
        F,i,j=feats(Z);G=F.T@F/N;th=np.linalg.solve(G+1e-9*np.eye(K),F.T@L/N);e=L-F@th;s=np.sqrt(e@e/(N-K));a=min(.5,1/(1+b*s))
        if neq:th=th+s/np.sqrt(neq-K-1)*np.linalg.solve(np.linalg.cholesky(G+1e-9*np.eye(K)).T,r.standard_normal(K))
        H=np.zeros((d,d));H[i,j]=th[1+d:];H=H+H.T;g=th[1:1+d]
        for _ in range(40):
            q=step(m,La,A,g,H,b,a,mm,L0)
            if q is not None and np.linalg.eigvalsh(A.T@q[1]@A)[0]>.3:m,La=q;break
            a/=2
    return ok(m,'tanh')
if __name__=="__main__":
    t0=time.time()
    with Pool(2) as p:
        sc=p.map(go,[(s,5000+s,6000,0,0) for s in range(20,80)]);hard=[s for s,x in zip(range(20,80),sc) if not x];print("screen: large pop stuck on %d/60 new starts:"%len(hard),hard,"%.0fs"%(time.time()-t0),flush=True)
        hard=hard[:8];S=10
        for nm,N,q in(("large 6000, no noise",6000,0),("small 150",150,0),("large + noise of 150",6000,150),("large + noise of 400",6000,400),("large + noise of 1500",6000,1500)):
            v=np.array(p.map(go,[(s,9000+k,N,q,0) for s in hard for k in range(S)])).reshape(len(hard),S).sum(1);print("%-24s solved %d/%d per start %s %.0fs"%(nm,v.sum(),len(hard)*S,v.tolist(),time.time()-t0),flush=True)
        easy=[s for s in range(20,80) if s not in hard][:20]
        for nm,N,q in(("EASY large no noise",6000,0),("EASY large + noise 150",6000,150)):print(nm,sum(p.map(go,[(s,7000,N,q,0) for s in easy])),"/20",flush=True)
