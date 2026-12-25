import numpy as np
from cont import feats,grad,step,KL
XX=np.array([[0,0],[0,1],[1,0],[1,1.]])*2-1;T=np.array([0,1,1,0.])
def net(P,act):
    H=np.einsum('nij,kj->nki',P[:,:4].reshape(-1,2,2),XX)+P[:,None,4:6];H=np.tanh(H) if act=='tanh' else np.where(H>0,1.,-1.)
    return 1/(1+np.exp(-np.clip((H*P[:,None,6:8]).sum(2)+P[:,8:9],-60,60))),H
L_=lambda act:lambda P:((net(P,act)[0]-T)**2).mean(1)
ok=lambda m,act:bool((((net(m[None],act)[0][0]>.5)*1.)==T).all())
def big(act,m0,N=60000,G=60,s0=1.5,seed=0):   # near-infinite population, paired samples, Armijo backtracking
    r=np.random.default_rng(seed);f=L_(act);d=9;m=m0.copy();L0=np.eye(d)/s0**2;La=L0.copy();mm=m.copy();b=None;up=0;tr=[];mx=-9
    for t in range(G):
        Z=r.standard_normal((N//2,d));Z=np.r_[Z,-Z];A=np.linalg.cholesky(np.linalg.inv(La));L=f(m+Z@A.T);sd=L.std();b=1/sd if b is None else max(b,min(1.3*b,6/sd))
        g,H,e=grad(Z,L,np.ones(N)/N);U=L.mean()+KL(m,La,mm,L0)/b;tr.append((t,b,L.mean(),U,1-(e@e/N)/sd**2,ok(m,act)));a=.5
        while a>1e-6:
            q=step(m,La,A,g,H,b,a,mm,L0)
            if q is not None:
                B=np.linalg.cholesky(np.linalg.inv(q[1]));L2=f(q[0]+Z@B.T);dU=L2.mean()-L.mean()+(KL(*q,mm,L0)-KL(m,La,mm,L0))/b;se=(L2-L).std()/N**.5
                if dU<=0:break
            a/=2
        else:break
        mx=max(mx,(dU)/se);m,La=q
    return tr,m,mx
def small(act,m0,seed,N=150,B=30000,s0=1.5):
    r=np.random.default_rng(seed);f=L_(act);d=9;m=m0.copy();L0=np.eye(d)/s0**2;La=L0.copy();mm=m.copy();b=None;ev=0;first=None
    while ev+N<=B:
        C=np.linalg.inv(La);A=np.linalg.cholesky((C+C.T)/2);Z=r.standard_normal((N,d));P=m+Z@A.T;L=f(P);i=np.nonzero(L<1/16)[0]
        if first is None and len(i):first=ev+i[0]+1
        ev+=N;sd=L.std()
        if L.mean()<.001 or sd<1e-9:break
        b=1/sd if b is None else max(b,min(1.3*b,6/sd));g,H,e=grad(Z,L,np.ones(N)/N);a=min(.5,1/(1+b*e.std()*np.sqrt(N/(N-55))))
        for _ in range(60):
            q=step(m,La,A,g,H,b,a,mm,L0)
            if q is not None and np.linalg.eigvalsh(A.T@q[1]@A)[0]>.3:break
            a/=2
        m,La=q
    return ok(m,act),L.mean(),ev,first
def bp(m0,opt,lr,it=5000):
    p=m0.copy();M=V=0
    for t in range(1,it+1):
        y,H=net(p[None],'tanh');y=y[0];H=H[0];l=((y-T)**2).mean()
        if l<.001:break
        dz=2*(y-T)/4*y*(1-y);dh=dz[:,None]*p[6:8]*(1-H**2);g=np.r_[(dh.T@XX).ravel(),dh.sum(0),H.T@dz,dz.sum()]
        if opt=='gd':p=p-lr*g
        else:M=.9*M+.1*g;V=.999*V+.001*g*g;p=p-lr*(M/(1-.9**t))/(np.sqrt(V/(1-.999**t))+1e-8)
    return ok(p,'tanh'),l,t
R=[np.random.default_rng(100+s).standard_normal(9) for s in range(10)]
for act in('tanh','step'):
    tr,m,mx=big(act,R[0]);print("near-infinite",act,"accepted-step worst z of dU %.1f"%mx)
    for q in tr[::8]+[tr[-1]]:print("   t%2d beta %.3g EL %.4f U %.4f R2 %.2f mean-net solves %s"%q)
    if act=='tanh':
        y,H=net(m[None],act);print("   outputs",y[0].round(3),"hidden",H[0].round(2).tolist())
    v=[small(act,R[s],s) for s in range(10)];print("small pop N=150",act,"solved %d/10"%sum(x[0] for x in v),"median evals to stop",np.median([x[2] for x in v]),"first solver found @",np.median([x[3] or 1e9 for x in v]),"final mean losses",[round(x[1],4) for x in v],flush=True)
for o,lr in(('gd',1.),('gd',5.),('adam',.05)):
    v=[bp(p,o,lr) for p in R];print(o,lr,"solved %d/10"%sum(x[0] for x in v),"median steps",np.median([x[2] for x in v]))
r=np.random.default_rng(5);P=r.standard_normal((200000,9))*1.8;print("random draw solves XOR (L<1/16) with prob",(L_('tanh')(P)<1/16).mean())
