# exact infinite population checks of Theorem 7 (d=6) + quadratic condition-number test
import numpy as np, itertools
rng=np.random.default_rng(1)
S=lambda d:np.array(list(itertools.product([0,1],repeat=d)))
def product(r,X):
    m=r@X;return np.prod(np.where(X==1,m,1-m),1)
def tree(r,X):
    d=X.shape[1];O=np.stack([1-X,X],0).astype(float) # 2,n,d
    P=np.einsum('n,anj,bnk->jkab',r,O,O);m=np.einsum('n,anj->ja',r,O)
    Q=m[:,None,:,None]*m[None,:,None,:];MI=np.where(P>1e-300,P*np.log(np.maximum(P,1e-300)/np.maximum(Q,1e-300)),0).sum((2,3))
    inn=[0];p=m[0][X[:,0]].copy()
    while len(inn)<d:
        i,j=max(((i,j) for i in inn for j in range(d) if j not in inn),key=lambda e:MI[e]);inn.append(j)
        p*=P[i,j][X[:,i],X[:,j]]/np.maximum(m[i][X[:,i]],1e-300)
    return p/p.sum()
def run(L,X,f,b,T):
    p=np.ones(len(X))/len(X)
    for t in range(T):
        q=p*np.exp(-b*(L-L.min()));q/=q.sum();p=f(q,X)
        if p.max()>1-1e-9:break
    return p
d=6;X=S(d);R=200;ok={'product':0,'tree':0};w=0
for k in range(R):
    pm=rng.permutation(d);L=np.zeros(len(X))
    for i in range(1,d):L+=rng.normal(size=(2,2))[X[:,pm[i]],X[:,pm[rng.integers(i)]]]
    L-=L.min();p=np.ones(len(X))/len(X)
    for t in range(20):
        q=p*np.exp(-.3*L);q/=q.sum();p=tree(q,X)
    g=np.exp(-6*L);g/=g.sum();w=max(w,abs(p-g).sum())
    for n,f in(('product',product),('tree',tree)):ok[n]+=run(L,X,f,.3,1500)[L<1e-12].sum()>.99
print("hidden tree d=6: success",ok,"of",R,"| max L1(RA-tree, Gibbs) %.1e"%w,flush=True)
X3=S(3);done=0
for k in range(3000):
    A,B=rng.integers(0,6,(2,2)),rng.integers(0,6,(2,2));L=(A[X3[:,0],X3[:,1]]+B[X3[:,1],X3[:,2]]).astype(float);L-=L.min()
    if (L==0).sum()!=1:continue
    p=run(L,X3,product,.3,600)
    if p.max()>.999 and L[p.argmax()]>0:
        pt=run(L,X3,tree,.3,600);print("counterexample A",A.tolist(),"B",B.tolist(),"product->",X3[p.argmax()],"L",L[p.argmax()],"| tree->",X3[pt.argmax()],"L",L[pt.argmax()]);break
print("tries",k)
# quadratic: finite N RA with full covariance vs GD, evals/gradients to 1e-6
def ra(H,xs,N,rho,rng,tol=1e-6,mx=400000):
    d=len(xs);m=np.zeros(d);C=np.eye(d);ev=0
    while ev<mx:
        A=np.linalg.cholesky(C+1e-300*np.eye(d));Z=m+rng.standard_normal((N,d))@A.T;D=Z-xs;L=.5*np.einsum('ij,jk,ik->i',D,H,D);ev+=N
        if L.min()<tol:return ev
        lo,hi=0,1e18;z=L-L.min()
        for _ in range(110):
            b=np.sqrt(max(lo,1e-12)*hi);w=np.exp(-b*z)
            if w.sum()**2/(w@w)>rho*N:lo=b
            else:hi=b
        w=np.exp(-max(lo,1e-12)*z);w/=w.sum();m=w@Z;Y=Z-m;C=(w[:,None]*Y).T@Y
    return np.inf
for kap in(1,1e2,1e4,1e6):
    r=[];g=[];gm=[]
    for s in range(15):
        q=np.random.default_rng(s);Q=np.linalg.qr(q.standard_normal((10,10)))[0];h=np.logspace(0,np.log10(kap),10)/kap;H=(Q*h)@Q.T;xs=q.standard_normal(10)
        r.append(ra(H,xs,500,.3,q));y=Q.T@(-xs);k=np.arange(1,10**6)
        # GD step 1/Lmax, closed form
        lo,hi=0,10**9
        while hi-lo>1:
            md=(lo+hi)//2
            if .5*(h*y*y*(1-h)**(2.*md)).sum()<1e-6:hi=md
            else:lo=md
        g.append(hi)
    print("kappa %.0e RA-full evals median %.0f, GD steps median %.0f"%(kap,np.median(r),np.median(g)),flush=True)
