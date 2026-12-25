exec(open('pac.py').read().split("# (1)")[0])
X,T=space(6);k=T.shape[1];r=np.random.default_rng(1);A=[];Z=[]
for c in range(150):
    K=int(r.integers(1,6));L=nk(X,K,r);l=r.standard_normal(k)*r.choice([0,.1,.2]);p=P(T,l);th,C,e=reg(p,T,L);eps=abs(e).max();R=1+np.einsum('ij,jk,ik->i',C,np.linalg.inv((C*p[:,None]).T@C),C).max()
    for N in(3000,10000,40000):
        if N<8*R*np.log(2*(k+1)/.05):continue
        eta=emp(p,T,L,N,r)-th;e2=p@(C@eta)**2;B=8*eps**2*(k+1+2*R*np.log(2/.05))/N
        (A if eps>1e-10 else Z).append((e2/B if eps>1e-10 else e2,e2*N/max(p@e**2,1e-300)/(k+1)))
A=np.array(A);print("real epistasis: %d cases, violated %d, max ratio %.3f; N|eta|^2/(k var eps) mean %.2f | zero epistasis: %d cases, max |eta|^2 %.1e"%(len(A),(A[:,0]>1).sum(),A[:,0].max(),A[:,1].mean(),len(Z),max(z[0] for z in Z)))
X,T=space(8);k=T.shape[1];Lnk=nk(X,3,np.random.default_rng(3));J=np.random.default_rng(4).standard_normal(k)/8;Lp=T@J;Lp-=Lp.min()
def traj(L,b,a,G,N=None,s=0):
    r=np.random.default_rng(s);l=np.zeros(k);u=[]
    for t in range(G):
        p=P(T,l);th,C,_=reg(p,T,L);u.append((U(p,L,b),p@(C@(l+b*th))**2))
        l=l-a*(l+b*(th if N is None else emp(p,T,L,N,r)))
    return np.array(u)
out={}
for nm,L in(('NK',Lnk),('pairwise',Lp)):
    L=L/L.max();inf=traj(L,10.,.2,60);print(nm,"infinite: U %.4f -> %.4f, stationarity %.2e -> %.2e"%(*inf[[0,-1],0],*inf[[0,-1],1]));o=[]
    for N in(100,200,400,800,1600,3200,6400,12800):
        t=np.array([traj(L,10.,.2,60,N,s) for s in range(16)]);gu=np.sqrt(((t[:,-1,0]-inf[-1,0])**2).mean());gs=t[:,30:,1].mean();mx=np.abs(t[:,:,0]-inf[:,0]).max(1).mean();o.append((N,gu,gs,mx));print("  N=%5d rms|U_N-U_inf| %.2e  max over run %.2e  stationarity (late) %.2e  N*stat %.2f"%(N,gu,mx,gs,N*gs),flush=True)
    out[nm]=o
import json;json.dump(out,open('pac.json','w'))
