import sys;from lib import *
def evo2(pb,B,N=300,g=1.3,ridge=.05,win=4000,seed=0,shrink=0,cap=0,arule=0,log=None):
    n,f,_=pb;r=np.random.default_rng(seed);S=np.where(r.random((N,n))<.5,1.,-1.);iu=np.triu_indices(n,1);k=n+len(iu[0]);lam=np.zeros(k);X=[];Y=[];b=None;best=1e9;at=0;ev=0
    while ev+N<=B:
        L=f(S);i=L.argmin()
        if L[i]<best-1e-9:best=L[i];at=ev+i+1
        ev+=N;X.append(np.c_[S,S[:,iu[0]]*S[:,iu[1]]]);Y.append(L);X=X[-(win//N):];Y=Y[-(win//N):];A=np.concatenate(X);y=np.concatenate(Y)
        if b is None:b=1/y.std()
        else:
            nb=b*g
            if cap:nb=max(b,min(nb,cap/max(L.std(),1e-9)))
            b=nb
        A=A-A.mean(0);y=y-y.mean();M=len(A);rd=ridge*M
        if k<=M:
            G=A.T@A;I=np.linalg.inv(G+rd*np.eye(k));th=I@(A.T@y);res=y-A@th;dof=max(M-k,M*.1);v=(res@res/dof)*np.einsum('ij,ji->i',I@G,I)
        else:
            Q=np.linalg.inv(A@A.T+rd*np.eye(M));th=A.T@(Q@y);res=y-A@th;v=np.full(k,(th@th)/k*0+ (y@y/M)/M)
        if shrink:th=th*np.maximum(0,1-shrink*v/np.maximum(th*th,1e-30))
        e=res[-N:].std();a=.5 if not arule else max(.05,min(.5,1/(1+arule*b*e)))
        lam=(1-a)*lam-a*b*th;W=np.zeros((n,n));W[iu]=lam[n:];W=W+W.T
        if log is not None:
            m=S.mean(0);log.append((ev,b,L.mean(),best,(abs(m)>.95).sum(),e))
        S=develop(W,lam[:n],S.copy(),4,r)
    return best,at
if __name__=="__main__":
    n=30;r=np.random.default_rng(2026);t=np.where(r.random(n)<.5,1,-1);p=r.permutation(n)
    lg=[];pb=prob('LeadingOnes',2026);print("baseline",evo2(pb,12000,log=lg))
    # frozen wrong among not-yet-selected loci: rerun capturing final population handled by log
    for q in lg[:12]:print("ev %d beta %.1f meanL %.2f best %.0f frozen loci %d eps %.2f"%q)
    V={'base':{},'shrink4':dict(shrink=4),'cap3':dict(cap=3),'cap6':dict(cap=6),'arule':dict(arule=1),'shrink+cap3':dict(shrink=4,cap=3),'shrink+cap6':dict(shrink=4,cap=6),'shrink+cap3+a':dict(shrink=4,cap=3,arule=.3),'cap3+win1500':dict(cap=3,win=1500),'shr+cap3+win1500':dict(shrink=4,cap=3,win=1500)}
    for k_,v in V.items():print(k_,[evo2(pb,12000,seed=s,**v) for s in range(3)],flush=True)
