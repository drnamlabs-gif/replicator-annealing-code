# Five seeds, five rules for the rate of inheritance, seven landscapes; plus structure recovery.
import os,sys,time
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from lib import prob
from v2 import develop
E0=np.e; C22=3*E0**2
REF={'OneMax':0.,'LeadingOnes':0.,'SK':-38.288,'SpinGlass2D':-64.,'MaxCut':-93.,'NK':7.815,'Trap5':0.}

def evo(pb,B,mode,N=300,g=1.3,cap=6.,ridge=.05,win=4000,seed=0):
    n,f,_=pb;r=np.random.default_rng(seed);iu=np.triu_indices(n,1);k=n+len(iu[0])
    ft=lambda S:np.c_[S,S[:,iu[0]]*S[:,iu[1]]]
    S=np.where(r.random((N,n))<.5,1.,-1.);L=f(S);ev=N;best=L.min()
    lam=np.zeros(k);X=[ft(S)];Y=[L];b=None;rej=0;als=[]
    while ev+N<=B:
        A=np.concatenate(X);y=np.concatenate(Y)
        b=1/y.std() if b is None else max(b,min(g*b,cap/max(L.std(),1e-12)))
        mu=A.mean(0);Ac=A-mu;yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(k),Ac.T@yc) if k<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        eps=yc-Ac@th; ybar=y.mean()
        if   mode=='fixed': a=.5
        elif mode=='heur':  a=max(.05,min(.5,1/(1+b*eps.std())))
        elif mode=='thmsd': a=max(1e-5,min(.5,1/(1+C22*b*eps.std())))
        elif mode=='thm':   a=max(1e-5,min(.5,1/(1+C22*b*np.abs(eps).max())))
        else:               a=.5                      # cert: start at .5 and backtrack
        while True:
            lam2=(1-a)*lam-a*b*th
            W=np.zeros((n,n));W[iu]=lam2[n:];W=W+W.T
            S2=develop(W,lam2[:n],S.copy(),4,r);F2=ft(S2);L2=f(S2);ev+=N
            best=min(best,L2.min())
            if mode!='cert': break
            J=float((lam2-lam)@(F2.mean(0)-mu));Ee=float(np.mean(L2-ybar-(F2-mu)@th))
            if (1/a-1)*J>=b*Ee or a<1e-4 or ev+N>B: break
            a/=2;rej+=1
        als.append(a);lam=lam2;S=S2;L=L2
        X.append(F2);Y.append(L2);X=X[-(win//N):];Y=Y[-(win//N):]
    return best,rej,float(np.median(als))

def truth(kind,seed):
    r=np.random.default_rng(seed)
    if kind=='SpinGlass2D':
        m=7;n=49;H=r.choice([-1,1],(m,m-1));V=r.choice([-1,1],(m-1,m))
        A=np.zeros((n,n));ix=lambda i,j:i*m+j
        for i in range(m):
            for j in range(m-1):A[ix(i,j),ix(i,j+1)]=1
        for i in range(m-1):
            for j in range(m):A[ix(i,j),ix(i+1,j)]=1
        return n,A+A.T
    if kind in('SK','MaxCut'):
        n=48 if kind=='SK' else 40
        J=np.triu(r.standard_normal((n,n))/np.sqrt(n) if kind=='SK' else -1.*(r.random((n,n))<.5),1);J=J+J.T
        return n,(np.abs(J)>1e-12).astype(float)
    if kind=='Trap5':
        n=40;p=r.permutation(n).reshape(-1,5);A=np.zeros((n,n))
        for blk in p:
            for x in blk:
                for y in blk:
                    if x!=y:A[x,y]=1
        return n,A
    n=40;K=3;nb=np.array([np.r_[i,r.choice(np.delete(np.arange(n),i),K,False)] for i in range(n)])
    A=np.zeros((n,n))
    for i in range(n):
        for j in nb[i][1:]:A[i,j]=1;A[j,i]=1
    return n,A

def learnW(pb,B,N=300,g=1.3,cap=6.,ridge=.05,win=4000,seed=0):
    n,f,_=pb;r=np.random.default_rng(seed);iu=np.triu_indices(n,1);k=n+len(iu[0])
    ft=lambda S:np.c_[S,S[:,iu[0]]*S[:,iu[1]]]
    S=np.where(r.random((N,n))<.5,1.,-1.);lam=np.zeros(k);X=[];Y=[];b=None;ev=0;Wh=None
    while ev+N<=B:
        L=f(S);ev+=N;X.append(ft(S));Y.append(L);X=X[-(win//N):];Y=Y[-(win//N):]
        A=np.concatenate(X);y=np.concatenate(Y)
        b=1/y.std() if b is None else max(b,min(g*b,cap/max(L.std(),1e-12)))
        Ac=A-A.mean(0);yc=y-y.mean();rd=ridge*len(Ac)
        th=(np.linalg.solve(Ac.T@Ac+rd*np.eye(k),Ac.T@yc) if k<=len(Ac)
            else Ac.T@np.linalg.solve(Ac@Ac.T+rd*np.eye(len(Ac)),yc))
        lam=.5*lam-.5*b*th
        W=np.zeros((n,n));W[iu]=lam[n:];W=W+W.T
        Wh=np.zeros((n,n));Wh[iu]=-th[n:];Wh=Wh+Wh.T
        S=develop(W,lam[:n],S.copy(),4,r)
    return W,Wh

def auc(s,l):
    u,inv,cnt=np.unique(s,return_inverse=True,return_counts=True)
    o=np.argsort(s);rk=np.empty(len(s));rk[o]=np.arange(1,len(s)+1)
    rk=(np.bincount(inv,weights=rk)/cnt)[inv]
    npos=l.sum();nneg=len(l)-npos
    if npos==0 or nneg==0:return np.nan
    return float((rk[l>0].sum()-npos*(npos+1)/2)/(npos*nneg))

SEEDS=(0,1,2,3,4);MODES=('fixed','heur','cert','thmsd','thm')
t0=time.time()
print("=== gap to best known, mean +/- sd over 5 seeds, 12000 evals, N=300 ===")
print("%-12s %s"%("landscape"," ".join("%18s"%m for m in MODES)),flush=True)
for kind in REF:
    row=[]
    for mode in MODES:
        gs=[]
        for s in SEEDS:
            pb=prob(kind,2026);opt=pb[2] if pb[2] is not None else REF[kind]
            bst,rej,am=evo(pb,12000,mode,seed=s);gs.append(bst-opt)
        gs=np.array(gs);row.append("%8.3f +/-%6.3f"%(gs.mean(),gs.std()))
    print("%-12s %s   [%.0fs]"%(kind," ".join("%18s"%x for x in row),time.time()-t0),flush=True)

print()
print("=== structure recovery, AUC mean +/- sd over 5 seeds ===")
print("%-12s %18s %18s"%("landscape","learned heredity","Hebbian"),flush=True)
for kind in ('Trap5','SpinGlass2D','NK','MaxCut','SK'):
    a1=[];a2=[]
    for s in SEEDS:
        n,A=truth(kind,2026);W,Wh=learnW(prob(kind,2026),12000,seed=s)
        iu=np.triu_indices(n,1)
        a1.append(auc(np.abs(W[iu]),A[iu]));a2.append(auc(np.abs(Wh[iu]),A[iu]))
    a1=np.array(a1);a2=np.array(a2)
    print("%-12s %8.3f +/-%6.3f %8.3f +/-%6.3f   [%.0fs]"%(kind,np.nanmean(a1),np.nanstd(a1),
          np.nanmean(a2),np.nanstd(a2),time.time()-t0),flush=True)
print("done %.0fs"%(time.time()-t0))
