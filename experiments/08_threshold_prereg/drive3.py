import numpy as np,json,time
from core import feats
from core2 import run
import land
T=30;t0=time.time();XC={}
def getX(n,pr):
    if (n,pr) not in XC:XC[(n,pr)]=feats(n,pr)[0].astype(np.float64)
    return XC[(n,pr)]
def case(nm,L,n,isfit):
    sd=L.std();beta=2/sd;out={}
    for mod,pr in(('G',False),('P',True)):
        X=getX(n,pr);k=X.shape[1];Ei,s2=run(L,X,T,beta)
        Ns=[int(x) for x in (6*k,12*k,25*k,50*k) if x<=20000];A=[]
        for N in Ns:
            g=np.median([abs(run(L,X,T,beta,N,s)[0]-Ei) for s in range(7)]);A.append(N*g)
        out[mod]=dict(k=k,s2=s2,Ei=Ei,A=float(np.median(A)),Araw=A,Ns=Ns)
        print("  %-28s %s k=%3d s2=%.4g  A=%.4g  (A/N gaps %s) [%.0fs]"%(nm,mod,k,s2,out[mod]['A'],np.round(A,3).tolist(),time.time()-t0),flush=True)
    out['fit']=isfit;return out
R={}
jobs=[('fit NK n12 K2 i%d'%i,land.nk(12,2,i),12,True) for i in range(4)]
jobs+=[('NK n12 K1 i%d'%i,land.nk(12,1,10+i),12,False) for i in range(2)]
jobs+=[('NK n12 K4 i%d'%i,land.nk(12,4,30+i),12,False) for i in range(2)]
jobs+=[('NK n10 K2 i%d'%i,land.nk(10,2,40+i),10,False) for i in range(2)]
jobs+=[('NK n14 K3 i%d'%i,land.nk(14,3,60+i),14,False) for i in range(2)]
for nm in('ACE2','S309'):
    L,ok=land.real(nm);jobs.append(('REAL %s'%nm,L,15,False))
for nm,L,n,isfit in jobs:R[nm]=case(nm,L,n,isfit)
json.dump(R,open('results3.json','w'))
