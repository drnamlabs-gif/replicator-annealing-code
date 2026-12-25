"""(i) separability check on Rastrigin with larger CMA populations and sep-CMA; (ii) RA ablations incl. theorem-violating variants"""
import numpy as np,csv,time
from probs import *;from ra import ra;from base import cmaes
TUNE=[101,102,103];TEST=list(range(1,16));t0=time.time()
W=csv.writer(open("results.csv","a"))
def rec(part,n,d,k,cfg,b,h,B):
    for s,x,y in zip(TEST,b,h):W.writerow([part,n,d,k,cfg,s,"%.4e"%x,y,B,0])
    q=np.percentile(b,[25,50,75]);return "%-14s %2d %-22s %-20s med %.2e [%.1e,%.1e] solved %2d/15"%(n,d,k,cfg,q[1],q[0],q[2],(b<1e-6).sum())
rg=[(k,r,a) for k in(5,15) for r in(.1,.3) for a in(.3,1.)];cg=[(s,m) for s in(1.,3.) for m in(4,10,20,40)]
for n in("rastrigin","rot-rastrigin"):
  for d in(10,30):
    B=1000*d;ms={"CMA-ES(big)":(lambda P,s,c:cmaes(P,B,s,*c),cg),"sep-CMA":(lambda P,s,c:cmaes(P,B,s,*c,True),cg)}
    if n!="rastrigin":
        for v in("full","diag"):ms["RA-"+v]=(lambda P,s,c,v=v:ra(P,B,s,c[0]*P.d,c[1],c[2],v)[:2],rg)
    for k,(fn,g) in ms.items():
        c=min(g,key=lambda c:np.median(fn(Prob(n,d,TUNE),9,c)[0]));print(rec("A-sep",n,d,k,"/".join(map(str,c)),*fn(Prob(n,d,TEST),1,c),B),flush=True)
print("t",time.time()-t0)
V={"b monotone, c=0 (default)":{},"b free [breaks Thm3]":dict(mono=False),"no 1/ESS cov correction":dict(bc=False),"b growth cap 10x":dict(grow=10.),
 "c=1e-3 const":dict(c0=1e-3),"c=1e-2 decaying":dict(c0=1e-2,cdecay=.85)}
for d in(10,30):
  for n in PROBS:
    B=1000*d
    for v,kw in V.items():
        tr=[];b,h,vi=ra(Prob(n,d,TEST),B,1,5*d,.3,.3,"full",trace=tr,**kw);tr=np.array(tr)
        print(rec("A-abl",n,d,"RA-full:"+v,"5/.3/.3",b,h,B),"| L(mean) %.1e sd %.1e b %.1e minESS/N %.2f viol %.2f"%(tr[-1,2],tr[-1,3],tr[-1,4],tr[:,5].min(),vi),flush=True)
# premature collapse: aggressive small-sample setting
print("-- aggressive N=5d rho=.1 alpha=1: does the monotone b cause the stall?")
for n in("sphere","rosenbrock"):
  for v,kw in {"mono":{},"free [breaks Thm3]":dict(mono=False),"c=1e-2 decaying":dict(c0=1e-2,cdecay=.85)}.items():
    tr=[];b,h,vi=ra(Prob(n,30,TEST),30000,1,150,.1,1.,"full",trace=tr,**kw);tr=np.array(tr)
    print(rec("A-abl",n,30,"RA-full:"+v,"5/.1/1",b,h,30000),"| sd at gens 5/20/last %.1e %.1e %.1e ESS/N %.3f viol %.2f"%(tr[5,3],tr[20,3],tr[-1,3],tr[-1,5],vi))
print("-- longer budget, Rosenbrock d=10, default setting")
for B in(10000,40000,160000):
    b,h,vi=ra(Prob("rosenbrock",10,TEST),B,1,50,.3,.3,"full");print(rec("A-long","rosenbrock",10,"RA-full B=%d"%B,"5/.3/.3",b,h,B))
print("t",time.time()-t0)
