import numpy as np,time,itertools,csv,sys
from probs import *;from ra import ra;from base import *
TUNE=[101,102,103];TEST=list(range(1,16))
g=lambda *a:list(itertools.product(*a))
def vec(fn):   # point methods: all configs batched in one call, then split
    def many(P,B,s,cfgs):
        n=len(cfgs);R=P.R;Q=P.sub(np.tile(np.arange(R),n));a=[np.repeat(np.array(c),R) for c in zip(*cfgs)]
        b,h=fn(Q,B,s,*a);return [(b[i*R:i*R+R],h[i*R:i*R+R]) for i in range(n)]
    return many
def loop(fn):return lambda P,B,s,cfgs:[fn(P,B,s,*c)[:2] for c in cfgs]
M={"RA-full":(loop(lambda P,B,s,k,r,a:ra(P,B,s,k*P.d,r,a,"full")),g((5,15),(.1,.3),(.3,1.))),
"RA-diag":(loop(lambda P,B,s,k,r,a:ra(P,B,s,k*P.d,r,a,"diag")),g((5,15),(.1,.3),(.3,1.))),
"CMA-ES":(loop(cmaes),g((1.,3.),(1,2,4,10))),
"DE":(loop(de),g((30,100),("rand","best"),(.3,.9))),
"SA":(vec(sa),g((1.,10.,100.,1000.),(1e-8,1e-3))),
"(1+1)-ES":(vec(es11),g((.1,.3,1.,3.),(1.,.33))),
"Random":(loop(random_search),[()]),
"GD":(vec(gd),[(10.**-i,) for i in range(8)]),
"Adam":(vec(lambda P,B,s,lr,c:gd(P,B,s,lr,True,c)),g((.003,.03,.1,1.),(0,1)))}
W=csv.writer(open("results.csv","w"));W.writerow("part,problem,d,method,config,seed,final_best_loss,evals_to_1e-6,func_evals,grad_evals".split(","))
tm={k:0 for k in M}
for d in(10,30):
  B=1000*d
  for n in PROBS:
    for k,(fn,cf) in M.items():
        t=time.time();i=0
        if len(cf)>1:
            r=fn(Prob(n,d,TUNE),B,9,cf)
            key=[(np.median(np.maximum(np.nan_to_num(b,nan=1e99,posinf=1e99),1e-10)),np.median(np.nan_to_num(h,nan=1e9))) for b,h in r];i=min(range(len(cf)),key=lambda j:key[j])
        b,h=fn(Prob(n,d,TEST),B,1,[cf[i]])[0];tm[k]+=time.time()-t;gr=k in("GD","Adam")
        for s,x,y in zip(TEST,b,h):W.writerow(["A",n,d,k,"/".join(map(str,cf[i])),s,"%.4e"%x,y,0 if gr else B,B//3 if gr else 0])
        q=np.percentile(b,[25,50,75]);print("%-10s %2d %-9s %-18s med %.2e [%.1e,%.1e] solved %2d/15 ev %s"%(n,d,k,cf[i],q[1],q[0],q[2],(b<1e-6).sum(),np.nanmedian(h) if (~np.isnan(h)).any() else "-"),flush=True)
print({k:round(v,1) for k,v in tm.items()})
