# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
import os,json;os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from scipy.stats import mannwhitneyu
from lib import prob
import base as BL

B=50000;SEEDS=range(5)
LAND=['OneMax','LeadingOnes','SK','SpinGlass2D','MaxCut','NK','Trap5']
class Rec2(BL.Rec):
    def __init__(s,BB,opt=None):
        super().__init__(BB);s.opt=opt;s.hit=None
    def add(s,L):
        for v in np.atleast_1d(L):
            s.ev+=1
            if v<s.best: s.best=v
            if s.hit is None and s.opt is not None and s.best<=s.opt+1e-9: s.hit=s.ev
            s.tr.append(s.best)
        return s.ev<s.B

D=json.load(open('seven_results.json'))
for kind in LAND:
    pb=prob(kind,2026);opt=D[kind]['opt'];rs=[]
    for s in SEEDS:
        R=Rec2(B,opt);orig=BL.Rec;BL.Rec=lambda BB:R
        try: BL.sa(pb[1],pb[0],B,s)          # correct signature: no N
        finally: BL.Rec=orig
        rs.append(R)
    D[kind]['SA']=dict(gap=[r.best-opt for r in rs],hit=[r.hit for r in rs])
    print("%-12s SA gap %.3f  hit %s"%(kind,np.median([r.best-opt for r in rs]),
          [r.hit for r in rs]),flush=True)
json.dump(D,open('seven_results.json','w'))

def A12(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    return float(np.mean([(x<y)+.5*(x==y) for x in a for y in b]))
print("\n%-12s %3s %9s %9s %9s %9s  %8s %5s"%("landscape","n","RA","RA-audit","LT-GOMEA","SA","p vs LTG","A12"))
for kind in LAND:
    d=D[kind];h=lambda m:[B if x is None else x for x in d[m]['hit']]
    ra,au,lg,sa=h('RA'),h('RA-audit'),h('LT-GOMEA'),h('SA')
    p=mannwhitneyu(ra,lg,alternative='less').pvalue
    print("%-12s %3d %9.0f %9.0f %9.0f %9.0f  %8.4f %5.2f"%(kind,d['n'],
          np.median(ra),np.median(au),np.median(lg),np.median(sa),p,A12(ra,lg)))
print("\naudit detail (accepted %, mean tries, Jneg %):")
for kind in LAND:
    a=D[kind]['RA-audit'];print("  %-12s gens %4d  acc %5.1f%%  tries %.2f  Jneg %4.1f%%"%(
        kind,a['gens'],100*a['acc']/a['gens'],a['tries'],100*a['jneg']))
