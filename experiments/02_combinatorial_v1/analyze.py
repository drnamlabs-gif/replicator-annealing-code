import csv,collections,numpy as np
from scipy.stats import wilcoxon
D=collections.defaultdict(dict);cfg={};order=[]
for r in csv.DictReader(open('results.csv')):
    k=(r['problem'],int(r['n']),int(r['budget']))
    if k not in order: order.append(k)
    D[k].setdefault(r['alg'],[]).append((int(r['inst']),float(r['gap']),int(r['hit']),int(r['evals_used']),float(r['cpu_s'])))
    cfg[k,r['alg']]=r['config']
A=["RA-product","RA-tree","RA-prod-noSel","RA-prod-noMut","RA-prod-trunc","RA-tree-noMut","RA-tree-trunc","SA","(1+1)-EA","GA","PBIL/UMDA","Random"]
def inst(rows,f): 
    d=collections.defaultdict(list)
    for x in rows: d[x[0]].append(f(x))
    return np.array([np.mean(d[i]) for i in sorted(d)])
def comp(k,a,b):
    """paired by instance (mean over seeds). gap first; if all gaps tie, log evals used. returns (verdict,p,metric)"""
    if a not in D[k] or b not in D[k]: return None
    ga,gb=inst(D[k][a],lambda x:x[1]),inst(D[k][b],lambda x:x[1]);m='gap';d=ga-gb
    if np.all(abs(d)<1e-6):
        m='evals';d=inst(D[k][a],lambda x:np.log(x[3]))-inst(D[k][b],lambda x:np.log(x[3]))
    if np.all(abs(d)<1e-9): return ('tie',1.0,m)
    p=wilcoxon(np.round(d,9),zero_method='zsplit').pvalue
    return (('better' if d.mean()<0 else 'worse') ,p,m)
def holm(ps):
    ix=np.argsort(ps);o=np.empty(len(ps));c=0
    for j,i in enumerate(ix): c=max(c,min(1,(len(ps)-j)*ps[i]));o[i]=c
    return o
def fmt(c,p): return 'n/a' if c is None else f"{c[0] if p<.05 else 'n.s.'} ({c[2]}, p={p:.2g})"
out=["# Replicator Annealing, binary benchmarks","",
"12 fresh instances x 3 seeds per cell; 16 random configs per algorithm tuned on 3 separate instances x 2 seeds ((1+1)-EA: 15; noSel and Random: none to tune). A run stops when it reaches the optimum/reference. Gap = best loss - reference, lower is better. Wilcoxon signed-rank paired over the 12 instances (seed means), Holm-corrected; gap is compared first, evaluations used only if every gap ties. The ablation rows in the first head-to-head table are confounded by separate config draws; prefer the recheck at the end.",""]
print_main=[]
V={}
for a in A:
    if a=='SA':continue
    cs=[comp(k,a,'SA') for k in order];ok=[i for i,c in enumerate(cs) if c];h=holm([cs[i][1] for i in ok])
    for i,p in zip(ok,h): V[order[i],a]=(cs[i],p)
for k in order:
    out+=[f"## {k[0]} n={k[1]}, budget {k[2]}","","| algorithm | gap median [IQR] | success | evals used median [IQR] | CPU ms median | us/eval | vs SA | config |","|---|---|---|---|---|---|---|---|"]
    for a in A:
        if a not in D[k]: continue
        r=np.array([x[1:] for x in D[k][a]]);q=np.percentile(r[:,0],[25,50,75]);e=np.percentile(r[:,2],[25,50,75])
        vs='-' if a=='SA' else fmt(*V[k,a])
        out.append(f"| {a} | {q[1]:.3g} [{q[0]:.3g}, {q[2]:.3g}] | {r[:,1].mean():.0%} | {e[1]:.0f} [{e[0]:.0f}, {e[2]:.0f}] | {1e3*np.median(r[:,3]):.2f} | {1e6*r[:,3].sum()/r[:,2].sum():.3f} | {vs} | {cfg[k,a]} |")
    out.append("")
pairs=[("RA-product","RA-prod-noSel","selection (vs none), product"),("RA-product","RA-prod-noMut","mutation (vs c=0), product"),("RA-product","RA-prod-trunc","replicator weights vs truncation, product"),("RA-tree","RA-tree-noMut","mutation (vs c=0), tree"),("RA-tree","RA-tree-trunc","replicator weights vs truncation, tree"),("RA-tree","RA-product","tree vs product inheritance"),("RA-product","PBIL/UMDA","RA-product vs PBIL"),("RA-product","GA","RA-product vs GA"),("RA-tree","GA","RA-tree vs GA"),("RA-product","(1+1)-EA","RA-product vs EA"),("RA-tree","(1+1)-EA","RA-tree vs EA")]
out+=["## Head-to-head and ablations (first named relative to second; Holm within row)","","| comparison | "+" | ".join(f"{k[0]} {k[1]}" for k in order)+" |","|---|"+"---|"*len(order)]
for a,b,t in pairs:
    cs=[comp(k,a,b) for k in order];ok=[i for i,c in enumerate(cs) if c];h=holm([cs[i][1] for i in ok]);row=['n/a']*len(order)
    for i,p in zip(ok,h): row[i]=fmt(cs[i],p)
    out.append(f"| {t} | "+" | ".join(row)+" |")
out.append("")
try:
    S=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in csv.DictReader(open('scaling.csv')): S[r['alg']][int(r['n'])].append((int(r['hit']),int(r['evals_used'])))
    out+=["## OneMax scaling: median evaluations to optimum (tuned per n; success in brackets when <100%)","","| algorithm | "+" | ".join(f"n={n}" for n in (50,100,200,400))+" | exponent of n (log-log fit) |","|---|---|---|---|---|---|"]
    for a in A:
        if a not in S: continue
        row=[];xs=[];ys=[]
        for n in (50,100,200,400):
            v=S[a].get(n)
            if not v: row.append('n/a');continue
            h=np.mean([x[0] for x in v]);m=np.median([x[1] for x in v]);row.append(f"{m:.0f}"+("" if h==1 else f" ({h:.0%})"))
            if h==1: xs.append(np.log(n));ys.append(np.log(m))
        out.append(f"| {a} | "+" | ".join(row)+f" | {np.polyfit(xs,ys,1)[0]:.2f} |" if len(xs)>2 else f"| {a} | "+" | ".join(row)+" | n/a |")
    out.append("")
except FileNotFoundError: pass
try:
    L=[l.strip().split(',') for l in open('fe_summary.csv')]
    out+=["## Free energy F_t (n=12, exact enumeration; annealed b, decreasing c)","","frac_up = fraction of generations with F_{t+1} > F_t + 1e-10; 50 repetitions for finite N.","","| "+" | ".join(L[0])+" |","|"+"---|"*len(L[0])]+["| "+" | ".join(l)+" |" for l in L[1:]]
except FileNotFoundError: pass
None
D1=D;D=collections.defaultdict(dict);cf2={}
for r in csv.DictReader(open('ablation_shared.csv')):
    k=(r['problem'],int(r['n']),int(r['budget']))
    D[k].setdefault(r['alg'],[]).append((int(r['inst']),float(r['gap']),int(r['hit']),int(r['evals_used']),float(r['cpu_s'])));cf2[k,r['alg']]=r['config']
O=list(D)
out+=["","## Ablation recheck: 40 configs, identical config list for all RA variants and PBIL, 12 new instances x 3 seeds","","Added after seeing the first tables, because the first ablation gave each variant its own random config draw. Cells: mean gap (median; success).","","| algorithm | "+" | ".join(f"{k[0]} {k[1]}" for k in O)+" |","|---|"+"---|"*len(O)]
for a in A:
    if any(a in D[k] for k in O):
        out.append(f"| {a} | "+" | ".join('n/a' if a not in D[k] else f"{np.mean([x[1] for x in D[k][a]]):.2f} ({np.median([x[1] for x in D[k][a]]):.2f}; {np.mean([x[2] for x in D[k][a]]):.0%}) [{cf2[k,a]}]" for k in O)+" |")
out+=["","| comparison (first relative to second; Holm within row) | "+" | ".join(f"{k[0]} {k[1]}" for k in O)+" |","|---|"+"---|"*len(O)]
for a,b,t in pairs+[("RA-product","SA","RA-product vs SA"),("RA-tree","SA","RA-tree vs SA")]:
    cs=[comp(k,a,b) for k in O];ok=[i for i,c in enumerate(cs) if c]
    if not ok: continue
    h=holm([cs[i][1] for i in ok]);row=['n/a']*len(O)
    for i,p in zip(ok,h): row[i]=fmt(cs[i],p)
    out.append(f"| {t} | "+" | ".join(row)+" |")
D=D1
open('results.md','w').write("\n".join(out)+"\n")
print("neg gaps:",sum(x[1]<-1e-6 for k in D for a in D[k] for x in D[k][a]))
