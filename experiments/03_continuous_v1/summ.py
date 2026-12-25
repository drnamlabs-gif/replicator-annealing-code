import csv,numpy as np
from scipy.stats import mannwhitneyu as mw
D={}
for r in csv.DictReader(open("results.csv")):
    if r["part"]=="A":D.setdefault((r["problem"],int(r["d"])),{}).setdefault(r["method"],[]).append(float(r["final_best_loss"]))
ms="RA-full RA-diag CMA-ES DE SA (1+1)-ES Random GD Adam".split();F=lambda v:"<1e-10" if v<1e-10 else "%.1e"%v
print("| problem | d | "+" | ".join(ms)+" |\n|"+"---|"*(len(ms)+2))
for (n,d),m in D.items():print("| %s | %d | "%(n,d)+" | ".join((lambda q:F(q[1])+" ["+F(q[0])+", "+F(q[2])+"]")(np.percentile(m[k],[25,50,75])) for k in ms)+" |")
print("\nSolved (<1e-6) out of 15:\n\n| problem | d | "+" | ".join(ms)+" |\n|"+"---|"*(len(ms)+2))
for (n,d),m in D.items():print("| %s | %d | "%(n,d)+" | ".join(str((np.array(m[k])<1e-6).sum()) for k in ms)+" |")
print("\nMann-Whitney two-sided vs CMA-ES (losses clipped at 1e-10, uncorrected):\n")
for (n,d),m in D.items():
    o=[]
    for k in("RA-full","RA-diag"):
        a,b=[np.maximum(m[x],1e-10) for x in(k,"CMA-ES")];p=mw(a,b).pvalue if len(set(a)|set(b))>1 else 1;o.append("%s %s (p=%.2g)"%(k,"tie" if p>.05 else ("BETTER" if np.mean(a[:,None]<b)>np.mean(a[:,None]>b) else "worse"),p))
    print("- %s d=%d: "%(n,d)+"; ".join(o))
