import json,numpy as np,land
R=json.load(open('results3.json'))
sd={}
for nm in R:
    if nm.startswith('REAL'):L,_=land.real(nm.split()[1])
    else:
        p=nm.split();n=int(p[-3][1:]);K=int(p[-2][1:]);i=int(p[-1][1:]);s={12:{2:i,1:10+i,4:30+i},10:{2:40+i},14:{3:60+i}}[n][K];L=land.nk(n,K,s)
    sd[nm]=L.std()
rows=[]
for nm,o in R.items():
    for mod in('G','P'):
        d=o[mod];rows.append(dict(nm=nm,mod=mod,fit=o['fit'] and mod=='P',k=d['k'],s2=d['s2'],A=d['A'],x=d['s2']*d['k'],xb=d['s2']*d['k']*(2/sd[nm])**2,real=nm.startswith('REAL')))
F=[r for r in rows if r['fit']]
for lab,key in(('preregistered  A = c*s2*k','x'),('theorem-faithful  A = c*beta^2*s2*k','xb')):
    c=np.median([r['A']/r[key] for r in F]);print("\n%s   c = %.3g (fitted on %d NK n12 K2 pairwise runs)"%(lab,c,len(F)))
    out=[]
    for r in rows:
        if r['fit']:continue
        pr=c*r[key];rt=r['A']/pr if pr>1e-12 else np.nan
        out.append((r['nm'],r['mod'],pr,r['A'],rt,r['real']))
        print("  %-18s %s  predicted %8.3g   measured %8.3g   ratio %s%s"%(r['nm'],r['mod'],pr,r['A'],"%.2f"%rt if np.isfinite(rt) else "both ~0",'   <-- REAL' if r['real'] else ''))
    syn=[o[4] for o in out if not o[5] and np.isfinite(o[4])];rl=[o[4] for o in out if o[5]]
    print("  synthetic held-out: %d cases, ratio median %.2f, range %.2f-%.2f | real: ratio %s"%(len(syn),np.median(syn),min(syn),max(syn),np.round(rl,2).tolist()))
    if key=='x':
        X=np.array([r['x'] for r in rows if r['x']>1e-12]);Y=np.array([r['A'] for r in rows if r['x']>1e-12])
        print("  log-log slope %.2f, r = %.3f over %.0fx span in s2*k"%(np.polyfit(np.log(X),np.log(Y),1)[0],np.corrcoef(np.log(X),np.log(Y))[0,1],X.max()/X.min()))
    json.dump(out,open('an_%s.json'%key,'w'))
