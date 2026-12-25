"""post hoc: is the late drop of RA on digits caused by the b ratchet (minibatch noise) or by an over-large alpha? tanh, learned hidden, 5 test seeds"""
import nnB,numpy as np,csv
from ra import pick_b
W=csv.writer(open("results.csv","a"));orig=nnB.pick_b
for name,cfg,free in(("free b [breaks Thm3]",(.1,1.,.3),True),("monotone b, alpha .3",(.1,.3,.3),False)):
    nnB.pick_b=(lambda L,b,t,g:orig(L,b,t,g,False)) if free else orig
    R=[]
    for s in range(1,6):
        D=nnB.data(s);m,ck,tm,i=nnB.run_ra(D,s,*cfg,"tanh",False);R.append([ck[k] for k in nnB.CK]+[i[0]]);W.writerow(["B-posthoc","digits-tanh",nnB.d,"RA "+name,"/".join(map(str,cfg)),s,"test_acc=%.4f"%ck[3000],"",300000,0])
    R=np.array(R);print(name,"test acc @90/300/1000/3000 & ESS/N",np.round(np.median(R,0),3),"IQR final",np.round(np.percentile(R[:,3],[25,75]),3),flush=True)
