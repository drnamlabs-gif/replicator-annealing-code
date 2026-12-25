import json,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
R=json.load(open('results3.json'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':'#0b0b0b','axes.edgecolor':'#c9c8c2','axes.labelcolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e'})
BG='#fcfcfb';BL='#257de0';DK='#0d3f78';GY='#8a8983'
F=[(o[m]['s2']*o[m]['k'],o[m]['A']) for nm,o in R.items() for m in('P',) if o['fit']]
c=np.median([a/x for x,a in F])
P=[];S=[];RL=[];Z=0
for nm,o in R.items():
    for m in('G','P'):
        d=o[m];x=c*d['s2']*d['k']
        if x<1e-10:Z+=1;continue
        (P if o['fit'] and m=='P' else RL if nm.startswith('REAL') else S).append((x,d['A'],nm,m))
fig,ax=plt.subplots(1,2,figsize=(12,5.4),facecolor=BG,gridspec_kw=dict(wspace=.26,left=.08,right=.97,top=.88,bottom=.14))
a=ax[0];a.set_facecolor(BG);lo,hi=.05,60;a.plot([lo,hi],[lo,hi],color='#0b0b0b',lw=1.2);a.fill_between([lo,hi],[lo/2,hi/2],[lo*2,hi*2],color='#e8e7e2',zorder=0)
for pts,cl,mk,lb,sz in((P,GY,'o','dùng để chỉnh hằng số',55),(S,BL,'o','landscape nhân tạo, chưa từng thấy',55),(RL,DK,'D','landscape thật (SARS-CoV-2)',85)):
    a.scatter([p[0] for p in pts],[p[1] for p in pts],s=sz,c=cl,marker=mk,ec=BG,lw=1.1,zorder=3,label=lb)
a.annotate('sai 2 lần',(22,44),color='#52514e',fontsize=11);a.annotate('đúng',(26,20),rotation=34,fontsize=11)
for x,y,nm,m in RL:a.annotate(nm.split()[1]+' · '+('cặp' if m=='P' else 'gene'),(x,y),xytext=(-6,-14),textcoords='offset points',ha='right',fontsize=10,color=DK)
a.set(xscale='log',yscale='log',xlim=(lo,hi),ylim=(lo,hi),xlabel='Dự đoán từ landscape (trước khi đo)',ylabel='Đo được')
a.set_title('Cần bao nhiêu cá thể: dự đoán và thực tế',loc='left',fontweight='bold',fontsize=14);a.legend(frameon=False,loc='upper left',fontsize=11)
b=ax[1];b.set_facecolor(BG)
sel=[('REAL ACE2','P',DK,'ACE2 thật, cặp gene'),('NK n12 K4 i0','P',BL,'NK nhân tạo, cặp gene'),('NK n14 K3 i0','G',GY,'NK nhân tạo, chỉ gene')]
for nm,m,cl,lb in sel:
    d=R[nm][m];b.plot(d['Ns'],d['Araw'],'o-',color=cl,lw=2.2,ms=7,mec=BG,mew=1.2);b.annotate(lb,(d['Ns'][-1],d['Araw'][-1]),xytext=(-6,10),textcoords='offset points',ha='right',fontsize=11,color=cl)
b.set(xscale='log',yscale='log',xlabel='Số cá thể N',ylabel='N × sai số',ylim=(.2,14))
b.set_title('Đường nằm ngang: sai số giảm đúng theo 1/N',loc='left',fontweight='bold',fontsize=14)
for z in(a,b):
    z.grid(color='#e8e7e2',lw=.8,which='major');z.set_axisbelow(True)
    for s_ in('top','right'):z.spines[s_].set_visible(False)
fig.savefig('RA_threshold.png',dpi=120,bbox_inches='tight')
S2=[p for p in S];r=[p[1]/p[0] for p in S2];print("held-out synthetic n=%d median ratio %.2f range %.2f-%.2f"%(len(r),np.median(r),min(r),max(r)))
X=np.log([p[0] for p in S2]);Y=np.log([p[1] for p in S2]);print("synthetic-only log-log slope %.2f r %.3f span %.0fx"%(np.polyfit(X,Y,1)[0],np.corrcoef(X,Y)[0,1],np.exp(X.max()-X.min())))
print("exactly-zero cases (pairwise model on K=1 landscapes):",Z)
