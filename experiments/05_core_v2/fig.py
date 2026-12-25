import json,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from cont import ack,ros
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.edgecolor':'#c9c8c2','text.color':'#0b0b0b','axes.labelcolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e'})
R=json.load(open('traj.json'));BL='#2a78d6'
F,ax=plt.subplots(2,2,figsize=(10,9.6),facecolor='#fcfcfb',gridspec_kw=dict(height_ratios=[1.5,1],hspace=.34,wspace=.22))
for c,(k,f,ti,xl,yl,st,opt) in enumerate((('ackley',ack,'Ackley: nhiều hố nhỏ',(-3.5,5.5),(-5,4),[0,2,4,6,8,10,12],(0,0)),('rosen',ros,'Rosenbrock: thung lũng cong',(-1.9,1.5),(-.7,2.1),[0,6,12,24,30,36,42,48,60],(1,1)))):
    a=ax[0,c];x,y=np.linspace(*xl,400),np.linspace(*yl,400);G=np.stack(np.meshgrid(x,y),-1).reshape(-1,2);Z=f(G).reshape(400,400);Z=np.log10(Z+.05) if k=='rosen' else Z
    a.contourf(x,y,Z,16,cmap='Greys',alpha=.38);o=R[k];P=np.array([q['m'] for q in o]);a.plot(*P.T,color=BL,lw=2,zorder=3)
    for t in st:
        q=o[t];w,v=np.linalg.eigh(np.array(q['C']));a.add_patch(Ellipse(q['m'],*(2*np.sqrt(w)),angle=np.degrees(np.arctan2(v[1,0],v[0,0])),fill=False,ec=BL,lw=1.3,zorder=3));a.plot(*q['m'],'o',ms=5,color=BL,mec='#fcfcfb',mew=1,zorder=4)
    a.plot(*opt,marker='*',ms=17,color='#0b0b0b',mec='#fcfcfb',mew=1.2,zorder=5);a.set(xlim=xl,ylim=yl,xlabel='x₁',ylabel='x₂');a.set_title(ti,loc='left',fontsize=14,fontweight='bold')
    a.annotate('bắt đầu',P[0],xytext=((8,-16) if c==0 else (-48,12)),textcoords='offset points',fontsize=11);a.annotate('tối ưu',opt,xytext=(10,8),textcoords='offset points',fontsize=11)
    b=ax[1,c];n=70;r=[q['r2']*100 for q in o[:n]];b.set_facecolor('#fcfcfb');b.plot(r,color=BL,lw=2);i=int(np.argmin(r));b.plot(i,r[i],'o',ms=8,color=BL,mec='#fcfcfb',mew=2);b.annotate(('rộng ngang một hố:\n' if c==0 else 'chỗ thung lũng cong:\n')+f'còn {r[i]:.0f}%',(i,r[i]),xytext=(14,-4),textcoords='offset points',fontsize=11,va='center')
    b.set(ylim=(40,104),xlim=(0,n),xlabel='Thế hệ',ylabel='% giải thích được');b.set_title('Fitness mà gene và cặp gene giải thích được',loc='left',fontsize=11.5);b.grid(axis='y',color='#e8e7e2',lw=.8);b.set_axisbelow(True)
    for s in('top','right'):b.spines[s].set_visible(False);a.spines[s].set_visible(False)
F.savefig('../out/RA_ackley_rosenbrock.png',dpi=130,bbox_inches='tight')
