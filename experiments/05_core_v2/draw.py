import numpy as np,json,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from PIL import Image
from dyn import *
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.edgecolor':'#c9c8c2','text.color':'#0b0b0b','axes.labelcolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e'})
BL='#257de0';BG='#fcfcfb'
CF=[('Ackley',ack,np.zeros(2),(3,-2),2.,.05,(-3.6,5),(-4.6,4.6),lambda z:z),('Rosenbrock',ros,np.ones(2),(-1.2,1),.5,.01,(-2,3.4),(-.9,4.2),lambda z:np.log10(z+.05))]
# 1) static 3D landscapes with trajectories
F=plt.figure(figsize=(8.2,13.2),facecolor=BG)
for k,(nm,f,opt,m0,s0,v,xl,yl,tr) in enumerate(CF):
    xl2,yl2=((-4,5),(-5,4)) if k==0 else ((-1.7,1.6),(-.6,2.2))
    a=F.add_subplot(2,1,k+1,projection='3d',computed_zorder=False,facecolor=BG);x,y=np.linspace(*xl2,220),np.linspace(*yl2,220);X,Y=np.meshgrid(x,y);Z=tr(f(np.c_[X.ravel(),Y.ravel()])).reshape(X.shape)
    a.plot_surface(X,Y,Z,cmap='Greys',alpha=.75,rcount=110,ccount=110,lw=0,antialiased=True,vmin=Z.min()-.6*np.ptp(Z),vmax=Z.max()+.5*np.ptp(Z),zorder=1)
    h=run(f,opt,np.zeros((90,2)),m0,s0,60,0,'shape',mut=0);P=np.array([q[5] for q in h]);zp=tr(f(P))+.03*np.ptp(Z)
    a.plot(P[:,0],P[:,1],zp,color=BL,lw=2.6,zorder=5);s=list(range(0,90,3));a.plot(P[s,0],P[s,1],zp[s],'o',ms=5,color=BL,mec=BG,mew=.8,zorder=6)
    a.plot([opt[0]],[opt[1]],[tr(f(opt[None]))[0]+.03*np.ptp(Z)],'*',ms=20,color='#0b0b0b',mec=BG,mew=1.2,zorder=7);a.text(P[0,0],P[0,1],zp[0]+.1*np.ptp(Z),'bắt đầu',zorder=8);a.text(opt[0]+.25,opt[1],tr(f(opt[None]))[0]+.1*np.ptp(Z),'tối ưu',zorder=8)
    a.view_init(52 if k==0 else 48,-58 if k==0 else -70);a.set_title(nm+(' (độ cao: loss)' if k==0 else ' (độ cao: log loss)'),fontsize=15,fontweight='bold');a.set_xlabel('x₁');a.set_ylabel('x₂');a.set_zticks([]);print(nm,"static gens to 1e-6:",next(i for i,q in enumerate(h) if q[1]<1e-6))
F.subplots_adjust(0,0.02,1,.97,hspace=.06);F.savefig('../out/LI_landscape_3d.png',dpi=120)
# 2) moving optimum GIF
G=280;W=80;R=[]
F,ax=plt.subplots(2,2,figsize=(9,6.6),dpi=84,facecolor=BG,gridspec_kw=dict(height_ratios=[2.6,1],hspace=.3,wspace=.2,left=.07,right=.98,top=.93,bottom=.09));A=[]
for k,(nm,f,opt,m0,s0,v,xl,yl,tr) in enumerate(CF):
    c=path(v,G,W);h=run(f,opt,c,m0,s0,60,1,'shape',mut=.05*s0,keep=True);d=np.array([q[0] for q in h]);print(nm,"moving v",v,"median dist after move",np.median(d[W+20:]).round(3),"max",d[W+20:].max().round(3),"median loss",np.median([q[1] for q in h[W+20:]]).round(4),"optimum travelled",v*(G-W))
    a=ax[0,k];bx=(xl[0]-3.2,xl[1]+3.2);by=(yl[0]-3.2,yl[1]+3.2);x,y=np.linspace(*bx,900),np.linspace(*by,900);X,Y=np.meshgrid(x,y);Z=tr(f(np.c_[X.ravel(),Y.ravel()])).reshape(X.shape);lo,hi=Z.min(),np.percentile(Z,88);Zq=np.floor(np.clip((Z-lo)/(hi-lo),0,1)*13)/13
    im=a.imshow(Zq,origin='lower',extent=(*bx,*by),cmap='Greys',vmin=-.25,vmax=2.1,interpolation='bilinear',aspect='auto');a.set(xlim=xl,ylim=yl);a.set_title(nm,loc='left',fontweight='bold')
    tl,=a.plot([],[],color=BL,lw=1.8);ot,=a.plot([],[],color='#0b0b0b',lw=1,ls=':');pt,=a.plot([],[],'o',ms=3.6,color=BL,alpha=.6,mec='none');st,=a.plot([],[],'*',ms=16,color='#0b0b0b',mec=BG,mew=1)
    b=ax[1,k];b.set_facecolor(BG);b.semilogy(np.maximum(d,1e-3),color='#c9c8c2',lw=1.5);ln,=b.semilogy([],[],color=BL,lw=2);b.axvline(W,color='#52514e',lw=1,ls=':');b.text(W+4,2.2,'tối ưu bắt đầu di chuyển',fontsize=10);b.set(xlim=(0,G),ylim=(1e-3,6),xlabel='Thế hệ');b.set_title('Khoảng cách tới tối ưu',loc='left',fontsize=11)
    for s in('top','right'):b.spines[s].set_visible(False)
    M=np.array([q[5] for q in h]);A.append((im,bx,by,tl,ot,pt,st,ln,c,h,M,opt,d))
fr=[]
idx=list(range(0,40,2))+list(range(40,W,4))+list(range(W,G,3))
for t in idx:
    for im,bx,by,tl,ot,pt,st,ln,c,h,M,opt,d in A:
        im.set_extent((bx[0]+c[t,0],bx[1]+c[t,0],by[0]+c[t,1],by[1]+c[t,1]));u=max(0,t-60);tl.set_data(M[u:t+1].T);ot.set_data((c[max(W,u):t+1]+opt).T);pt.set_data(h[t][7].T);st.set_data([opt[0]+c[t,0]],[opt[1]+c[t,1]]);ln.set_data(np.arange(t+1),np.maximum(d[:t+1],1e-3))
    for q,a in zip(CF,ax[0]):a.set(xlim=q[6],ylim=q[7])
    F.canvas.draw();fr.append(Image.fromarray(np.asarray(F.canvas.buffer_rgba())[...,:3].copy()))
pal=fr[60].quantize(96);Q=[f.quantize(palette=pal,dither=0) for f in fr];Q[0].save('../out/LI_moving_optimum.gif',save_all=True,append_images=Q[1:],duration=[90]*(len(Q)-1)+[1500],loop=0,optimize=False)
fr[len(fr)*2//3].save('mid.png');print(len(fr))
