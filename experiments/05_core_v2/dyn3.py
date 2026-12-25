from dyn import *
for nm,f,opt,m0,s0,muts in(('ackley',ack,np.zeros(2),(3,-2),2.,(.1,.2,.3)),('rosen',ros,np.ones(2),(-1.2,1),.5,(.02,.05,.1,.2))):
    for mut in muts:
        o=[]
        for v in(0,.005,.01,.02,.05,.1):
            D=[];Ls=[]
            for s in range(5):
                h=run(f,opt,path(v,300,80),m0,s0,60,s,'shape',mut=mut);D.append(np.median([x[0] for x in h[130:]]));Ls.append(np.median([x[1] for x in h[130:]]))
            o.append("v%.3f d=%.3f/%.3f L=%.2g"%(v,np.median(D),max(D),np.median(Ls)))
        print(nm,"floor",mut,"|"," | ".join(o),flush=True)
o=[]
for v in(0,.005,.01,.02,.05,.1):
    H=[run(ros,np.ones(2),path(v,300,80),(-1.2,1),.5,60,s,'adapt') for s in range(5)];o.append("v%.3f d=%.3f L=%.2g"%(v,np.median([[x[0] for x in h[130:]] for h in H]),np.median([[x[1] for x in h[130:]] for h in H])))
print("rosen no floor |"," | ".join(o))
