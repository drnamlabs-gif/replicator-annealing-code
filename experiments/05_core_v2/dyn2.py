from dyn import *
for nm,f,opt,m0,s0,muts in(('ackley',ack,np.zeros(2),(3,-2),2.,(0,.1,.2,.3,.4)),('rosen',ros,np.ones(2),(-1.2,1),.5,(0,.02,.05,.1,.2))):
    for mut in muts:
        o=[]
        for v in(0,.02,.05,.1,.2):
            D=[];Ls=[];lost=0
            for s in range(5):
                h=run(f,opt,path(v,260,60),m0,s0,60,s,'adapt',mut=mut);D.append(np.median([x[0] for x in h[110:]]));Ls.append(np.median([x[1] for x in h[110:]]));
            o.append("v%.2f d=%.3f/%.3f L=%.2g"%(v,np.median(D),max(D),np.median(Ls)))
        print(nm,"mut",mut,"|"," | ".join(o),flush=True)
