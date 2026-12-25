import os
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np,json
ack=lambda X:-20*np.exp(-.2*np.sqrt((X**2).mean(1)))-np.exp(np.cos(2*np.pi*X).mean(1))+20+np.e
ros=lambda X:(100*(X[:,1:]-X[:,:-1]**2)**2+(1-X[:,:-1])**2).sum(1)
def feats(Z):
    d=Z.shape[1];i,j=np.triu_indices(d);return np.c_[np.ones(len(Z)),Z,Z[:,i]*Z[:,j]],i,j
def grad(Z,L,w):
    F,i,j=feats(Z);s=np.sqrt(w)[:,None];th=np.linalg.lstsq(s*F,s[:,0]*L,rcond=None)[0];d=Z.shape[1];H=np.zeros((d,d));H[i,j]=th[1+d:];H=H+H.T;return th[1:1+d],H,L-F@th
def step(m,La,A,g,H,b,a,m0,L0):
    Ai=np.linalg.inv(A);gx=Ai.T@g;Hx=Ai.T@H@Ai;Ln=(1-a)*La+a*(L0+b*Hx);ev=np.linalg.eigvalsh(Ln)
    if ev[0]<=1e-12:return None
    return np.linalg.solve(Ln,(1-a)*La@m+a*(L0@m0+b*(Hx@m-gx))),Ln
def KL(m,La,q,Lq):
    d=len(m);C=np.linalg.inv(La);return .5*(np.trace(Lq@C)+(m-q)@Lq@(m-q)-d+np.linalg.slogdet(La)[1]-np.linalg.slogdet(Lq)[1])
def exact2d(f,m0,s0,T,cap=6.,g=1.3,nq=90):
    x,w=np.polynomial.hermite_e.hermegauss(nq);w=w/w.sum();Z=np.stack(np.meshgrid(x,x,indexing='ij'),-1).reshape(-1,2);w=np.outer(w,w).ravel();kp=w>1e-18;Z=Z[kp];w=w[kp]/w[kp].sum()
    m=np.array(m0,float);La=np.eye(2)/s0**2;L0=La.copy();mm=m.copy();b=None;out=[];up=0;ie=0
    for t in range(T):
        A=np.linalg.cholesky(np.linalg.inv(La));L=f(m+Z@A.T);EL=w@L;sd=np.sqrt(w@(L-EL)**2)
        b=1/sd if b is None else max(b,min(b*g,cap/max(sd,1e-300)))
        gr,H,e=grad(Z,L,w);r2=1-(w@e**2)/sd**2;U=EL+KL(m,La,mm,L0)/b;a=.5
        out.append(dict(t=t,m=m.tolist(),C=np.linalg.inv(La).tolist(),EL=EL,U=U,b=b,r2=r2,Lm=f(m[None])[0]))
        while a>1e-9:
            q=step(m,La,A,gr,H,b,a,mm,L0)
            if q is not None:
                B=np.linalg.cholesky(np.linalg.inv(q[1]));E2=w@f(q[0]+Z@B.T);U2=E2+KL(*q,mm,L0)/b
                if U2<=U:break
            a/=2
        else:out[-1]['a']=0;break
        # identity check: E_{p'} eps = E_p'L - quadratic model
        P=(q[0]+Z@B.T-m)@np.linalg.inv(A).T;F,i,j=feats(P);F0,_,_=feats(Z);th=np.linalg.lstsq(np.sqrt(w)[:,None]*F0,np.sqrt(w)*L,rcond=None)[0];Ee=E2-w@(F@th)
        k1=KL(m,La,*q);k2=KL(*q,m,La);rhs=(-(1/a-1)*(k1+k2)-k1+b*Ee)/b
        if b*(abs(U)+1)<1e9:ie=max(ie,abs(U2-U-rhs)/(abs(U)+1e-3))
        out[-1]['a']=a;up+=U2>U;m,La=q
    return out,up,ie
def finite(f,d,m0,s0,N,B,seed,cap=6.,g=1.3):
    r=np.random.default_rng(seed);m=np.full(d,m0,float);La=np.eye(d)/s0**2;L0=La.copy();mm=m.copy();b=None;best=1e9;ev=0;h=[]
    while ev+N<=B:
        C=np.linalg.inv(La);A=np.linalg.cholesky((C+C.T)/2);Z=r.standard_normal((N,d));L=f(m+Z@A.T);ev+=N;best=min(best,L.min());sd=L.std();h.append((ev,best))
        if sd<1e-13:break
        b=1/sd if b is None else max(b,min(b*g,cap/sd));gr,H,e=grad(Z,L,np.ones(N)/N);a=min(.5,1/(1+b*e.std()*np.sqrt(N/(N-(d+1)*(d+2)/2))))
        while True:
            q=step(m,La,A,gr,H,b,a,mm,L0)
            if q is not None and np.linalg.eigvalsh(A.T@q[1]@A)[0]>.3:break
            a/=2
        m,La=q
    return best,ev,h
if __name__=="__main__":
    R={}
    for nm,f,m0,s0 in(('ackley',ack,(3.,-2.),2.),('rosen',ros,(-1.2,1.),.5)):
        o,up,ie=exact2d(f,m0,s0,150);R[nm]=o;print(nm,"gens",len(o),"U increases",up,"identity rel err %.1e"%ie)
        for q in o[:12]+o[12::12]:print("  t%3d m=(%.3f,%.3f) sd=(%.3f,%.3f) EL %.4g U %.4g b %.3g R2 %.3f a %s"%(q['t'],*q['m'],q['C'][0][0]**.5,q['C'][1][1]**.5,q['EL'],q['U'],q['b'],q['r2'],q.get('a')))
    json.dump(R,open('traj.json','w'))
    import cma
    for nm,f,m0,s0 in(('ackley',ack,3.,2.),('rosen',ros,0.,.5)):
        for d in(2,10):
            N=60 if d==2 else 300;B=20000*(1 if d==2 else 5);v=finite(f,d,m0,s0,N,B,0)
            es=cma.CMAEvolutionStrategy([m0]*d,s0,{'verbose':-9,'seed':1,'maxfevals':B});es.optimize(lambda z:f(np.array(z)[None])[0])
            ev=[e for e,bb in v[2] if bb<1e-6];print(nm,d,"evo best %.3g ev %d first<1e-6 %s | CMA %.3g ev %d"%(v[0],v[1],ev[:1],es.result.fbest,es.result.evaluations),flush=True)
