"""Digits MLP 64-16-10. RA on weights: Gaussian family, FIXED isotropic covariance s^2 I, mean inheritance, c=0, weights exp(-b L)>=0, b non-decreasing.
split: 1200 train / 200 val (tuning only) / 397 test; new split and init per seed"""
import numpy as np,time,csv,sys
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from ra import pick_b,lw
Xa,ya=load_digits(return_X_y=True);Xa=(Xa/16).astype(np.float32);Y=np.eye(10,dtype=np.float32)
H=16;sz=[64*H,H,H*10,10];ix=np.cumsum([0]+sz);d=ix[-1];hid=ix[2];N=100;BS=100;T=3000
def data(s):
    X,Xt,y,yt=train_test_split(Xa,ya,test_size=397,random_state=s,stratify=ya);return X[:1200],y[:1200],X[1200:],y[1200:],Xt,yt
def un(t):
    q=t.shape[:-1];return t[...,:ix[1]].reshape(q+(64,H)),t[...,ix[1]:hid].reshape(q+(1,H)),t[...,hid:ix[3]].reshape(q+(H,10)),t[...,ix[3]:].reshape(q+(1,10))
def fw(t,x,act):
    A,b,C,c=un(t);u=x@A+b;h=np.tanh(u) if act=="tanh" else np.where(u>=0,np.float32(1),np.float32(-1));return u,h,h@C+c
def ce(z,y):
    m=z.max(-1);return (m+np.log(np.exp(z-m[...,None]).sum(-1))-z[...,np.arange(len(y)),y]).mean(-1)
acc=lambda t,X,y,act:float((fw(t,X,act)[2].argmax(-1)==y).mean())
def init(r):
    t=np.zeros(d,np.float32);t[:ix[1]]=r.standard_normal(ix[1])/8*1.5;t[ix[1]:hid]=r.standard_normal(H)*.5;t[hid:ix[3]]=r.standard_normal(16*10)/4;return t
def grad(t,x,y,act,ste=True):
    u,h,z=fw(t,x,act);p=np.exp(z-z.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True);e=(p-Y[y])/len(x);C=t[hid:ix[3]].reshape(H,10)
    dh=(e@C.T)*((1-h*h) if act=="tanh" else (abs(u)<1)*float(ste))    # STE = clipped identity; ste=False: the true (zero) derivative
    return np.concatenate([(x.T@dh).ravel(),dh.sum(0),(h.T@e).ravel(),e.sum(0)]).astype(np.float32)
CK=(90,300,1000,3000)
def run_ra(D,s,sig,al,rho,act,frozen,T=T):
    X,y=D[:2];r=np.random.default_rng([s,7]);m=init(r);b=None;ck={};es=[];t0=time.time();lo=hid if frozen else 0
    for t in range(1,T+1):
        B=r.integers(0,len(X),BS);e=np.zeros((N//2,d),np.float32);e[:,lo:]=sig*r.standard_normal((N//2,d-lo),dtype=np.float32)
        e=np.concatenate([e,-e]);L=ce(fw(m+e,X[B],act)[2],y[B]).astype(float)[None]
        b=pick_b(L,1e-3/L.std(1),rho*N,1e6) if b is None else pick_b(L,b,rho*N,2.)
        w=lw(b,L)[0];assert w.min()>=0;es.append(1/(w*w).sum())
        m=m+(al*(1-.9*t/T)*(w@e)).astype(np.float32)     # = (1-a)m + a*sum_i w_i theta_i
        if t in CK:ck[t]=acc(m,D[4],D[5],act)
    return m,ck,time.time()-t0,(np.mean(es[-100:])/N,b[0])
def run_bp(D,s,lr,opt,act,mode,T=T):
    X,y=D[:2];r=np.random.default_rng([s,7]);m=init(r);M=V=0;ck={};t0=time.time()
    for t in range(1,T+1):
        B=r.integers(0,len(X),BS);g=grad(m,X[B],y[B],act,mode!="true")
        if mode=="frozen":g[:hid]=0
        e=lr*(1-.9*t/T)
        if opt=="adam":M=.9*M+.1*g;V=.999*V+.001*g*g;m=m-(e*(M/(1-.9**t))/(np.sqrt(V/(1-.999**t))+1e-8)).astype(np.float32)
        else:m=m-np.float32(e)*g
        if t in CK:ck[t]=acc(m,D[4],D[5],act)
    return m,ck,time.time()-t0,(0,0)
if __name__=="__main__":
    g=lambda D:0
    D=data(50);t=init(np.random.default_rng(0)).astype(np.float64);X,y=D[0][:50],D[1][:50];G=grad(t,X,y,"tanh");k=np.random.default_rng(1).choice(d,30);E=np.eye(d)
    print("gradcheck",max(abs((ce(fw(t+1e-5*E[i],X,"tanh")[2],y)-ce(fw(t-1e-5*E[i],X,"tanh")[2],y))/2e-5-G[i]) for i in k))
    tt=init(np.random.default_rng(0));q=time.time();[grad(tt,D[0][:100],D[1][:100],"tanh") for _ in range(2000)];a=time.time()-q;q=time.time();[ce(fw(tt,D[0][:100],"tanh")[2],D[1][:100]) for _ in range(2000)];f=time.time()-q;print("measured backprop/forward time ratio %.2f"%(a/f))
    if "quick" in sys.argv:
        for sig in(.05,.1,.2):
            for al in(.3,1.):
                m,ck,tm,i=run_ra(D,50,sig,al,.3,"tanh",False,1000);print(sig,al,acc(m,D[2],D[3],"tanh"),ck,"%.1fs"%tm,i,flush=True)
        sys.exit()
    W=csv.writer(open("results.csv","a"))
    RC=[(.05,.3,.3),(.05,1.,.3),(.1,.3,.3),(.1,1.,.3),(.2,.3,.3),(.1,1.,.1)];AC=[(l,"adam") for l in(.001,.003,.01,.03,.1,.3)];SC=[(l,"sgd") for l in(.03,.1,.3,1.,3.,10.)]
    J=[]
    for act in("tanh","sign"):
        J+=[("RA learned hidden",act,run_ra,RC,(False,)),("RA frozen hidden",act,run_ra,RC,(True,)),("Adam "+("backprop" if act=="tanh" else "STE"),act,run_bp,AC,("full",)),("SGD "+("backprop" if act=="tanh" else "STE"),act,run_bp,SC,("full",)),("Adam frozen hidden",act,run_bp,AC,("frozen",))]
    J.append(("Adam true gradient (hidden grad = 0)","sign",run_bp,AC,("true",)))
    for name,act,fn,cf,ex in J:
        val=[]
        for c in cf:
            m=fn(D,50,*c,act,*ex,T=600 if fn is run_ra else T)[0];val.append((acc(m,D[2],D[3],act),-float(ce(fw(m,D[2],act)[2],D[3]))))
        c=cf[max(range(len(cf)),key=lambda i:val[i])];R=[]
        for s in range(1,6):
            Ds=data(s);m,ck,tm,i=fn(Ds,s,*c,act,*ex);tr=acc(m,Ds[0],Ds[1],act);R.append([ck[k] for k in CK]+[tr,tm,i[0]])
            fp=T*N if fn is run_ra else 3*T;W.writerow(["B","digits-"+act,d,name,"/".join(map(str,c)),s,"test_acc=%.4f"%ck[T],"",fp,0 if fn is run_ra else T])
        R=np.array(R);q=np.percentile(R[:,3],[25,50,75])
        print("%-5s %-37s cfg %-15s test acc med %.3f [%.3f,%.3f] | at step 90/300/1000: %s | train %.3f | fwd-equiv %d | %.1fs/run | ESS/N %.2f"%(act,name,"/".join(map(str,c)),q[1],q[0],q[2],"/".join("%.3f"%v for v in np.median(R[:,:3],0)),np.median(R[:,4]),fp,np.median(R[:,5]),np.median(R[:,6])),flush=True)
