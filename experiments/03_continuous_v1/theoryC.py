"""Infinite-population checks by quadrature. (1) continuous Gaussian family, mean+cov inheritance; (2) discretised Gaussian family
(exponential family T=(x,x^2) on a finite grid), where the D^2 bound of Thm 2 applies literally."""
import numpy as np,csv
rng=np.random.default_rng(0);x=np.linspace(-30,30,24001);h=x[1]-x[0]
lse=lambda a:(lambda m:m+np.log(np.exp(a-m).sum()))(a.max())
def rl():
    k=rng.integers(3,9);c=rng.uniform(-6,6,k);a=rng.uniform(.2,3,k);s=rng.uniform(.15,1.5,k)
    L=.02*rng.random()*x**2-(a*np.exp(-(x[:,None]-c)**2/(2*s*s))).sum(1)
    if rng.random()<.4:L=np.floor(3*L)/3          # discontinuous variant
    if rng.random()<.3:L=L+rng.uniform(0,2)*np.cos(rng.uniform(2,9)*x)
    return L-L.min()
kl=lambda m0,v0,m,v:.5*(v0/v+(m-m0)**2/v-1+np.log(v/v0))
worst=[-9,-9,-9];n=0;minsd=9;skip=0
for tr in range(400):
    L=rl();b=10.**rng.uniform(-1,3);al=rng.choice([.1,.5,1.]);c=rng.choice([0,.01,.3]);m0,v0=0.,9.;m,v=rng.uniform(-5,5),rng.uniform(.3,3)**2
    def Fr(m,v,b,c):
        lp=-(x-m)**2/(2*v)-.5*np.log(2*np.pi*v)+np.log(h);la=lp-b*L;Z=lse(la);return -Z/b+c/b*kl(m0,v0,m,v),lp,la-Z
    F,lp,lq=Fr(m,v,b,c)
    for t in range(60):
        q=np.exp(lq);A=al/(1+c);mq=q@x;vq=q@(x-mq)**2;mn=(1-al)*m+A*mq+A*c*m0
        vn=(1-al)*(v+(m-mn)**2)+A*(vq+(mq-mn)**2)+A*c*(v0+(m0-mn)**2)
        if vn<(8*h)**2:skip+=1;break         # grid no longer resolves the Gaussian
        F1,lp1,lq1=Fr(mn,vn,b,c)             # Thm1: b(F-F1) >= (1/A)[KL(p'||p)+(1-al)KL(p||p')]
        rhs=(kl(mn,vn,m,v)+(1-al)*kl(m,v,mn,vn))/A
        worst[0]=max(worst[0],F1-F);worst[1]=max(worst[1],(rhs-b*(F-F1))/(1+rhs))
        b2,c2=b*rng.choice([1,1.5,10]),c*rng.choice([1,.7]);b2=min(b2,1e4);F2,lp1,lq1=Fr(mn,vn,b2,c2);worst[2]=max(worst[2],F2-F)   # Thm3 with annealing
        m,v,b,c,F,lq=mn,vn,b2,c2,F2,lq1;n+=1;minsd=min(minsd,v**.5)
print("C1 continuous Gaussian: steps",n,"| max F increase, fixed b: %.2e | max Thm1 lower-bound violation (rel) %.2e | max F increase with annealing jumps up to 10x: %.2e | min sd %.1e, runs stopped at grid limit %d"%(*worst,minsd,skip))
# 2-D full covariance
g=np.linspace(-8,8,401);X=np.stack(np.meshgrid(g,g,indexing="ij"),-1).reshape(-1,2);w2=-9;n2=0;h2=(g[1]-g[0])**2
def lN(m,S):D=X-m;return -.5*((D@np.linalg.inv(S))*D).sum(1)-.5*np.log(np.linalg.det(2*np.pi*S))+np.log(h2)
for tr in range(40):
    k=6;c=rng.uniform(-4,4,(k,2));L=-(rng.uniform(.3,3,k)*np.exp(-((X[:,None]-c)**2).sum(-1)/(2*rng.uniform(.3,1.5,k)**2))).sum(1);L-=L.min();b=10.**rng.uniform(0,2.5);al=rng.choice([.3,1.]);m=rng.uniform(-2,2,2);S=np.eye(2)*2.
    F=None
    for t in range(25):
        la=lN(m,S)-b*L;Z=lse(la);F1=-Z/b
        if F is not None:w2=max(w2,F1-F);n2+=1
        F=F1;q=np.exp(la-Z);mq=q@X;Sq=((X-mq)*q[:,None]).T@(X-mq);mn=(1-al)*m+al*mq;o=np.outer
        S=(1-al)*(S+o(m-mn,m-mn))+al*(Sq+o(mq-mn,mq-mn));m=mn
        if np.linalg.eigvalsh(S)[0]<(4*(g[1]-g[0]))**2:break
print("C2 2-D full covariance: steps",n2,"max F increase %.2e"%w2)
# finite grid family: natural-gradient identity, D^2 bound, O(1/T)
u=np.linspace(-1,1,401);T=np.stack([u,u*u],1);D2=((T[:,None]-T[None])**2).sum(-1).max()
def P(l):a=T@l;a=a-lse(a);return a
def proj(mu,l):   # Newton with backtracking on the convex dual A(l)-l.mu
    f=lambda l:lse(T@l)-l@mu
    for _ in range(200):
        p=np.exp(P(l));e=p@T-mu
        if abs(e).max()<1e-13:break
        s=np.linalg.solve(((T-p@T)*p[:,None]).T@(T-p@T)+1e-15*np.eye(2),e);k=1.
        while f(l-k*s)>f(l)+1e-15 and k>1e-6:k/=2
        l=l-k*s
    return l
W=csv.writer(open("theory_rate.csv","w"));W.writerow("run,b,c,alpha,T,Phi,min_grad_sq,bound_D2,monotone_viol".split(","));bad=0;mx=-9;iderr=0;sl=[]
for run in range(12):
    L=np.interp(u,x/8,rl());b=float(10**rng.uniform(.3,2));c=float(rng.choice([.05,.3]));al=float(rng.choice([.1,.5,1.]));l=np.zeros(2);lp0=P(l);p0=np.exp(lp0);l=np.array([rng.uniform(-2,2),0.])
    Phi=lambda l:lse(P(l)-b*L)-c*(p0@(lp0-P(l)));f0=Phi(l);best=np.inf;prev=f0;supPhi=0.;gs=[]
    for t in range(1,3001):
        lp=P(l);p=np.exp(lp);q=lp-b*L;q=np.exp(q-lse(q));gr=q@T-p@T+c*(p0@T-p@T);best=min(best,gr@gr)
        if t==1:
            fd=np.array([(Phi(l+e)-Phi(l-e))/2e-5 for e in 1e-5*np.eye(2)]);iderr=max(iderr,abs(fd-gr).max())
        bd=D2*(1+c)*(supPhi-f0)/(2*al*t);bad+=best>bd
        l=proj(p@T+al/(1+c)*gr,l);f=Phi(l);mx=max(mx,prev-f);prev=f;gs.append(best)
        if t in(1,2,5,10,20,50,100,200,500,1000,2000,3000):W.writerow([run,"%.3g"%b,c,al,t,"%.8g"%f,"%.4e"%best,"%.4e"%bd,"%.1e"%mx])
    sl.append((gs[9],gs[99],gs[999]))
print("C3 finite-grid family: grad identity err %.1e | max Phi decrease %.1e | times above D^2 bound %d of 36000 | median min|grad|^2 at T=10,100,1000:"%(iderr,mx,bad),np.median(sl,0))
