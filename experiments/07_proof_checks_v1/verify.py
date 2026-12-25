"""Exact-enumeration checks for Replicator Annealing. Run: python3 verify.py [test names]  (seeded; single thread; ~minutes)
slack = LHS-RHS of a claimed ">=" inequality, divided by scale 1+|Phi|+|Phi'|; negative beyond ~1e-9 = violation."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, itertools, time, sys
ONLY=sys.argv[1:]   # optional: names of test functions to run
from scipy.special import logsumexp as lse, xlogy
rng=np.random.default_rng(0); T0=time.time(); FAIL=[]
def bits(d): return np.array(list(itertools.product([0,1],repeat=d)),float)
B={d:bits(d) for d in range(1,9)}
def report(name,n,worst,tol=1e-9,kind="slack"):
    ok=worst>=-tol
    if not ok: FAIL.append(name)
    print(f"[{'ok' if ok else 'VIOLATED'}] {name}: cases={n} worst {kind}={worst:.3e}",flush=True)
def E(lr,f): return float(np.sum(np.exp(lr)*f))
def KL(lp,lq): return E(lp,lp-lq)
def randL(X):
    n,d=X.shape; k=rng.integers(5)
    if k==0: return rng.random(n)
    if k==1: return rng.exponential(1,n)**3
    if k==2: return rng.integers(0,3,n).astype(float)
    if k==3: J=rng.normal(size=(d,d)); v=np.einsum('ni,ij,nj->n',X,J,X); return v-v.min()
    u=X.sum(1); return np.where(u==d,0.,1+u)             # deceptive trap
def randb(): return 10**rng.uniform(-3,4)
def randa(): return 1. if rng.random()<.3 else rng.uniform(.01,1)
def randc(): return 0. if rng.random()<.3 else 10**rng.uniform(-4,1.5)
def pool(lp,lp0,L,b,a,c):
    lw=lp-b*L; lZ=lse(lw); lq=lw-lZ
    t=[lq+np.log(a/(1+c))]
    if a<1: t.append(lp+np.log1p(-a))
    if c>0: t.append(lp0+np.log(a*c/(1+c)))
    return lZ,lq,lse(np.array(t),axis=0)
def Phi(lp,lp0,L,b,c): return lse(lp-b*L)-(c*KL(lp0,lp) if c>0 else 0)
# ---- families: projection of a log-pool lr
def lm(lr,m): return lse(lr[m]) if m.any() else -np.inf
def proj_prod(X,lr):
    l1=np.array([lm(lr,X[:,i]==1) for i in range(X.shape[1])]); l0=np.array([lm(lr,X[:,i]==0) for i in range(X.shape[1])])
    s=np.logaddexp(l1,l0); l1-=s; l0-=s
    return X@l1+(1-X)@l0, l1, l0
def pairs(X,lr):
    d=X.shape[1]; r=np.exp(lr); X2=np.concatenate([1-X,X],1); P=X2.T@(r[:,None]*X2)
    return P,d
def proj_tree(X,lr,edges=None):
    d=X.shape[1]; xi=X.astype(int); n1=np.zeros((d,2)); n2={}
    for i in range(d):
        for u in (0,1): n1[i,u]=lm(lr,xi[:,i]==u)
    def pr(i,j):
        if (i,j) not in n2: n2[(i,j)]=np.array([[lm(lr,(xi[:,i]==u)&(xi[:,j]==v)) for v in (0,1)] for u in (0,1)])
        return n2[(i,j)]
    if edges is None:
        W={}
        for i in range(d):
            for j in range(i+1,d):
                M=pr(i,j); W[(i,j)]=float(np.sum(np.exp(M)*(M-n1[i][:,None]-n1[j][None])))
        comp=list(range(d)); edges=[]
        for (i,j) in sorted(W,key=W.get,reverse=True):
            if comp[i]!=comp[j]:
                edges.append((i,j)); o,nw=comp[i],comp[j]; comp=[nw if z==o else z for z in comp]
    lp=sum(n1[i][xi[:,i]] for i in range(d))
    for (i,j) in edges: lp=lp+pr(i,j)[xi[:,i],xi[:,j]]-n1[i][xi[:,i]]-n1[j][xi[:,j]]
    return lp-lse(lp),edges
def randtree(d): return [(int(rng.integers(0,j)),j) for j in range(1,d)]
def safe(*v): return all(np.all(np.isfinite(x)) for x in v)

# ================= Thm 1 + Thm 2, product family
def t12_product(n=6000):
    w1=w2=w3=w4=np.inf; wid=0
    for _ in range(n):
        d=int(rng.integers(1,9)); X=B[d]; L=randL(X); b,a,c=randb(),randa(),randc()
        lp,l1,l0=proj_prod(X,np.log(rng.dirichlet(np.full(2**d,rng.choice([.3,1,5])))+1e-12))
        lp0=np.full(2**d,-d*np.log(2)) if rng.random()<.5 else proj_prod(X,np.log(rng.dirichlet(np.ones(2**d))+1e-9))[0]
        lZ,lq,lr=pool(lp,lp0,L,b,a,c); lp2,m1,m0=proj_prod(X,lr)
        P1,P2=Phi(lp,lp0,L,b,c),Phi(lp2,lp0,L,b,c); sc=1+abs(P1)+abs(P2)
        g=E(lr,lp2-lp); k=KL(lp2,lp); kb=KL(lp,lp2); low=(1+c)/a*(g+(1-a)*kb)
        w1=min(w1,(P2-P1-low)/sc); w2=min(w2,g+1e-15)
        lq2=lp2-b*L; lq2=lq2-lse(lq2); wid=max(wid,abs(P2-P1-low-KL(lq,lq2))/sc,abs(g-k)/(1+k))
        mu,mu2=np.exp(l1),np.exp(m1); gr=np.exp(lq)@X-mu+c*(np.exp(lp0)@X-mu)
        wid=max(wid,np.max(np.abs(mu2-mu-a/(1+c)*gr)))
        w3=min(w3,k-2*np.sum((mu2-mu)**2), kb-2*np.sum((mu2-mu)**2))
        w4=min(w4,(P2-P1-2*a*(2-a)/(1+c)*np.sum(gr**2))/sc)
    report("Thm1 product: gain >= lower bound",n,w1); report("Thm1 product: lower bound >=0",n,w2)
    report("Thm1/2 product: identities (gain-low=KL(q||q'), E_r log=KL(p'||p), mirror step), -max err",n,-wid,1e-8,"value")
    report("Thm2 product: KL >= 2||dmu||^2 (dimension free)",n,w3)
    report("Thm2 product: gain >= 2a(2-a)/(1+c)||grad||^2",n,w4)
def t2_rate(n=150,T=60):
    w=np.inf
    for _ in range(n):
        d=int(rng.integers(1,8)); X=B[d]; L=randL(X); b,a,c=randb(),randa(),randc()
        lp0=np.full(2**d,-d*np.log(2)); lp=proj_prod(X,np.log(rng.dirichlet(np.ones(2**d))+1e-6))[0]
        P=[Phi(lp,lp0,L,b,c)]; G=[]
        for t in range(T):
            _,lq,lr=pool(lp,lp0,L,b,a,c); mu=np.exp(lp)@X
            G.append(np.sum((np.exp(lq)@X-mu+c*(.5-mu))**2)); lp=proj_prod(X,lr)[0]
            w=min(w,((1+c)*(0-P[0])/(2*a*(2-a)*(t+1))-min(G))/(1+abs(P[0])))
    report("Thm2 rate: bound(sup Phi<=0) - min||grad||^2, every prefix",n*T,w)

# ================= Thm 1, tree family with learned structure
def t1_tree(n=1500):
    w1=w2=w3=np.inf; chg=0; gapmax=0
    for _ in range(n):
        d=int(rng.integers(2,8)); X=B[d]; L=randL(X); b,a,c=randb(),randa(),randc()
        lp,e=proj_tree(X,np.log(rng.dirichlet(np.ones(2**d))+1e-9),randtree(d)); lp0=np.full(2**d,-d*np.log(2))
        lZ,lq,lr=pool(lp,lp0,L,b,a,c); lp2,e2=proj_tree(X,lr); lp3,_=proj_tree(X,lr,e)
        P1,P2,P3=(Phi(z,lp0,L,b,c) for z in (lp,lp2,lp3)); sc=1+abs(P1)+abs(P2); chg+=set(e)!=set(e2)
        g=E(lr,lp2-lp); low=(1+c)/a*(g+(1-a)*KL(lp,lp2)); k=KL(lp3,lp)
        w1=min(w1,(P2-P1-low)/sc); w2=min(w2,g-k); gapmax=max(gapmax,abs(g-KL(lp2,lp)))
        w3=min(w3,(P3-P1-(1+c)/a*(k+(1-a)*KL(lp,lp3)))/sc)
    report(f"Thm1 Chow-Liu tree (structure changed in {chg})",n,w1); report("  tree: E_r log p'/p >= KL(refit old tree||p)",n,w2,1e-8)
    report("Thm1 fixed-tree refit",n,w3); print(f"     tree: max |E_r log(p'/p)-KL(p'||p)| = {gapmax:.3g}  (so the v1 equality FAILS once structure is learned)")
def tree_breakers(n=1500):
    bad=dict(locus=(0,None),rand=(0,None),unsm=(0,None)); cnt=dict(locus=0,rand=0,unsm=0)
    for _ in range(n):
        d=3; X=B[d]; L=randL(X); b=10**rng.uniform(-1,1); m=rng.uniform(.01,.3); c=2*m/(1-2*m); lp0=np.full(8,-3*np.log(2))
        lp,e=proj_tree(X,np.log(rng.dirichlet(np.ones(8))+1e-9),randtree(d))
        lZ,lq,lr=pool(lp,lp0,L,b,1.,c); P1=Phi(lp,lp0,L,b,c)
        H=(X[:,None]!=X[None]).sum(2); M=m**H*(1-m)**(d-H)
        for key,l2 in (("locus",proj_tree(X,np.log(np.exp(lq)@M))[0]),("rand",proj_tree(X,lr,randtree(d))[0]),
                       ("unsm",proj_tree(X,lr,proj_tree(X,lq)[1])[0])):
            D=Phi(l2,lp0,L,b,c)-P1; cnt[key]+=D<-1e-9
            if D<bad[key][0]: bad[key]=(D,dict(L=np.round(L,3).tolist(),b=round(b,3),m=round(m,3)))
    print("Tree-step variants that are NOT Thm 1 steps (times Phi_b,c decreased; worst):")
    for k,t in (("locus","per-locus bit-flip mutation instead of immigrants"),("rand","random structure mutation, no acceptance test"),("unsm","structure from unsmoothed q, parameters from r")):
        print(f"     {t}: {cnt[k]}/{n}, worst dPhi={bad[k][0]:.3g}")

# ================= Thm 1, Gaussian full covariance: W = sum of Gaussian bumps <=1 (closed form)
def gKL(m1,S1,m2,S2):
    d=len(m1); I=np.linalg.inv(S2); return .5*(np.trace(I@S1)+(m2-m1)@I@(m2-m1)-d+np.linalg.slogdet(S2)[1]-np.linalg.slogdet(S1)[1])
def spd(d,lo=-1.5,hi=1.5): Q=np.linalg.qr(rng.normal(size=(d,d)))[0]; return Q@np.diag(10**rng.uniform(lo,hi,d))@Q.T
def gsel(m,S,bumps):
    """returns log E_p W, mean, second moment of q"""
    ls,ms,Ss=[],[],[]; Si=np.linalg.inv(S); d=len(m)
    for lw,z,H in bumps:   # exp(lw - (x-z)'H(x-z)/2)
        C=np.linalg.inv(Si+H); C=(C+C.T)/2; mm=C@(Si@m+H@z); V=S+np.linalg.inv(H)
        ls.append(lw-.5*np.linalg.slogdet(np.eye(d)+S@H)[1]-.5*(m-z)@np.linalg.solve(V,m-z)); ms.append(mm); Ss.append(C)
    ls=np.array(ls); lZ=lse(ls); w=np.exp(ls-lZ); mq=sum(wi*mi for wi,mi in zip(w,ms))
    return lZ,mq,sum(wi*(Ci+np.outer(mi,mi)) for wi,Ci,mi in zip(w,Ss,ms))
def t1_gauss(n=5000):
    w1=np.inf; e=0
    for _ in range(n):
        d=int(rng.integers(1,3)); K=int(rng.integers(1,5)); a,c=randa(),randc()
        lw=np.log(rng.dirichlet(np.ones(K))); b=10**rng.uniform(-2,3)
        bumps=[(lw[k],rng.normal(size=d)*2,b*spd(d,-1,1)) for k in range(K)]
        m,S=rng.normal(size=d)*2,spd(d); m0,S0=rng.normal(size=d),spd(d)
        def P(m,S): return gsel(m,S,bumps)[0]-c*gKL(m0,S0,m,S)
        _,mq,Mq=gsel(m,S,bumps); f=lambda A,B,C:(1-a)*A+a*(B+c*C)/(1+c)
        m2=f(m,mq,m0); M2=f(S+np.outer(m,m),Mq,S0+np.outer(m0,m0)); S2=M2-np.outer(m2,m2); S2=(S2+S2.T)/2
        P1,P2=P(m,S),P(m2,S2); sc=1+abs(P1)+abs(P2)
        w1=min(w1,(P2-P1-(1+c)/a*(gKL(m2,S2,m,S)+(1-a)*gKL(m,S,m2,S2)))/sc)
    report("Thm1 Gaussian full-cov 1D/2D, multimodal W (closed form)",n,w1,1e-8)
def t1_gauss_grid(n=300):
    x=np.linspace(-40,40,160001); h=x[1]-x[0]; w1=np.inf
    lg=lambda m,v:-.5*(x-m)**2/v-.5*np.log(2*np.pi*v)+np.log(h)
    K=lambda m1,v1,m2,v2:.5*(v1/v2+(m1-m2)**2/v2-1+np.log(v2/v1))
    for _ in range(n):
        L=x**2/2+rng.uniform(0,20)*(1-np.cos(rng.uniform(1,6)*x)); b,a,c=10**rng.uniform(-2,1.5),randa(),randc()
        m,v,m0,v0=rng.normal()*2,10**rng.uniform(-1.5,1),rng.normal(),10**rng.uniform(-1,1)
        lw=lg(m,v)-b*L; Z=lse(lw); q=np.exp(lw-Z); f=lambda A,B_,C:(1-a)*A+a*(B_+c*C)/(1+c)
        m2=f(m,q@x,m0); v2=f(v+m*m,q@x**2,v0+m0**2)-m2**2; Z2=lse(lg(m2,v2)-b*L)
        P1,P2=Z-c*K(m0,v0,m,v),Z2-c*K(m0,v0,m2,v2)
        w1=min(w1,(P2-P1-(1+c)/a*(K(m2,v2,m,v)+(1-a)*K(m,v,m2,v2)))/(1+abs(P1)+abs(P2)))
    report("Thm1 Gaussian 1D Rastrigin-type L (quadrature)",n,w1,1e-7)

# ================= Thm 3
def t3(n=150,T=40):
    w=wl=np.inf; cup=0
    for i in range(n):
        d=int(rng.integers(1,8)); X=B[d]; L=randL(X); b=10**rng.uniform(-2,1); c=randc(); tree=i%3==0 and d>1
        lp0=np.full(2**d,-d*np.log(2)); lp=proj_prod(X,np.log(rng.dirichlet(np.ones(2**d))+1e-6))[0]; F=None
        for t in range(T):
            Fn=-Phi(lp,lp0,L,b,c)/b
            if F is not None: w=min(w,(F-Fn)/(1+abs(F)))
            wl=min(wl,Fn-L.min()+1e-15); F=Fn
            _,_,lr=pool(lp,lp0,L,b,randa(),c); lp=proj_tree(X,lr)[0] if tree else proj_prod(X,lr)[0]
            f=1+rng.exponential(.3) if rng.random()<.8 else 1+rng.exponential(5); b2=min(b*f,1e6)
            c2=c*(b2/b)*rng.uniform(.3,1); cup+=c2>c; b,c=b2,c2        # only c/b non-increasing
    report(f"Thm3 (relaxed: b up, c/b down; c itself rose {cup} times; random alpha_t; product+tree)",n*(T-1),w); report("Thm3 F>=min L",n*T,wl)

# ================= Thm 5
def t5(n=3000):
    w=ws=np.inf; tight=0
    for _ in range(n):
        d=int(rng.integers(1,8)); X=B[d]; L=randL(X); b=10**rng.uniform(-3,1); c=randc()
        p=rng.dirichlet(np.full(2**d,rng.choice([.2,1]))); 
        TT=X if d==1 or rng.random()<.5 else np.concatenate([X]+[X[:,[i]]*X[:,[j]] for i in range(d) for j in range(i+1,d)],1)
        lw=np.log(p+1e-300)-b*L; q=np.exp(lw-lse(lw)); C=lambda r:(TT-r@TT).T@(r[:,None]*(TT-r@TT)); R=b*(L.max()-L.min())
        Cp,Cq=C(p),C(q); 
        if R<200: w=min(w,np.linalg.eigvalsh(Cp-Cq*np.exp(-R)).min()); ws=min(ws,np.linalg.eigvalsh(Cq-np.exp(-R)*Cp).min())
    report("Thm5 Cov_p - e^{-bD}Cov_q >= 0 (min eig)",n,w); report("Thm5 Cov_q - e^{-bD}Cov_p >= 0 (min eig)",n,ws)
    s=1e-6; R=50.; print(f"     tightness: two-point p=(1e-6,1-1e-6), ratio 50: Var_q/Var_p = {R/(s*R+1-s)**2:.4f}")
def t5_rate(n=200,T=25):
    wB=wG=wP=wO=np.inf; m=0; info=None
    for i in range(n):
        simplex=i%2==0; d=int(rng.integers(1,6)); X=B[d] if not simplex else np.eye(int(rng.integers(2,7)))
        N=len(X); L=rng.random(N)**rng.choice([.2,1,5]); L=L-L.min(); c=10**rng.uniform(-2,1.5); a=randa()
        D=L.max(); 
        b=np.log1p(c)/D*rng.uniform(.02,.98); s=1+c-np.exp(b*D); rho=1-a*s/(1+c); Lp=(1+c)/a
        pr=(lambda l:l) if simplex else (lambda l:proj_prod(X,l)[0])
        lp0=pr(np.log(rng.dirichlet(np.ones(N))+1e-4)); lp0-=lse(lp0); lp=pr(np.log(rng.dirichlet(np.full(N,.3))+1e-7)); lp-=lse(lp); st=lp0
        for _ in range(4000):
            nx=pr(pool(st,lp0,L,b,1.,c)[2])
            if np.max(np.abs(nx-st))<1e-14: st=nx; break
            st=nx
        Ps=Phi(st,lp0,L,b,c); wO=min(wO,min(1.,np.log1p(c)/c)-KL(lp0,st)); K0=KL(lp,st); K=K0; G=Ps-Phi(lp,lp0,L,b,c)
        for t in range(1,T+1):
            lp=pr(pool(lp,lp0,L,b,a,c)[2]); K2=KL(lp,st); G2=Ps-Phi(lp,lp0,L,b,c); m+=1
            wB=min(wB,(Lp-s)*K-G2-Lp*K2); wG=min(wG,Lp*rho**t*K0-G2)
            if G>1e-7 and rho*G-G2<wP: wP=rho*G-G2; info=(rho,G2/G)
            K,G=K2,G2
    report("Thm5 one-step: G' + L'KL(p'||p*) <= (L'-s)KL(p||p*)",m,wB); report("Thm5 gap <= L' rho^t KL(p_0||p*)",m,wG)
    report("Thm5 remark KL(p0||p*) <= log(1+c)/c <= 1 nat",n,wO); 
    print(f"     v1 per-step contraction of Phi*-Phi itself: worst slack={wP:.3e} (rho, ratio)={info} -> {'counterexample found' if wP<-1e-10 else 'no violation found (not proved)'}")

# ================= Thm 6
def t6(n=300):
    eb=0; ww=wbox=wv=wd=np.inf; tot=0
    for _ in range(n):
        d,N=[(1,2),(1,5),(1,8),(2,2),(2,4),(3,2),(3,3),(2,5)][int(rng.integers(8))]; X=B[d]; W=np.exp(-randb()*randL(X)); c=randc()
        mu=rng.uniform(.02,.98,d); p=np.prod(np.where(X==1,mu,1-mu),1); mu0=.5
        I=np.array(list(itertools.product(range(2**d),repeat=N))); pr=np.prod(p[I],1); tot+=len(I)
        Wi=W[I]; w=(1+Wi-Wi.mean(1,keepdims=True))/N; S=np.einsum('sn,snd->sd',w,X[I]); g=S-mu+c*(mu0-mu)
        gr=(N-1)/N*((p*W)@X-(p@W)*mu)+c*(mu0-mu); eb=max(eb,np.max(np.abs(pr@g-gr))); ww=min(ww,w.min())
        a=rng.uniform(0,1)/(1+c); fl=np.minimum(mu,c/2/(1+c)); ce=np.maximum(mu,1-c/2/(1+c)); mn=mu+a*g
        wbox=min(wbox,(mn-fl).min(),(ce-mn).min()); wv=min(wv,(4.5/N-pr@(S-pr@S)**2).min())
        gm=np.array([(N-1)/N*(p@(W*(X[:,i]-mu[i])))/(mu[i]*(1-mu[i])) for i in range(d)])+c*(mu0-mu)/(mu*(1-mu))
        wd=min(wd,gm@gr-4*gr@gr)
    report(f"Thm6 unbiased (exhaustive, {tot} samples enumerated), -max err",n,-eb,1e-12,"value"); report("Thm6 weights >=0",n,ww)
    report("Thm6 box, every outcome",n,wbox,1e-12); report("Thm6 coordinate variance <= 4.5/N",n,wv); report("Thm6 <grad_mu,grad_l> >= 4||grad_l||^2",n,wd)
def t6_sa():
    d,N,c=6,10,.05; X=B[d]; L=randL(X); L=L/L.max(); W=np.exp(-3*L); mu=np.full(d,.5); out=[]
    for t in range(60001):
        if t in (0,600,6000,60000):
            p=np.prod(np.where(X==1,mu,1-mu),1); g=(N-1)/N*((p*W)@X-(p@W)*mu)+c*(.5-mu); out.append(f"{t}:{np.linalg.norm(g):.2e}")
        x=(rng.random((N,d))<mu).astype(float); Wi=W[(x@(2**np.arange(d-1,-1,-1))).astype(int)]
        mu=mu+min(1/(1+c),5/(t+10)**.8)*((1+Wi-Wi.mean())/N@x-mu+c*(.5-mu))
    print("     Thm6 illustration ||grad Psi|| along one noisy run:",out)

# ================= Thm 4 / 4' last iterate; separable global convergence
def t4(n=12,T=1000):
    w0=w1=0; ws=0
    for i in range(n):
        d=int(rng.integers(1,6)); X=B[d]; L=randL(X); L=L/max(L.max(),1e-9); b=10**rng.uniform(-.5,1); lp0=np.full(2**d,-d*np.log(2)); c=10**rng.uniform(-1.5,0)
        for c_ in (c,0.):
            lp=proj_prod(X,np.log(rng.dirichlet(np.ones(2**d))+1e-3))[0]
            for t in range(T):
                nx=proj_prod(X,pool(lp,lp0,L,b,1.,c_)[2])[0]; st=np.abs(np.exp(nx)-np.exp(lp)).max(); lp=nx
            if c_: w0=max(w0,st)
            else: w1=max(w1,st)
        f=rng.random(d)@X.T; ends=[]
        for _ in range(3):
            lp=proj_prod(X,np.log(rng.dirichlet(np.full(2**d,.3))+1e-9))[0]
            for t in range(T): lp=proj_prod(X,pool(lp,lp0,f,b*3,1.,c)[2])[0]
            ends.append(np.exp(lp)@X)
        ws=max(ws,np.abs(ends[0]-ends[1]).max(),np.abs(ends[0]-ends[2]).max())
    print(f"     Thm4/4': last step size after {T} generations, max over {n} runs: c>0 {w0:.1e}, c=0 {w1:.1e}")
    report("Prop separable: same limit from 3 random starts, -max diff",n,-ws,1e-8,"value")

def counterexamples():
    print("COUNTEREXAMPLES")
    X=B[3]; u=X.sum(1).astype(int); L=np.array([.5,2,3,0])[u]; lp0=np.full(8,-3*np.log(2))
    for b,c in ((.1,0.),(.5,0.),(.5,.001)):
        lp=lp0
        for t in range(3000): lp=proj_prod(X,pool(lp,lp0,L,b,1.,c)[2])[0]
        print(f" (a) trap L(|x|)=(.5,2,3,0), uniform start, b={b}, c={c}: mu_inf={np.round(np.exp(lp)@X,4)}, E L={E(lp,L):.4f}, min L=0")
    X=B[1]; L=np.array([1.,0]); lp=np.log([.5,.5]); s=[]
    for t in range(31):
        if t%10==0: s.append(round(float(lp[1]-lp[0]),6))
        lp=pool(lp,lp,L,1.,1.,0.)[2]
    print(" (b) d=1, L=(1,0), c=0, b=1: logit lambda_t at t=0,10,20,30:",s,"-> diverges; no stationary point exists")
    print(" (c) same L, N=2, c=0, a=1, mu=1/2: P(both samples are 0)=1/4 -> mu'=0 forever (Psi drops from positive mean fitness gain to its minimum)")
    best=(0,)
    r=np.random.default_rng(5); X=B[2]
    for _ in range(20000):
        L=r.integers(0,6,4).astype(float); mu=r.integers(1,10,2)/10; b=float(r.choice([.5,1,2]))
        p=np.prod(np.where(X==1,mu,1-mu),1); q=p*np.exp(-b*L); q/=q.sum(); m=q@X; p2=np.prod(np.where(X==1,m,1-m),1)
        if p2@L-p@L>best[0]: best=(p2@L-p@L,L,mu,b,p@L,p2@L,-np.log(p@np.exp(-b*L))/b,-np.log(p2@np.exp(-b*L))/b)
    print(" (d) mean loss can rise in one exact step (c=0,a=1,d=2; order 00,01,10,11): L=%s mu=%s b=%s  E L %.4f->%.4f while F %.4f->%.4f"%best[1:])
    d=8; X=B[d]; L=X.sum(1); lp0=np.full(256,-d*np.log(2))
    print(" (e) annealed F is weak for large b: population FROZEN at uniform, L=OneMax loss, d=8: F_b =",[round(-Phi(lp0,lp0,L,b,0.)/b,4) for b in (1,10,100,1000)],"though E L stays 4")

for f in (t12_product,t2_rate,t1_tree,tree_breakers,t1_gauss,t1_gauss_grid,t3,t5,t5_rate,t6,t6_sa,t4,counterexamples):
    if ONLY and f.__name__ not in ONLY: continue
    t=time.time(); f(); print(f"   -- {f.__name__} {time.time()-t:.1f}s",flush=True)
print("FAILED:",FAIL or "none",f" total {time.time()-T0:.0f}s")
