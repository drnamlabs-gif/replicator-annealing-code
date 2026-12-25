import numpy as np
exec(open('xor.py').read().split("R=[np.random")[0])
def gr(p):
    y,H=net(p[None],'tanh');y=y[0];H=H[0];dz=2*(y-T)/4*y*(1-y);dh=dz[:,None]*p[6:8]*(1-H**2);return np.r_[(dh.T@XX).ravel(),dh.sum(0),H.T@dz,dz.sum()]
f=L_('tanh');r=np.random.default_rng(0);e=0
for _ in range(50):
    p=r.standard_normal(9);n=np.array([(f((p+1e-5*v)[None])[0]-f((p-1e-5*v)[None])[0])/2e-5 for v in np.eye(9)]);e=max(e,abs(n-gr(p)).max())
print("backprop vs finite difference max err %.1e"%e)
D=[np.random.default_rng(100+s).standard_normal(9) for s in range(30)]
for sc in(.5,1.,1.5):
    for o,lr in(('gd',5.),('adam',.01),('adam',.1)):
        v=[bp(sc*p,o,lr,10000) for p in D];print("init",sc,o,lr,"solved %d/30"%sum(x[0] for x in v),"median steps when solved",np.median([x[2] for x in v if x[0]] or [0]),flush=True)
# same total start distribution as evolution: restarts
v=[small('tanh',p,s) for s,p in enumerate(D)];print("evolution solved %d/30"%sum(x[0] for x in v),"median evals",np.median([x[2] for x in v]))
