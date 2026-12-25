import numpy as np,time,itertools
from probs import *;from ra import ra
for d in(10,30):
  for n in PROBS:
    P=Prob(n,d,range(900,904));t=time.time()
    for cov in("full","diag"):
      print(d,n,cov,end=" ")
      for N,rho,a in itertools.product((2*d,5*d,15*d),(.1,.3),(.3,1.)):
        print("%d/%g/%g:%.1e"%(N/d,rho,a,np.median(ra(P,1000*d,1,N,rho,a,cov)[0])),end=" ")
      print()
    print("t %.1f"%(time.time()-t))
