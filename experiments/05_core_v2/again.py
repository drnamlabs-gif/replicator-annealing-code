from lo import *
import time;t0=time.time()
for kind in('OneMax','LeadingOnes','SK','SpinGlass2D','MaxCut','NK','Trap5'):
  for inst in((2026,777) if kind=='LeadingOnes' else (2026,)):
    pb=prob(kind,inst);o=evo2(pb,12000);c=evo2(pb,12000,cap=6);s=sa(pb,12000);ref=pb[2] if pb[2] is not None else min(o[0],c[0],s[0],sa(pb,40000,20000,9)[0])
    print(kind,inst,"old gap %.2f@%d | cap6 gap %.2f@%d | SA %.2f@%d"%(o[0]-ref,o[1],c[0]-ref,c[1],s[0]-ref,s[1]),"%.0fs"%(time.time()-t0),flush=True)
