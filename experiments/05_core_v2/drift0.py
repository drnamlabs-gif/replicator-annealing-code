import sys;sys.argv=['x','step','heur']
exec(open('drift.py').read())
for act in('step','tanh'):
  for st in((0,) if act=='step' else (0,)):
    for N in(80,150,400,1500,6000):
        v=[go(act,D[st],N,1000+s,'heur') for s in range(20)];print(act,"start",st,"N=%d solved %d/20"%(N,sum(x[0] for x in v)),flush=True)
