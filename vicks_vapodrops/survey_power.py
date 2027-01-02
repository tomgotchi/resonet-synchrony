"""How many survey answers per form are needed? Simulated two-group survey."""
import numpy as np
from scipy.stats import fisher_exact
from functools import lru_cache
rng=np.random.default_rng(0)
@lru_cache(None)
def p(a,b,n): return fisher_exact([[a,n-a],[b,n-b]])[1]
def power(p1,p2,n,R=3000):
    a,b=rng.binomial(n,p1,R),rng.binomial(n,p2,R); return np.mean([p(int(x),int(y),n)<.05 for x,y in zip(a,b)])
print('A says medicine vs B says medicine; chance of detecting')
for p1,p2 in [(.6,.5),(.6,.4),(.6,.35),(.6,.3)]: print(p1,p2,{n:round(power(p1,p2,n),2) for n in (30,50,75,100,150,200)})
for n in (30,50,100,150,200): print('margin of error at 50%, n=',n,round(1.96*np.sqrt(.25/n)*100,1))
