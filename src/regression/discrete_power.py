"""One-look allocation using exact unconditional power of a conditional Fisher test."""
from functools import lru_cache
import numpy as np
from scipy.special import gammaln
from scipy.stats import binom, hypergeom
from controller_study import holm


@lru_cache(maxsize=96)
def first_rejected(n,alpha):
    """For each left count find the largest right count giving a significant decrease."""
    k=np.arange(n+1)
    logchoose=gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)
    total=k[:,None]+k[None,:]
    mass=np.exp(logchoose[:,None]+logchoose[None,:]-gammaln(2*n+1)+
                gammaln(total+1)+gammaln(2*n-total+1))
    # Traverse the constant-total diagonals from largest to smallest left count.
    for x in range(n-1,-1,-1):
        mass[x,1:]+=mass[x+1,:-1]
    return (mass<=alpha-1e-12).sum(axis=1)-1


def utility(n,alpha,left,right):
    cutoff=first_rejected(n,alpha)
    k=np.arange(n+1)
    return (binom.pmf(k,n,left[:,None])*binom.cdf(cutoff,n,right[:,None])).sum(1)


def allocate(probes,n):
    """Maximize expected detections at the first Holm threshold with a coverage floor."""
    pairs=np.array([p[5] for p in probes])[:,:,1]
    left=pairs[:,1]-.5*pairs[:,0]
    right=pairs[:,1]+.5*pairs[:,0]
    step=max(1,n//8)
    size=len(pairs)
    slots=size*n//step
    assert slots*step==size*n
    candidates=range(1,min(4*n//step,slots-size+1)+1)
    power=np.stack([utility(s*step,.05/size,left,right) for s in candidates])
    value=np.full(slots+1,-np.inf)
    value[0]=0.
    actions=[]
    for i in range(size):
        current=np.full_like(value,-np.inf)
        action=np.zeros_like(value,dtype=int)
        for s in candidates:
            proposed=value[:-s]+power[s-1,i]
            improve=proposed>current[s:]
            action[s:][improve]=s
            current[s:][improve]=proposed[improve]
        value=current
        actions.append(action)
    remaining=slots
    allocation=[]
    for action in reversed(actions):
        used=action[remaining]
        remaining-=used
        allocation.append(used*step)
    assert remaining==0 and min(allocation)>=step
    return list(reversed(allocation))


def single_look(sizes,sample,repeats):
    selected=np.arange(repeats)
    p=[]
    for i,n in enumerate(sizes):
        x,y=[counts[:,1] for counts in sample(i,0,selected,n)]
        p.append(hypergeom.sf(x-1,2*n,x+y,n))
    return holm(np.column_stack(p)),np.tile(sizes,(repeats,1)),np.zeros(repeats,int)
