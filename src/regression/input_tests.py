"""Five published evidence-combination rules on one shared set of paired tests."""
from math import comb
import numpy as np
from scipy.stats import binom
from scipy.special import logsumexp


def confirmation(batches,rng):
    # Pilot decisions use only the first quarter of the per-input budget.
    pilot=[x for x in batches if x[0]<=256]
    region=sum(x[3]-x[2] for x in pilot)>0
    wins=losses=0
    for cap,n,a,b in batches:
        if cap<=256:
            continue
        x,y=(a*region).sum(-1),(b*region).sum(-1)
        joint=rng.hypergeometric(x,n-x,y)
        wins=wins+(y-joint)
        losses=losses+(x-joint)
    total=wins+losses
    # Randomized boundary makes the conditional null exactly continuous,
    # even when none of the paired shots disagree.
    p=binom.sf(wins,total,.5)+rng.random(total.shape)*binom.pmf(wins,total,.5)
    return p.clip(1e-300,1.)


def combine(p,rng):
    k=p.shape[1]
    j=np.arange(1,k+1)
    logs=-np.log(p)
    # Gui et al. Biometrika 2025, left-truncated Cauchy, 90% quantile.
    stat=np.mean(1/np.tan(.1*np.pi*p),axis=1)
    yield 'truncated_cauchy',np.arctan2(1.,stat)/(.1*np.pi)<.05
    # Wang, Biometrika 2025, admissible arithmetic mean with power calibrator.
    yield 'mean_e',logsumexp(.5*logs,axis=1)-np.log(2*k)>=np.log(20.)
    # Gasparin et al., PNAS 2025, exchangeable geometric merger.
    perm=rng.permuted(logs,axis=1)
    best=np.zeros(len(p))
    for n in range(1,k+1):
        top=np.sort(perm[:,:n],axis=1)[:,::-1]
        best=np.maximum(best,((np.cumsum(top,axis=1)-n)/j[:n]).max(1))
    yield 'exchangeable_geometric',best>np.log(20.)
    # Chi et al., Bernoulli 2025, Theorem 2. Here inputs are independently sampled.
    simes=np.minimum(1.,(np.sort(p,axis=1)*k/j).min(1))
    correction=sum(comb(k,i)*(i/k)**i*simes**(i-1) for i in range(2,k+1))
    yield 'simes_bound',simes*(1+correction)<.05
    # Magnani et al., JASA 2026. The full-set intersection is the root of
    # closed testing. Use one common conformal calibration sample per batch.
    # Conditional on ordered scores, the rank gaps have a multinomial law.
    gaps=np.diff(np.sort(p,axis=1),axis=1,prepend=0.,append=1.)
    counts=rng.multinomial(4095,gaps)
    conformal=(1+np.cumsum(counts[:,:-1],axis=1))/4096
    yield 'conformal_root',(conformal*k/j).min(1)<=.05
