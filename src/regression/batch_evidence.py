"""Sequential two-arm evidence conditional on the pooled counts of each block."""
import numpy as np
from scipy.special import gammaln, i0e, logsumexp


def score_bank(signal, density):
    # A bank of tilts lets the direction be wrong in scale and sign. The
    # centers and all weights are chosen before sampling the current block.
    direction = np.clip(signal/(2*density+.1/len(signal)), -1.5, 1.5)
    if np.linalg.norm(direction)<1e-8:
        direction = .08 * (1-2*(np.arange(len(direction)) % 2))
    direction = direction - density @ direction
    return np.outer(direction,[.5,1.,2.,4.,8.,-1.])


def increment(left, right, bank):
    """Return a lower bound on the log likelihood ratio for balanced labels."""
    a,b = np.asarray(left,dtype=np.int64),np.asarray(right,dtype=np.int64)
    if a.ndim != 2 or a.shape!=b.shape or a.shape[1]!=len(bank) or not len(a):
        raise ValueError('Expected matched count matrices and one bank row per outcome')
    n = int(a[0].sum())
    if n<=0 or (a<0).any() or (b<0).any() or not np.all(a.sum(1)==n) or not np.all(b.sum(1)==n):
        raise ValueError('Each row must have the same positive arm size')
    pooled = a+b
    log_cosh = np.logaddexp(bank,-bank)-np.log(2.)
    v = pooled @ (.25/np.cosh(bank)**2)
    # Conditional on n positive signs, dividing the tilted balance probability
    # by its null counterpart corrects the independent-sign normalizer. Fourier
    # inversion bounds the numerator by integral exp(-v*(1-cos(t))) / (2*pi).
    null_balance = gammaln(2*n+1)-2*gammaln(n+1)-2*n*np.log(2.)
    penalty = np.log(i0e(v))-null_balance
    return (b-a) @ bank - pooled @ log_cosh - penalty - 1e-8


def evidence(path):
    return logsumexp(path,axis=-1)-np.log(path.shape[-1])


def next_block(open_cases, resources, remaining, step):
    """A common next block size preserves all resource constraints per run."""
    costs = open_cases.astype(np.int64) @ resources
    affordable = np.full_like(costs,step)
    np.floor_divide(remaining,costs,out=affordable,where=costs>0)
    return np.minimum(affordable.min(axis=1),step)


LOOKS = (64,128,256,512,1024,1280,1536,2048,2560,3072,4096,5120,6144,8192,
         10240,12288,16384,20480,24576,32768,40960,49152,65536)


def schedule(crossing, eligible, resources, cap=1024):
    """Spend pooled savings using only hits at or before the current look."""
    # crossing is the first successful look of a potential trajectory or zero.
    # Reserve a screening budget for flat tangents and a full budget otherwise.
    if cap != 1024:
        raise ValueError('Schedule is specified at 1024 per arm')
    fixed = (crossing>0)&(crossing<=cap)
    allowance = np.where(eligible,cap,cap//4)
    stopped = np.where((crossing>0)&(crossing<=allowance),crossing,allowance)
    limit = resources.sum(axis=0)*cap
    active = (~fixed)&eligible[None,:]
    last=cap
    for size in LOOKS[LOOKS.index(cap)+1:]:
        step=size-last
        available=next_block(active, resources, limit-stopped@resources,step)
        advancing=active & (available[:,None]>=step)
        if not advancing.any():
            break
        stopped += advancing*step
        active=advancing & ((crossing==0)|(crossing>stopped))
        last=size
    assert np.all(stopped @ resources <= limit)
    return fixed, (crossing>0)&(crossing<=stopped), stopped
