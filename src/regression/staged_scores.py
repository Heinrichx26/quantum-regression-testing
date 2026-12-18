"""Compare pooled and device-wise randomization under the same adaptive controller."""
from functools import lru_cache
import numpy as np
from scipy.special import ndtr, ndtri
from inputs import seeds
from joint_budget import allocate, projected_information, quantized, draw_counts
from matched_mergers import methods, null_bank, pvalues
from paired_randomization import pair_gaps, tail
from staged_joint import followup, combine


@lru_cache(maxsize=2)
def calibration(size, devices, stage):
    return null_bank(size, devices, 'stage_'+str(stage))


def scores(observations, codes, weights, reference, rng):
    # Every score gets the same output words, quantization and within-device matches.
    gaps = pair_gaps(observations,codes,rng)
    count = len(gaps)
    pooled = tail(gaps,np.ones(count))
    devices = np.split(gaps,len(codes),axis=1)
    separate = np.column_stack([tail(block,rng.random(count)) for block in devices])
    separate = np.clip(separate,1e-15,np.nextafter(1.,0.))
    combined = {'pooled':pooled,'stouffer':ndtr(ndtri(separate) @ weights)}
    for name,values in methods(separate,rng):
        combined[name] = pvalues(values,reference[name],rng.random(count))
    # Require a nonzero comparison for all rules, even with randomized ties.
    empty = ~gaps.any(axis=1)
    for value in combined.values():
        value[empty] = 1.
        assert np.isfinite(value).all() and ((value>=0)&(value<=1)).all()
    return combined


def compare_stages(rows, mask, quota, size, key):
    prices = np.stack([row[5] for row in rows])
    signals = [row[4] for row in rows]
    codes = [quantized(signal) for signal in signals]
    strength = [projected_information(s,c) for s,c in zip(signals,codes,strict=True)]
    initial = allocate(np.asarray(strength),prices,quota)//2
    limit = quota*prices.sum(0)
    weights = []
    for signal,code in zip(signals,codes,strict=True):
        info = [projected_information([s],[c]) for s,c in zip(signal,code,strict=True)]
        if sum(info)==0:
            info = np.ones(len(info))
        weights.append(np.sqrt(info/sum(info)))

    def evaluate(index, stage, count, selected):
        rng = seeds('score_crossover',*key,index,stage,count)
        pairs = rows[index][3]
        samples = [draw_counts(pair,count,mask[selected,index],rng) for pair in pairs]
        bank = calibration(size,len(pairs),stage)
        return scores(samples,codes[index],weights[index],bank,rng)

    first = {}
    for i,count in enumerate(initial):
        values = evaluate(i,0,count,slice(None))
        for method,p in values.items():
            first.setdefault(method,[]).append(p)
    first = {name:np.column_stack(parts) for name,parts in first.items()}
    second = {name:np.ones_like(values) for name,values in first.items()}
    requests = {name:followup(initial,prices,limit,p) for name,p in first.items()}
    # Each policy selects fresh counts using its own first-stage p-values. A
    # request shared by several policies is served once for that repetition.
    for i in range(len(rows)):
        column = np.stack([counts[:,i] for counts in requests.values()])
        for count in np.unique(column[column>0]):
            selected = np.flatnonzero((column==count).any(axis=0))
            values = evaluate(i,1,count,selected)
            for method,extra in requests.items():
                keep = extra[selected,i]==count
                second[method][selected[keep],i] = values[method][keep]
    for name,p in first.items():
        extra = requests[name]
        assert ((extra+initial)@prices<=limit).all()
        yield name,combine(p,second[name]),initial,extra
