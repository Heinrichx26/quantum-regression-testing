"""Finite-population replay of recorded binary outcomes at IBM Bell sweep angles."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, fisher_exact
from inputs import OUT, DATA, seeds, sha256


FOLDER = DATA / 'regression' / 'angles'
SOURCE = 'https://raw.githubusercontent.com/3axap4eHko/bell-curve-asymmetry/d66648bdac4de419d17d08c8f6804286b8cd852d/'
DIGESTS = {'fez':'8b008a086b6e9ea21459a12a4062d827fa919235577fcde93002127373d70c8c',
           'marrakesh':'c941d9403b37400d52981ecd68f7389ff72334614d64440bfe79dac56390224a'}
TOTAL = 8192


def load(device):
    path = FOLDER / f'bell_sweep_{device}_raw.json'
    assert sha256(path.read_bytes()).hexdigest() == DIGESTS[device]
    data = pd.read_json(path, precise_float=True)
    assert data.job_id.nunique() == 1 and (data.shots == TOTAL).all()
    np.testing.assert_allclose(data.angle_deg, 5*np.arange(37), atol=1e-10, rtol=0)
    values = data.p_disagree.to_numpy()*TOTAL
    np.testing.assert_allclose(values, np.rint(values), atol=1e-9, rtol=0)
    return values.astype(int)


def arms(first, step):
    # Use the most widely separated pair with the same midpoint on the measured grid.
    last = first + step
    extend = min(first, 36-last)
    a, b = first-extend, last+extend
    scale = np.sin(np.deg2rad(step*2.5))/np.sin(np.deg2rad((b-a)*2.5))
    for f in (np.sin, np.cos):
        y = f(np.deg2rad(5*np.arange(37)))
        assert abs(y[last]-y[first]-scale*(y[b]-y[a])) < 1e-12
    return a, b, scale


def decisions(x, y, n):
    # Fisher's exact two-sided test has symmetric tails with equal arm sizes.
    return 2*hypergeom.cdf(np.minimum(x,y), 2*n, x+y, n) <= .05


def subsample(n, repeats, left, right, key, same_pool=False):
    rng = seeds('hardware', *key)
    a = rng.hypergeometric(left, TOTAL-left, n, size=repeats)
    if same_pool:
        b = rng.hypergeometric(left-a, TOTAL-n-left+a, n)
    else:
        b = rng.hypergeometric(right, TOTAL-right, n, size=repeats)
    assert np.all((a >= 0) & (b >= 0) & (a <= n) & (b <= n))
    return decisions(a,b,n).mean()


def run(stage):
    smoke = stage=='smoke'
    tables = {d:load(d) for d in DIGESTS}
    sizes = [256,1024] if smoke else [64,256,1024,4096]
    repeats = 128 if smoke else 2048
    if not smoke:
        plan = dict(source=SOURCE, digests=DIGESTS, sizes=sizes, repeats=repeats,
                    primary='All 36 adjacent 5-degree contrasts per device, 1024 per arm, two-sided Fisher.',
                    secondary='10 and 20 degrees. Include both boundary fallbacks for every step.',
                    controls='Within-setting disjoint subsets, and same setting across two hardware jobs.',
                    sampling='Without replacement inside each trial. Contrasts and replays share observations.',
                    sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        path = FOLDER / 'hardware_protocol.json'
        if path.exists():
            assert json.loads(path.read_text()) == plan
        else:
            path.write_text(json.dumps(plan, indent=2))
    for x, y in [(5,5),(0,12),(3,10),(260,281),(0,0),(38,56),(6,13)]:
        assert decisions(x,y,1024) == (fisher_exact([[x,1024-x],[y,1024-y]]).pvalue<=.05)
    contrasts, controls = [], []
    for n in sizes:
        for device, counts in tables.items():
            for step in (1,2,4):
                for i in ([0, 10, 35-step] if smoke else range(37-step)):
                    j = i+step
                    a,b,scale = arms(i,step)
                    def power(lo, hi):
                        return subsample(n,repeats,counts[lo],counts[hi],(n,device,lo,hi))
                    contrasts.append(dict(device=device, shots_per_arm=n, step_deg=5*step, start_deg=5*i,
                         end_deg=5*j, low_deg=5*a, high_deg=5*b, fallback=a==i, scale=scale,
                         observed=(counts[j]-counts[i])/TOTAL, predicted=scale*(counts[b]-counts[a])/TOTAL,
                         direct=power(i,j), probe=power(a,b)))
            for i in ([0,10,36] if smoke else range(37)):
                y = counts[i]
                for match in ['within_job','cross_device']:
                    if match=='cross_device' and device=='marrakesh':
                        continue
                    same = match=='within_job'
                    other = y if same else tables['marrakesh'][i]
                    rate = subsample(n,repeats,y,other,(n,device,i,match),same_pool=same)
                    controls.append(dict(device=device, shots_per_arm=n, angle=5*i, condition=match, alarm=rate))
    frame = pd.DataFrame(contrasts)
    assert len(frame)==(18 if smoke else 208)*len(sizes)
    assert (frame.loc[frame.fallback, 'direct']==frame.loc[frame.fallback, 'probe']).all()
    frame['abs_error'] = abs(frame.predicted-frame.observed)
    frame.to_csv(OUT/f'hardware_replay_{stage}.csv', index=False)
    null = pd.DataFrame(controls)
    null.to_csv(OUT/f'hardware_controls_{stage}.csv', index=False)
    print(frame.query('step_deg==5').groupby(['device','shots_per_arm'])[
        ['direct','probe','abs_error']].mean().round(5))
    print(null.groupby(['device','condition','shots_per_arm']).alarm.mean().unstack().round(5))


if __name__ == '__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
