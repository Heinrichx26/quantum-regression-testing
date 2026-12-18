"""Treat one repair on one backend as the family for error and resource control."""
from release_catalog import CATALOG, STUDY, WORKERS, BRANCHES, freeze, ProcessPoolExecutor
from resolution_budget import run_regression, quantized, balanced_tail
from controller_study import holm
from joint_budget import draw_counts
from inputs import seeds, sha256, np, Path
import sys
import json
import pandas as pd


def make_groups(choices, merge):
    """Use a single test for identical compiled comparisons, including reverse order."""
    groups = {}
    for i, choice in enumerate(choices):
        a,b = choice['arms']
        if merge and a == b:
            continue
        key = tuple(sorted((a,b))) if merge else i
        groups.setdefault(key,[]).append(i)
    return list(groups.values())


def evaluate(grouped, signals, costs, sample, rng, policy, repeats, n):
    first = [group[0] for group in grouped]
    prices = costs[first]
    predictions = [[signals[i]] for i in first]
    def request(i, stage, selected, count):
        yield sample(first[i],stage,selected,count)
    if policy=='fixed':
        selected = np.arange(repeats)
        p = np.column_stack([balanced_tail(list(request(i,0,selected,n)),quantized(s),rng)
                             for i,s in enumerate(predictions)])
        return holm(p),np.full_like(p,n,dtype=int), np.zeros(repeats,int)
    decisions,initial,extra,_,_ = run_regression(predictions,prices,request,rng,repeats,n)
    return decisions,initial+extra,(extra>0).sum(1)


def compare(panel,branch,policy,n,repeats,mode,merge=True):
    data = [entry for entry in panel['entries'] if entry['choices']]
    choices = [e['choices'][branch] for e in data]
    groups = make_groups(choices,merge)
    first = [g[0] for g in groups]
    signals = [np.array(c['signal']) for c in choices]
    costs = np.array([c['cost'] for c in choices],dtype=int)
    cap = n*costs.sum(0)
    key = ('per_release_1',*panel['key'].values(),n,mode)
    # Actual released pairs for all inputs, or all reference arms as a negative control.
    mask = np.full(repeats,mode=='rerun')
    requests = np.zeros((repeats,len(data)),dtype=int)
    def sample(i,stage,selected,count):
        requests[selected,i]+=count
        stream = seeds(*key,*choices[i]['arms'],i,stage,count)
        return draw_counts(np.array(choices[i]['pair']),count,mask[selected],stream)
    selected,usage,extra = evaluate(groups,signals,costs,sample,seeds(*key,'blocks'),policy,repeats,n)
    np.testing.assert_array_equal(requests[:,first],usage)
    spent = requests@costs
    assert (spent<=cap).all()
    truth = np.array([e['meta']['changed'] for e in data]) & (mode=='released')
    alarm = np.zeros_like(requests,dtype=bool)
    for j,g in enumerate(groups):
        assert len(set(truth[g]))==1
        alarm[:,g] = selected[:,j,None]
    assert all(not truth[i] or i in set(k for g in groups for k in g) for i in range(len(data)))
    meta = dict(**panel['key'], branch=branch, policy=policy, merged=merge, n=n, mode=mode,
                active=len(data), groups=len(groups), changed=truth.sum())
    hit = (alarm&truth).sum(1)
    false = (alarm&~truth).sum(1)
    log = pd.DataFrame(dict(**meta,trial=np.arange(repeats),hits=hit,false=false,any_hit=hit>0,
                       exact=(hit==truth.sum()) & (false==0), followups=extra))
    for j,unit in enumerate(['shots','cx','gates','bits']):
        log[unit]=spent[:,j]
        log[unit+'_cap']=cap[j]
    cases = pd.DataFrame([dict(**meta,index=i,value=e['meta']['value'],basis=e['meta']['basis'],
        flag=e['meta']['flag'],tv=e['meta']['tv'],positive=truth[i],alarms=alarm[:,i].sum(),
        repeats=repeats) for i,e in enumerate(data)])
    return log,cases


def exercise(job):
    filename,digest,sizes,repeats = job
    raw=(CATALOG/filename).read_bytes()
    assert sha256(raw).hexdigest()==digest
    panel=json.loads(raw)
    results=[]
    for n in sizes:
        for mode in ['released','rerun']:
            for branch in BRANCHES:
                for policy in ['fixed','adaptive']:
                    results.append(compare(panel,branch,policy,n,repeats,mode))
            results.append(compare(panel,'reflected','adaptive',n,repeats,mode,merge=False))
    return [pd.concat(blocks,ignore_index=True) for blocks in zip(*results,strict=True)]


def run(stage):
    smoke=stage=='smoke'
    sizes=[32] if smoke else [16,32,64]
    repeats=32 if smoke else 256
    path=STUDY/'catalog_full.csv'
    index=pd.read_csv(path)
    if smoke:
        index=index.query('panel=="full" and device=="jakarta" and fix in ["inverse","fusion","sxdg","mcrz"]')
    else:
        files=[path,CATALOG/'compile_protocol.json']+[Path(__file__).with_name(f+'.py') for f in
               ['release_budget','resolution_budget','power_budget','balanced_permutation','joint_budget',
                'paired_randomization','joint_evidence','controller_study','inputs']]
        freeze('per_release',dict(sizes=sizes, repeats=repeats,primary=32, branches=BRANCHES,
           task='Identify every changed context with no spurious alarms per repair. Also record any hit.',
           baseline='Same guard, native costs, permutation statistic and exact cache for each method.',
           controls='Both arms run the reference. Compare whole-suite error with .05.',
           analysis='Average over calibrations within repairs, paired cluster bootstrap by repair.'),files)
    jobs=[(r.filename,r.digest,sizes,repeats) for r in index.itertuples()]
    with ProcessPoolExecutor(min(WORKERS,len(jobs))) as pool:
        results=[]
        for result in pool.map(exercise,jobs):
            results.append(result)
            if len(results)%10==0:
                print('tested',len(results),len(jobs),flush=True)
    log,cases=[pd.concat(blocks,ignore_index=True) for blocks in zip(*results,strict=True)]
    assert len(log)==len(jobs)*len(sizes)*repeats*14
    for tag,table in [('runs',log),('cases',cases)]:
        dest=STUDY/f'{tag}_{stage}.csv.gz'
        pending=dest.with_suffix('.partial')
        table.to_csv(pending,index=False,compression={'method':'gzip','compresslevel':3,'mtime':0})
        pending.replace(dest)
    print(log.query('n==32').groupby(['mode','branch','policy','merged'])[
          ['any_hit','exact','false','shots','groups']].mean().round(4).to_string())


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
