"""Locked batch tests with fixed-horizon, step-down and sequential baselines."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from transfer_cases import candidates, CACHE, FOLDER, OUT, sha256, seeds, np, pd, plan, compress, restore
from pooled_study import check, compare
from simulate import hardware
from suite_controller import SequentialTest, thresholds, looks, spend, MASS, update, calibrated_forecast
from scipy.stats import hypergeom


def holm(p_values):
    order = p_values.argsort(axis=1)
    ranked = np.take_along_axis(p_values,order,axis=1)
    cut = .05/np.arange(ranked.shape[1],0,-1)
    keep = np.logical_and.accumulate(ranked<=cut,axis=1)
    result = np.empty_like(keep)
    np.put_along_axis(result,order,keep,axis=1)
    return result


def observations(pair, signal, repeats, cut, extend, sizes, key):
    fixed = seeds(*key,'fixed')
    a,b = [fixed.multinomial(1024,p,repeats) for p in pair]
    score = np.exp(np.minimum(update(a,b,signal,np.zeros_like(a)),50.)) @ MASS
    event = signal[0]>0
    x,y = a[:,event].sum(1), b[:,event].sum(1)
    p = hypergeom.sf(y-1,2048,x+y,1024)
    test = SequentialTest(signal,cut,repeats)
    rng = seeds(*key,'path')
    for size in sizes:
        if not len(test.active) or (not extend and size>1024):
            break
        counts = [rng.multinomial(size-test.size,prob,len(test.active)) for prob in pair]
        test.observe(*counts)
    return np.stack([test.hit,test.stop,score,p])


def read_case(row, left, right):
    raw = plan(left,right)
    path = compress(left,right,raw)
    file = FOLDER/row.file
    assert sha256(file.read_bytes()).hexdigest()==row.digest
    mapped = restore(file,path,row.device)
    start = perf_counter()
    signal = calibrated_forecast(mapped,path,row.scale,hardware(row.device)[0].target)
    elapsed = perf_counter()-start
    cache = CACHE/f'{row.device}_{row.program}_{row.edit}.npz'
    if row.device=='lagos':
        assert sha256(cache.read_bytes()).hexdigest()==row.cache_digest
    with np.load(cache) as saved:
        pair,direct = saved['pair'],saved['direct']
    assert abs(direct[1]-direct[0]-row.scale*(pair[1]-pair[0])).max()<1e-8
    return pair,signal,elapsed


def evaluate(group, cases, repeats, scope):
    device,draw = group.iloc[0][['device','draw']]
    cut,extend = thresholds(group['info'].to_numpy())
    assert np.isclose((1/cut).sum(),.05)
    sizes = looks(len(group))
    costs = np.column_stack([np.ones(len(group),int),group.cx,group.ops])
    limits = costs.sum(0)*2048
    outcomes = []
    for i,row in enumerate(group.itertuples()):
        pair,signal,_ = cases[row.Index]
        real,sham = [observations(table,signal,repeats,cut[i],extend[i],sizes,
                                 ('suite',scope,device,row.program,row.edit,mode))
                     for mode,table in [('real',pair), ('sham',pair[[0,0]])]]
        outcomes.append(np.stack([real,sham]))
    real,sham = np.stack(outcomes,axis=-1)
    blind = seeds('controller_blind',scope,device,draw).random((repeats,len(group)))<.25
    columns = ['device','draw','program','edit','family','width','label','cx','ops']
    base = group[columns].copy()
    base['seconds'] = [cases[i][2] for i in group.index]
    base['extend'] = extend
    base['alpha'] = 1/cut
    base['scope'] = scope
    rows, logs = [], []
    for mode, mask in [('original',np.zeros_like(blind)),('blind',blind),('rerun',np.ones_like(blind))]:
        hit,stop,score,p = np.where(mask,sham,real)
        hit,stop = hit.astype(int),stop.astype(int)
        result,used = spend(hit,stop,extend,costs,sizes)
        initial = (hit>0)&(hit<=1024)
        assert not (initial & extend & ~result).any()
        methods = dict(holm=holm(p),uniform=score>=len(group)/.05,weighted=score>=cut,initial=initial,final=result)
        actual = 2*(used@costs)
        assert (actual<=limits).all()
        nulls = mask | (group.label.to_numpy()=='same_output')
        log = pd.DataFrame(dict(device=device,draw=draw,scope=scope,mode=mode,repeat=np.arange(repeats),
                                shots=actual[:,0],cx=actual[:,1],gates=actual[:,2],shot_limit=limits[0],
                                cx_limit=limits[1],gate_limit=limits[2],max_arm=used.max(1),
                                blind_active=(mask&extend).sum(1)))
        for method,flags in methods.items():
            log[method+'_false'] = (flags&nulls).any(1).astype(int)
            log[method+'_miss'] = (~flags&~nulls).sum(1)
        logs.append(log)
        for rerun, keep in [(False,~mask),(True,mask)]:
            if not keep.any():
                continue
            block = base.copy()
            block['mode'] = mode
            block['rerun'] = rerun
            block['trials'] = keep.sum(0)
            assert block.trials.min()>0
            for name,values in dict(**methods,shots=2*used).items():
                block[name] = (values*keep).sum(0)/block.trials
            rows.append(block)
    return pd.concat(rows), pd.concat(logs)


def simulate(task):
    group, repeats = task
    cases = {}
    for job,block in group.groupby(['family','width','draw']):
        pairs = {name:(left,right) for name,left,right in candidates(job)}
        for row in block.itertuples():
            cases[row.Index] = read_case(row,*pairs[row.edit])
    # The rounding-only workload has its own smaller family and no budget from controls.
    subsets = [('suite',group),('rounding',group[group.edit.str.startswith('round_')])]
    return [evaluate(data,cases,repeats,scope) for scope,data in subsets]


def effects(data):
    for key,part in data.groupby(['device','scope','mode','label','rerun']):
        panel = part.assign(program=part.draw.astype(str))
        for method in ['holm','uniform','weighted','initial']:
            yield dict(zip(['device','scope','mode','label','rerun'],key),method=method,
                       **compare(panel,method,'final'))


def freeze(files,repeats):
    files.extend([Path(__file__),Path(__file__).with_name('suite_controller.py'),FOLDER/'transfer_protocol.json'])
    spec = dict(repeats=repeats,primary='Lagos draws 160-165. 5 percent familywise. Half uniform and half '
                'inverse information weights. Compare against fixed weighted, uniform, and Holm exact binary tests.',
                secondary='Other devices, mixed blinded reruns, all reruns, rounding workloads with no control budget.',
                sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
    lock = FOLDER/'controller_protocol.json'
    if lock.exists():
        assert json.loads(lock.read_text())==spec
    else:
        lock.write_text(json.dumps(spec,indent=2))


def run(stage):
    check()
    files = [OUT/f'{name}_{stage}.csv' for name in ['batch','transfer']]
    data = pd.concat([pd.read_csv(p) for p in files],ignore_index=True).query('settings>0')
    repeats = 64 if stage=='smoke' else 256
    if stage=='full':
        freeze(files,repeats)
    jobs = [(group,repeats) for _,group in data.groupby(['device','draw'])]
    start = perf_counter()
    groups,usage = [],[]
    with ProcessPoolExecutor(min(5,len(jobs),max(1,(os.cpu_count() or 4)//4))) as pool:
        for i,results in enumerate(pool.map(simulate,jobs),1):
            for group,log in results:
                groups.append(group)
                usage.append(log)
            print(i,len(jobs),round(perf_counter()-start,1),flush=True)
    table = pd.concat(groups,ignore_index=True)
    log = pd.concat(usage,ignore_index=True)
    assert not table.isna().any().any() and not log.isna().any().any()
    table.to_csv(OUT/f'controller_{stage}.csv',index=False)
    log.to_csv(OUT/f'controller_usage_{stage}.csv',index=False)
    pd.DataFrame(effects(table)).to_csv(OUT/f'controller_effects_{stage}.csv',index=False)
    changed = table.query('label=="changed" & ~rerun')
    print(changed.groupby(['device','scope','mode'])[['holm','uniform','weighted','initial','final']].mean().round(6))
    print(log.groupby(['device','scope','mode'])[['final_false','final_miss','shots','shot_limit']].mean().round(6))
    print(changed.query('mode=="original"').nsmallest(8,'final')[['scope','program','edit','final','shots']].to_string(index=False))


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
