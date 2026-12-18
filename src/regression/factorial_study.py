"""Confirm encoding and error weighting separately on new Lagos bindings."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json
import sys
import os
from transfer_cases import design as generate, panel, candidates, FOLDER, OUT, np, pd, seeds, sha256
from controller_study import check, observations, read_case, compare, holm, looks
from encoded_study import design as encoded
from readout_network import strength
from batch_evidence import next_block


def prepare_job(job):
    # Use the same compiled base circuit for the full 2x2 comparison.
    cases = []
    rows = pd.DataFrame(generate(job))
    pairs = {edit:(left,right) for edit,left,right in candidates(job)}
    for row in rows.itertuples():
        if row.settings==0:
            assert row.label=='same_output'
            continue
        left,right = pairs[row.edit]
        pair, signal, seconds = read_case(row,left,right)
        new, calibrated, meta = encoded(row,left,right)
        # The unencoded method reads the program outputs alone. The beam also
        # considers idle ancillas, which change the number of ridge terms.
        raw_info = float(strength(signal))
        if not meta['extra']:
            np.testing.assert_allclose(calibrated, signal, rtol=0,atol=1e-9)
        record = row._asdict()
        del record['Index']
        record.update(extra=meta['extra'],bits=meta['bits'],encoding=meta['encoding'],
                      raw_info=raw_info,encoded_info=meta['predicted'],new_tv=meta['observed_tv'],
                      encoded_error=meta['residual'],raw_time=seconds,encoded_time=meta['seconds'])
        cases.append((record,(pair,signal),(new,calibrated)))
    return cases


def allocate(info, predicted, weighted):
    k = len(info)
    extend = info*1024*k>=np.log(k/.05)
    alpha = np.full(k,.05/k)
    if weighted:
        need = np.where(extend,1/np.maximum(predicted,1e-5),0.)
        if need.sum():
            alpha = .5*alpha+.025*need/need.sum()
    assert abs(alpha.sum()-.05)<1e-12
    return 1/alpha,extend


def schedule(hit, stop, extend, costs, limits, sizes):
    used = np.zeros_like(hit,dtype=np.int64)
    active = np.ones_like(hit,dtype=bool)
    last = 0
    for size in sizes:
        step = size-last
        available = next_block(active,costs,limits-used@costs,step)
        advance = active & (available[:,None]>=step)
        if not advance.any():
            break
        used += advance*step
        active = advance & extend & ((stop==0)|(stop>used))
        last = size
    assert (used>0).all() and (used@costs<=limits).all()
    return (hit>0)&(hit<=used),used


def evaluate(task):
    cases,scope,repeats = task
    if scope=='rounding':
        cases = [item for item in cases if item[0]['edit'].startswith('round_')]
    table = pd.DataFrame([item[0] for item in cases])
    draw, = table.draw.unique()
    k = len(cases)
    sizes = looks(k)
    limits = np.array([k,table.cx.sum(),table.ops.sum(),table.width.sum()])*1024
    masks = {'original':np.zeros((repeats,k),bool),
             'blind':seeds('blind_factorial',scope,draw).random((repeats,k))<.25,
             'rerun':np.ones((repeats,k),bool)}
    logs,rows = [],[]
    for use_code,weighted,method in [(False,False,'plain'),(False,True,'weighted'),
                                      (True,False,'network'),(True,True,'joint')]:
        predicted = table.encoded_info if use_code else table.raw_info
        cut,extend = allocate(table['info'].to_numpy(),predicted.to_numpy(),weighted)
        extra = table.extra if use_code else 0
        bits = table.bits if use_code else table.width
        costs = np.column_stack([np.ones(k,int),table.cx+extra,table.ops+extra,bits])
        outcomes = []
        for i,(meta,base,code) in enumerate(cases):
            pair,signal = code if use_code else base
            streams = [observations(p,signal,repeats,cut[i],extend[i],sizes,
                                    ('factorial',scope,meta['program'],meta['edit'],kind))
                       for kind,p in [('real',pair),('same',pair[[0,0]])]]
            outcomes.append(np.stack(streams))
        real,sham = np.stack(outcomes,axis=-1)
        for mode,mask in masks.items():
            hit,stop,score,p = np.where(mask,sham,real)
            decisions,used = schedule(hit,stop,extend,costs,limits,sizes)
            actual = used@costs
            null = mask | (table.label.to_numpy()=='same_output')
            log = pd.DataFrame(dict(draw=draw,scope=scope,mode=mode,method=method,repeat=np.arange(repeats),
                                    any_false=(decisions&null).any(1).astype(int),miss=(~decisions&~null).sum(1),
                                    max_arm=used.max(1)))
            for j,key in enumerate(['shot','cx','gate','bit']):
                log[key] = 2*actual[:,j]
                log[key+'_limit'] = 2*limits[j]
            logs.append(log)
            for rerun,keep in [(False,~mask),(True,mask)]:
                if not keep.any():
                    continue
                fields = ['program','edit','family','width','draw','label']
                block = table[fields].copy()
                block['scope'] = scope
                block['mode'] = mode
                block['rerun'] = rerun
                block['method'] = method
                block['trials'] = keep.sum(0)
                block['alpha'] = 1/cut
                block['shots'] = 2*(used*keep).sum(0)/block.trials
                block['alarm'] = (decisions&keep).sum(0)/block.trials
                if method=='plain':
                    block['holm'] = (holm(p)&keep).sum(0)/block.trials
                    block['terminal'] = ((score>=cut)&keep).sum(0)/block.trials
                rows.append(block)
    frame = pd.concat(rows,ignore_index=True)
    keys = ['program','edit','family','width','draw','label','scope','mode','rerun','trials']
    index = frame[frame.method=='plain'].set_index(keys)[['holm','terminal']]
    rates = frame.pivot(index=keys,columns='method',values=['alarm','shots','alpha'])
    rates.columns = [name if metric=='alarm' else metric+'_'+name for metric,name in rates.columns]
    result = index.join(rates,how='outer',validate='one_to_one').reset_index()
    assert not result.isna().any().any()
    return result,pd.concat(logs,ignore_index=True)


def effects(table):
    changes = table.query('label=="changed" & ~rerun')
    for (scope,mode),block in changes.groupby(['scope','mode']):
        frame = block.assign(program=block.draw.astype(str))
        for before,after in [('holm','joint'),('terminal','joint'),('plain','joint'),('weighted','joint'),
                             ('network','joint'),('plain','network'),('plain','weighted')]:
            yield dict(scope=scope,mode=mode,reference=before,target=after,**compare(frame,before,after))


def freeze(draws,repeats):
    files = [Path(__file__),FOLDER/'encoded_protocol.json']
    spec = dict(draws=draws,repeats=repeats,device='FakeLagosV2',
                primary='Fresh draws. Compare network versus identity at uniform alpha, joint versus network '
                        'to isolate weighting, and joint versus one-sided Fisher exact plus Holm. Bootstrap by draw.',
                secondary='Blind quarter reruns and all-null. Rounding-only batches. 4 hardware ceilings per repeat.',
                sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
    lock = FOLDER/'factorial_protocol.json'
    if lock.exists():
        assert json.loads(lock.read_text())==spec
    else:
        lock.write_text(json.dumps(spec,indent=2))


def run(stage):
    check()
    smoke = stage=='smoke'
    draws = [-187] if smoke else list(range(200,208))
    repeats = 48 if smoke else 256
    if not smoke:
        freeze(draws,repeats)
    families = [(f,6) for f,_,_ in panel(True)] if smoke else list(dict.fromkeys((f,w) for f,w,_ in panel(False)))
    tasks = [(f,w,d) for d in draws for f,w in families]
    start = perf_counter()
    cases = {d:[] for d in draws}
    groups,logs = [],[]
    with ProcessPoolExecutor(min(5,max(1,(os.cpu_count() or 4)//4))) as pool:
        for i,items in enumerate(pool.map(prepare_job,tasks),1):
            cases[items[0][0]['draw']].extend(items)
            if i%26==0 or i==len(tasks):
                print('compiled',i,len(tasks),round(perf_counter()-start,1),flush=True)
        plans = pd.DataFrame(item[0] for batch in cases.values() for item in batch)
        assert not plans.duplicated(['program','edit']).any()
        plans.to_csv(OUT/f'factorial_plan_{stage}.csv',index=False)
        work = [(batch,scope,repeats) for batch in cases.values() for scope in ('suite','rounding')]
        for i,(rows,log) in enumerate(pool.map(evaluate,work),1):
            groups.append(rows)
            logs.append(log)
            print('tested',i,len(work),round(perf_counter()-start,1),flush=True)
    data = pd.concat(groups,ignore_index=True)
    usage = pd.concat(logs,ignore_index=True)
    data.to_csv(OUT/f'factorial_{stage}.csv',index=False)
    usage.to_csv(OUT/f'factorial_usage_{stage}.csv',index=False)
    pd.DataFrame(effects(data)).to_csv(OUT/f'factorial_effects_{stage}.csv',index=False)
    print(data.query('label=="changed" & ~rerun').groupby(['scope','mode'])[
          ['holm','terminal','plain','weighted','network','joint']].mean().round(5).to_string())
    print(usage.query('method=="joint"').groupby(['scope','mode'])[['any_false','miss','shot','shot_limit']].mean())


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
