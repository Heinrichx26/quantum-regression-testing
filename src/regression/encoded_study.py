"""Evaluate a reversible output network under the original suite's hardware limits."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from controller_study import (FOLDER, CACHE, OUT, np, pd, check, observations, compare, looks,
                              candidates, seeds, sha256, restore, compress, plan, hardware)
from transfer_cases import ideal, evaluate, prepare
from readout_network import encode, strength
from batch_evidence import next_block


def design(row, left, right):
    file = FOLDER/row.file
    assert sha256(file.read_bytes()).hexdigest()==row.digest
    path = compress(left,right,plan(left,right))
    mapped = restore(file,path,row.device)
    t = perf_counter()
    code = encode(mapped,path,row.scale,hardware(row.device)[0].target)
    elapsed = perf_counter()-t
    test = prepare(left,right)
    residual = row.residual
    if code.nodes:
        circuit = code.circuit
        assert list(circuit.parameters)==list(mapped.parameters)
        for x,expected in [(path.start,left),(path.stop,right)]:
            output = ideal(circuit.assign_parameters(x))
            np.testing.assert_allclose(ideal(expected),output[code.indices],atol=1e-9,rtol=0)
        points = np.vstack([path.start,path.stop,test.pairs.reshape(-1,len(path.start))])
        table = evaluate(circuit,points,row.device)
        pair = np.einsum('s,sij->ij',test.weights,table[2:].reshape(-1,2,table.shape[-1]))
        residual = abs(table[1]-table[0]-test.scale*(pair[1]-pair[0])).max()
    else:
        with np.load(CACHE/f'{row.device}_{row.program}_{row.edit}.npz') as saved:
            pair = saved['pair']
    assert residual<1e-8
    cx = code.circuit.count_ops().get('cx',0)
    assert cx==row.cx+len(code.nodes)
    meta = dict(seconds=elapsed,extra=cx-row.cx,bits=code.circuit.num_clbits,
                encoding=' '.join(f'{a}>{b}' for a,b in code.nodes) or 'identity',
                predicted=float(strength(code.signal)),initial=code.initial,residual=residual,
                observed_tv=abs(pair[1]-pair[0]).sum()/2)
    return pair,code.signal,meta


def control(group, cases, repeats, scope):
    device,draw = group.iloc[0][['device','draw']]
    base = group[['device','draw','program','edit','family','width','label','cx','ops']].copy().reset_index(drop=True)
    details = pd.DataFrame([cases[i][2] for i in group.index])
    meta = pd.concat([base,details],axis=1)
    k = len(group)
    # Use the physical predictor to allocate more type-I budget to hard comparisons.
    extend = group['info'].to_numpy()*1024*k >= np.log(k/.05)
    need = np.where(extend,1/np.maximum(meta.predicted.to_numpy(), 1e-5),0.)
    cut = 1/(.05*(.5/k+.5*need/max(need.sum(),1e-12)))
    assert (1/cut).sum() <= .05+1e-12
    meta['scope'] = scope
    meta['extend'] = extend
    meta['alpha'] = 1/cut
    costs = np.column_stack([np.ones(k,int),meta.cx+meta.extra,meta.ops+meta.extra,meta.bits])
    limits = 1024*np.array([k,meta.cx.sum(),meta.ops.sum(),meta.width.sum()])
    sizes = looks(k)
    collected = []
    for i,row in enumerate(group.itertuples()):
        pair,signal,_ = cases[row.Index]
        streams = [observations(table,signal,repeats,cut[i],extend[i],sizes,
                                ('suite',scope,device,row.program,row.edit,mode))
                   for mode,table in [('real',pair),('sham',pair[[0,0]])]]
        collected.append(np.stack(streams))
    real,sham = np.stack(collected,axis=-1)
    blind = seeds('controller_blind',scope,device,draw).random((repeats,k))<.25
    rows,logs = [],[]
    for mode,mask in [('original',np.zeros_like(blind)),('blind',blind),('rerun',np.ones_like(blind))]:
        hit,stop,_,_ = np.where(mask,sham,real)
        used = np.zeros((repeats,k),int)
        active = np.ones_like(used,bool)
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
        final = (hit>0)&(hit<=used)
        actual = used@costs
        assert (actual<=limits).all() and (used>0).all()
        nulls = mask|(meta.label.to_numpy()=='same_output')
        usage = pd.DataFrame(dict(device=device,draw=draw,scope=scope,mode=mode,repeat=np.arange(repeats),
                                  final_false=(final&nulls).any(1).astype(int),final_miss=(~final&~nulls).sum(1),
                                  max_arm=used.max(1)))
        for j,key in enumerate(['shot','cx','gate','bit']):
            usage[key] = 2*actual[:,j]
            usage[key+'_limit'] = 2*limits[j]
        logs.append(usage)
        for rerun,keep in [(False,~mask),(True,mask)]:
            if not keep.any():
                continue
            block = meta.copy()
            block['mode'] = mode
            block['rerun'] = rerun
            block['trials'] = keep.sum(0)
            block['encoded'] = (final&keep).sum(0)/block.trials
            block['shots'] = 2*(used*keep).sum(0)/block.trials
            rows.append(block)
    return pd.concat(rows), pd.concat(logs)


def simulate(task):
    group,repeats = task
    cases = {}
    for job,block in group.groupby(['family','width','draw']):
        pairs = {name:(left,right) for name,left,right in candidates(job)}
        for row in block.itertuples():
            cases[row.Index] = design(row,*pairs[row.edit])
    subsets = [('suite',group),('rounding',group[group.edit.str.startswith('round_')])]
    return [control(data,cases,repeats,scope) for scope,data in subsets]


def effects(table):
    changed = table.query('label=="changed" & ~rerun')
    for (device,scope,mode),group in changed.groupby(['device','scope','mode']):
        for method in ['holm','uniform','weighted','final']:
            yield dict(device=device,scope=scope,mode=mode,method=method,
                       **compare(group.assign(program=group.draw.astype(str)),method,'encoded'))


def run(stage):
    check()
    source = OUT/f'transfer_{stage}.csv'
    reference = OUT/f'controller_{stage}.csv'
    data = pd.read_csv(source).query('settings>0')
    repeats = 64 if stage=='smoke' else 256
    if stage=='full':
        files = [Path(__file__),Path(__file__).with_name('readout_network.py'),FOLDER/'controller_protocol.json',
                 source,reference]
        spec = dict(repeats=repeats,primary='Lagos. Reversible CX network plus information-based allocation. '
                    'Match original shot, CX, gate, and bit ceilings. Compare against controller and fixed Holm.',
                    sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
        lock = FOLDER/'encoded_protocol.json'
        if lock.exists():
            assert json.loads(lock.read_text())==spec
        else:
            lock.write_text(json.dumps(spec,indent=2))
    jobs = [(group,repeats) for _,group in data.groupby('draw')]
    start = perf_counter()
    panels,logs = [],[]
    with ProcessPoolExecutor(min(5,len(jobs),max(1,(os.cpu_count() or 4)//4))) as pool:
        for i,results in enumerate(pool.map(simulate,jobs),1):
            for block,log in results:
                panels.append(block)
                logs.append(log)
            print(i,len(jobs),round(perf_counter()-start,1),flush=True)
    table = pd.concat(panels,ignore_index=True)
    usage = pd.concat(logs,ignore_index=True)
    keys = ['device','draw','program','edit','family','width','label','cx','ops','scope','mode','rerun','trials']
    prior = pd.read_csv(reference).query('device=="lagos"')
    joined = table.merge(prior[keys+['holm','uniform','weighted','final']],how='outer',on=keys,validate='one_to_one')
    assert not joined.isna().any().any()
    joined.to_csv(OUT/f'encoded_{stage}.csv',index=False)
    usage.to_csv(OUT/f'encoded_usage_{stage}.csv',index=False)
    pd.DataFrame(effects(joined)).to_csv(OUT/f'encoded_effects_{stage}.csv',index=False)
    changed = joined.query('label=="changed" & ~rerun')
    print(changed.groupby(['scope','mode'])[['holm','final','encoded','shots','extra']].mean().round(5))
    print(usage.groupby(['scope','mode'])[['final_false','final_miss','shot','shot_limit']].mean().round(5))
    print(changed.query('mode=="original" & scope=="suite"').nsmallest(7,'encoded')[['program','edit','final','encoded','shots']].to_string(index=False))


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
