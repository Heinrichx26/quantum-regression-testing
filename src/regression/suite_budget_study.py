"""Test fixed and suite-wide measurement budgets on the same compiled programs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
import json
from time import perf_counter
from patch_study import FOLDER, versions, panel, np, pd, OUT, seeds, sha256, compare
from patch_validation import challenges
from patch_execution import evaluate, ideal
from compiled_cache import restore
from suite_budget import distribute, information
from patch_test import prepare
from compact_path import plan, compress
from projection_test import sample


CACHE = FOLDER/'budget'


def circuits(job):
    pairs = list(versions(job))
    for name,left,right,_ in pairs:
        yield name,left,right
    yield from challenges(pairs[0][1],job)


def design(task):
    device,job = task
    family,width,draw = job
    program = '_'.join(map(str,job))
    rows=[]
    for edit,left,right in circuits(job):
        t = perf_counter()
        path = plan(left,right)
        compact = compress(left,right,path)
        test = prepare(left,right)
        label = f'{program}_{edit}'
        meta = dict(program=program,edit=edit,family=family,width=width,draw=draw,device=device)
        if not test.per_arm:
            assert not len(compact.start)
            rows.append(dict(**meta,settings=0,cx=0,ops=0,scale=0.,info=0.,seconds=perf_counter()-t,
                             residual=0.,file='none',digest='none'))
            continue
        assert test.direction and test.per_arm==1024 and not test.margin
        file = FOLDER/(label+'.qpy')
        if device!='jakarta' or not file.exists():
            file = CACHE/f'{device}_{label}.qpy'
        mapped = restore(file,compact,device)
        cx=mapped.count_ops().get('cx',0)
        ops=sum(n for g,n in mapped.count_ops().items() if g not in ('measure','barrier'))
        signal=information(path,test.scale,cx)
        seconds=perf_counter()-t
        points=np.vstack([compact.start,compact.stop,test.pairs.reshape(-1,len(compact.start))])
        table=evaluate(mapped,points,device)
        pair=np.einsum('s,sij->ij',test.weights,table[2:].reshape(-1,2,table.shape[-1]))
        residual=abs(table[1]-table[0]-test.scale*(pair[1]-pair[0])).max()
        assert residual<1e-8
        np.testing.assert_allclose([ideal(left),ideal(right)],
            [ideal(compact.template.assign_parameters(x)) for x in points[:2]],atol=1e-9,rtol=0)
        cache = CACHE/f'{device}_{label}.npz'
        with cache.with_suffix('.part').open('wb') as f:
            np.savez_compressed(f,pair=pair,direct=table[:2])
        cache.with_suffix('.part').replace(cache)
        rows.append(dict(**meta,settings=2*len(test.weights),cx=cx,ops=ops,scale=test.scale,
                         info=signal,seconds=seconds,residual=residual,file=file.relative_to(FOLDER).as_posix(),
                         digest=sha256(file.read_bytes()).hexdigest()))
    return rows


def run_trials(task):
    (device,family,width,draw),group,repeats=task
    results=[]
    for name,left,right in circuits((family,width,draw)):
        row = group.loc[name]
        tv = abs(ideal(right)-ideal(left)).sum()/2
        label='changed' if tv>1e-8 else 'same_output'
        if row.settings==0:
            assert tv<1e-9
            results.append(dict(device=device,program=row.program,edit=name,label=label,ideal_tv=tv,observed_tv=0.,
                                fixed=0.,selected=0.,pearson=0.,sham=0.,direct=0.))
            continue
        test=prepare(left,right)
        with np.load(CACHE/f'{device}_{row.program}_{name}.npz') as cache:
            pair,direct=cache['pair'],cache['direct']
        key = ('suite_allocation',device,row.program,name)
        def trial(p,n,kind='change'):
            return sample(p,int(n),repeats,test.direction,seeds(*key,int(n),kind))
        fixed = trial(pair,1024)
        allocated = fixed if row.n==1024 else trial(pair,row.n)
        sham = trial(pair[[0,0]],row.n,'sham') if label=='changed' else allocated
        raw = trial(direct,1024,'direct')
        results.append(dict(device=device,program=row.program,edit=name,label=label,ideal_tv=tv,
                            observed_tv=abs(pair[0]-pair[1]).sum()/2,fixed=fixed['combined'],
                            selected=allocated['combined'],pearson=allocated['pearson'],
                            sham=sham['combined'],direct=raw['combined']))
    return results


def allocate(table):
    table['n']=0
    usage=[]
    for (device,draw),g in table[table.settings>0].groupby(['device','draw']):
        n=distribute(g['info'],g[['cx','ops']])
        table.loc[g.index,'n']=n
        for kind,cost in [('shots',np.ones(len(g),int)),('cx',g.cx),('gates',g.ops)]:
            fixed=int(cost.sum())*2048
            actual=int(cost @ n)*2
            assert 0<actual<=fixed
            usage.append(dict(device=device,draw=draw,resource=kind,limit=fixed,actual=actual))
    return pd.DataFrame(usage)


def effects(table):
    for device,section in table.groupby('device'):
        # All edits in a draw share a resource constraint. Bootstrap whole batches.
        data=section.assign(program=section.draw.astype(str))
        changes=data[data.label=='changed']
        for group,subset in [('all',changes),('qaoa',changes[changes.family=='qaoa']),
                              ('controls',data[(data.label=='same_output')&(data.settings>0)])]:
            for method in ('fixed','pearson','direct'):
                if method=='direct' and group=='controls':
                    continue
                yield dict(device=device,group=group,method=method,**compare(subset,method,'selected'))


def run(stage):
    smoke=stage=='smoke'
    CACHE.mkdir(exist_ok=True)
    jobs=[]
    for device,start in [('jakarta',30),('nairobi',100)]:
        entries=[(f,6,-17) for f,_,_ in panel(True)] if smoke else [(f,w,d+start) for f,w,d in panel(False)]
        jobs.extend((device,job) for job in entries)
    repeats=32 if smoke else 128
    if not smoke:
        paths=[Path(__file__),FOLDER/'external_protocol.json',FOLDER/'validation_protocol.json',FOLDER/'protocol.json']
        paths+=[Path(__file__).with_name(n+'.py') for n in ['suite_budget','compiled_cache']]
        config=dict(jobs=jobs,repeats=repeats,unit='draw batch, 1024 per arm on average',
                    primary='Fixed vs allocation. Constrain total shots, CX and gates. Compare by batch.',
                    secondary='Joint Pearson at the new allocation. Direct plus direction at flat budget. Hidden controls.',
                    sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in paths})
        lock=FOLDER/'batch_protocol.json'
        if lock.exists():
            assert json.loads(lock.read_text())==json.loads(json.dumps(config))
        else:
            lock.write_text(json.dumps(config,indent=2))
    t=perf_counter()
    with ProcessPoolExecutor(min(6,max(1,(os.cpu_count() or 4)//4))) as pool:
        def collect(method, tasks):
            rows=[]
            for i,batch in enumerate(pool.map(method,tasks),1):
                rows.extend(batch)
                if i%40==0:
                    print(method.__name__,i,len(tasks),round(perf_counter()-t,1),flush=True)
            return pd.DataFrame(rows)
        plan=collect(design,jobs)
        usage=allocate(plan)
        plan.to_csv(OUT/f'batch_plan_{stage}.csv',index=False)
        tasks=[(key,g.set_index('edit'),repeats) for key,g in plan.groupby(['device','family','width','draw'])]
        trials=collect(run_trials,tasks)
    table=plan.merge(trials,on=['program','edit','device'],
                     how='outer',validate='one_to_one')
    assert len(plan)==len(table) and not table.isna().any().any()
    result=pd.DataFrame(effects(table))
    table.to_csv(OUT/f'batch_{stage}.csv',index=False)
    result.to_csv(OUT/f'batch_effects_{stage}.csv',index=False)
    usage.to_csv(OUT/f'batch_usage_{stage}.csv',index=False)
    print(table.query('settings>0').groupby(['device','label'])[['direct','fixed','selected','pearson','sham','n']].mean().round(5))
    print(result.query('method=="fixed"')[['device','group','edits','before','after','delta_low','delta_high']].round(5).to_string(index=False))


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
