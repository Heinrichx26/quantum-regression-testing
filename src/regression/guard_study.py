"""Retest all historical contexts after moving the symmetry check before routing."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import sys
import json
from release_factorial import (FOLDER, OUT, pd, np, sha256, simulate, effects, panels,
                               prepare_cases, circuit_pair, DEVICES, check)
from phase_guard import upper_bound, TOLERANCE


def design(task):
    device,package,fix,stage,frame = task
    bounds = [upper_bound(*circuit_pair(package,stage,row)) for row in frame.itertuples()]
    rows = prepare_cases(task)
    for (meta,config),bound in zip(rows,bounds,strict=True):
        assert meta['tv']<=bound+1e-10
        meta['upper'] = bound
        meta['discharged'] = bound<=TOLERANCE
        if meta['discharged']:
            assert meta['label']=='same_output'
            meta['active'] = False
            config.clear()
    return rows


def save(name,stage,results):
    table = pd.concat([r[0] for r in results],ignore_index=True)
    log = pd.concat([r[1] for r in results],ignore_index=True)
    report = pd.DataFrame(effects(table))
    assert not table.duplicated(['device','program','value','controlled','basis']).any()
    assert not table.query('discharged and label=="changed"').shape[0]
    for suffix,data in [('',table),('_usage',log),('_effects',report)]:
        dest = OUT/f'{name}{suffix}_{stage}.csv'
        pending = dest.with_suffix('.partial')
        data.to_csv(pending,index=False)
        pending.replace(dest)
    print(table.groupby(['device','label','program'])[['direct','plain','network','reflected','joint','joint_shots']]
          .mean().groupby(level=[0,1]).mean().round(5).to_string())
    print(log.query('method=="joint"').groupby(['device','rerun'])[['any_false','miss','shot','shot_limit']].mean())
    print('By device',table.groupby('device').discharged.sum().to_dict())
    return table,log


def freeze(name,files,details):
    spec = dict(details=details,devices=DEVICES,repeats=256,
                sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
    lock = FOLDER/f'{name}_protocol.json'
    if lock.exists():
        assert json.loads(lock.read_text())==json.loads(json.dumps(spec))
    else:
        lock.write_text(json.dumps(spec,indent=2))


def run(stage):
    start = perf_counter()
    check()
    repeats = 48 if stage=='smoke' else 256
    if stage=='full':
        freeze('guard',[Path(__file__),Path(__file__).with_name('phase_guard.py'),
                        FOLDER/'release_factorial_protocol.json',OUT/'release_factorial_full.csv',
                        OUT/'release_factorial_usage_full.csv'],
               'Retrospective on all historical contexts. Guard all methods equally and refund no resources '
               'for discharged pairs. Recompute paired effects and whole-suite false alarms.')
    tasks = [(device,*entry) for device in DEVICES for entry in panels(stage)]
    bank = {d:[] for d in DEVICES}
    with ProcessPoolExecutor(min(5,max(1,(os.cpu_count() or 4)//4))) as pool:
        for i,group in enumerate(pool.map(design,tasks),1):
            bank[group[0][0]['device']].extend(group)
            if i%14==0:
                print('compiled',i,len(tasks),round(perf_counter()-start,1),flush=True)
        results = list(pool.map(simulate,[(d,rows,repeats) for d,rows in bank.items()]))
    table,log = save('guard',stage,results)
    assert len(table)==(73 if stage=='smoke' else 433)*len(DEVICES)


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
