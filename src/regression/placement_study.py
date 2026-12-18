"""Matched layout, original seeds and costs. Transfer to two unseen calibrations."""
import sys
from pathlib import Path
from unittest.mock import patch
import release_catalog as catalog
from release_catalog import CATALOG, STUDY, DEVICES, WORKERS, ProcessPoolExecutor, freeze, panels, pd
from release_layout import placed
from release_budget import exercise
import release_budget
import simulate
from qiskit_ibm_runtime.fake_provider import FakeOslo, FakePerth

TRANSFER={'oslo':FakeOslo,'perth':FakePerth}
DEST=CATALOG/'placed'


def build(job):
    with patch.dict(simulate.DEVICES,TRANSFER), patch.object(catalog,'compile_release',placed),          patch.object(catalog,'CATALOG',DEST):
        return catalog.compile_one(job)


def score(job):
    with patch.object(release_budget,'CATALOG',DEST):
        return exercise(job)


def run(stage):
    smoke=stage=='smoke'
    devices=[*DEVICES,*TRANSFER]
    tags=['full','fresh_full']
    tasks=[(d,*task) for tag in tags for task in panels(tag) for d in devices]
    sizes=[32] if smoke else [16,32,64,128]
    repeats=48 if smoke else 256
    if smoke:
        tasks=[task for task in tasks if task[0]=='lagos' and task[3]=='full' and task[2] in
               ('decomposition','cz_shift','issue5308','product','dag_roundtrip')]
    else:
        freeze('placement',dict(devices=devices,transfer=list(TRANSFER),tags=tags,sizes=sizes,
              repetitions=repeats,primary=32,rule='Match physical mapping across branches by optimizing '
              'the projected signal on reflected probes, preserving the exact counts of each gate. '
              'Use identical sampling design as per_release. Retain initial layout results.'),
              [Path(__file__),Path(__file__).with_name('release_layout.py'),
               CATALOG/'per_release_protocol.json',CATALOG/'compile_protocol.json'])
    DEST.mkdir(exist_ok=True)
    rows=[]
    summaries=[]
    with ProcessPoolExecutor(min(WORKERS,len(tasks))) as pool:
        for i,record in enumerate(pool.map(build,tasks),1):
            rows.append(record)
            if i%20==0:
                print('compiled',i,len(tasks),flush=True)
        index=pd.DataFrame(rows)
        index.to_csv(STUDY/f'placed_catalog_{stage}.csv',index=False)
        jobs=[(r.filename,r.digest,sizes,repeats) for r in index.itertuples()]
        for i,data in enumerate(pool.map(score,jobs),1):
            summaries.append(data)
            if i%20==0:
                print('tested',i,len(jobs),flush=True)
    log,cases=[pd.concat(blocks,ignore_index=True) for blocks in zip(*summaries,strict=True)]
    assert len(log)==len(jobs)*len(sizes)*repeats*14
    for tag,table in [('runs',log),('cases',cases)]:
        dest=STUDY/f'placed_{tag}_{stage}.csv.gz'
        pending=dest.with_suffix('.partial')
        table.to_csv(pending,index=False,compression={'method':'gzip','compresslevel':3,'mtime':0})
        pending.replace(dest)
    print(log.query('n==32 and mode=="released" and merged and branch=="reflected" and policy=="adaptive"')
          .groupby('fix')[['any_hit','exact','false','shots']].mean().round(5).to_string())


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
