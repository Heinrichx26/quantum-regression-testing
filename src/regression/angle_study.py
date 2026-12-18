"""Run smoke, development, then freeze the independent test protocol."""
from angle_trials import process, FOLDER, json, sha256
from inputs import ROOT, OUT, DATA
from angle_cases import PANEL, NUMBERS
from shared_cases import graphs
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import pandas as pd
from time import perf_counter


def programs(stage):
    if stage=='pilot':
        return ['symmetry','qaoa_n3','P101','P41','P490','P823','shared_6','shared_7','shared_13','shared_29']
    if stage=='development':
        names = [x.stem for x in (DATA/'qasmbench').glob('*.qasm')]
        previous = json.loads((OUT/'holdout_manifest.json').read_text())
        names += [x['program'] for x in previous if x['source']=='QASMBench']
        return sorted(names)+['P'+str(i) for i in NUMBERS[3:63]]
    if stage=='confirm':
        return ['P'+str(i) for i in PANEL]+[x for x in graphs() if x not in programs('pilot')]
    raise ValueError(stage)


def freeze():
    modules = ['angle_cases','angle_sim','angle_trials','angle_study','spectral','shared_cases',
               'specialize','paired','simulate','inputs','fetch']
    paths = [Path(__file__).with_name(x+'.py') for x in modules]
    paths += [DATA/'regression'/f'P{n}.qasm' for n in PANEL]
    protocol = dict(critical='switch, cap 1024, bet, alpha .05',repeats=128,
         primary='probe vs direct among changed edits. Report equal-output alarms and shots separately by corpus.',
         rule='Maximum TV over specified inputs above 1e-8. All eligible edits. No replacement for empty programs.',
         inference='4000 paired cluster bootstrap resamples at base program or graph level. Report sham separately.',
         programs=programs('confirm'),excluded=programs('pilot'),
         sha256={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths})
    assert set(protocol['programs']).isdisjoint(programs('pilot')+programs('development'))
    path=FOLDER/'protocol.json'
    if path.exists():
        if json.loads(path.read_text())!=protocol:
            raise ValueError('changed protocol')
    else:
        path.write_text(json.dumps(protocol,indent=2))
    return protocol


def study(stage):
    FOLDER.mkdir(exist_ok=True)
    start=perf_counter()
    names=programs(stage)
    if stage=='confirm':
        freeze()
    repeats=32 if stage=='pilot' else 128
    jobs=[(stage,name,repeats) for name in names]
    manifest=[]
    frames=[]
    with ProcessPoolExecutor(max_workers=min(len(names),8,max(1,(os.cpu_count() or 2)//3))) as pool:
        for record,rows in pool.map(process,jobs):
            manifest.append(record)
            if rows:
                frames.append(pd.DataFrame(rows))
            if len(manifest)%25==0:
                print(len(manifest),len(names),round(perf_counter()-start,1),flush=True)
    data=pd.concat(frames,ignore_index=True)
    assert data.alarm.between(0,1).all() and data.fraction.between(0,1).all()
    prefix='angle_'+stage
    (OUT/f'{prefix}_manifest.json').write_text(json.dumps(manifest,indent=2))
    data.to_csv(OUT/f'{prefix}.csv.gz',index=False)
    groups=['source','mode','method','setting','cap','label']
    summary=data.groupby(groups).agg(programs=('program','nunique'),edits=('alarm','size'),
                    alarm=('alarm','mean'),shots=('shots','mean'),fraction=('fraction','mean')).reset_index()
    summary.to_csv(OUT/f'{prefix}_rates.csv',index=False)
    print('Maximum identity residual',max(r['error'] for r in manifest))
    print(summary.query('cap==1024 & method=="bet" & setting=="switch"').round(4).to_string(index=False))


if __name__=='__main__':
    study(sys.argv[1])
