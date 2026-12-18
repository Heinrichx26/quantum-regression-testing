"""Pre-specified paired comparisons on additional parameter bindings."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from time import perf_counter
from patch_execution import execute_path, ideal, np
from compact_path import compress, plan
from tangent_score import predict
from projection_test import sample
from bench_cases import panel, versions
from paired import streams, monitor
from audit_pairs import compare
from inputs import DATA, OUT, seeds, sha256
import pandas as pd


FOLDER = DATA / 'regression' / 'patch'


def sequence(pair, key, repeats):
    block = streams({'chip':pair[:,None]}, np.arange(1), seeds(*key,'blocks'), repeats, [('chip','chip')])
    for method, cap, flags, when in monitor(block, seeds(*key,'pair'), repeats, 1):
        if method == 'bet' and cap == 1024:
            return dict(bet=flags.mean(), bet_shots=2*when.mean())


def measure(pair, forecast, key, repeats):
    if pair is None:
        return dict(pearson=0., projection=0., combined=0., bet=0., bet_shots=0., sham=0., tv=0.)
    scores = sample(pair, 1024, repeats, forecast, seeds(*key,'test'))
    sham = sample(pair[[0,0]], 1024, repeats, forecast, seeds(*key,'sham'))['combined']
    return dict(**scores, **sequence(pair, key, repeats), sham=sham, tv=abs(pair[1]-pair[0]).sum()/2)


def process(task):
    job, repeats = task
    family, width, draw = job
    name = f'{family}_{width}_{draw}'
    output, cache = [], {}
    for edit, left, right, n in versions(job):
        start = perf_counter()
        raw = plan(left, right)
        compact = compress(left, right, raw)
        forecast = predict(raw)
        seconds = perf_counter()-start
        assert forecast is not None
        truth = np.array([ideal(left), ideal(right)])
        tv = abs(truth[0]-truth[1]).sum()/2
        label = 'changed' if tv > 1e-8 else 'same_output'
        if edit == 'cancellation':
            assert not len(compact.start) and label == 'same_output'
        unchanged = compact is raw
        ref = execute_path(raw, truth)
        new = ref if unchanged else execute_path(compact, truth)
        for route, (direct, joint, meta) in [('raw',ref),('compact',new)]:
            for mode, pair in [('direct',direct),('joint',joint)]:
                key = ('patch', name, edit, 'raw' if unchanged else route, mode)
                stats = measure(pair, forecast, key, repeats)
                if pair is not None:
                    cache[f'{edit}_{route}_{mode}'] = pair
                settings = 2 if mode=='direct' and pair is not None else meta['settings']
                output.append(dict(program=name, family=family, width=width, draw=draw, edit=edit,
                                   parameters=n, sites=len(raw.start), blocks=len(compact.start),
                                   route=route, mode=mode, label=label, ideal_tv=tv, repeats=repeats,
                                   design_seconds=seconds, loss=forecast[0].loss, actual_settings=settings,
                                   shots=2048 if pair is not None else 0, **meta, **stats))
    path = FOLDER/f'{name}.npz'
    with path.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f, **cache)
    path.with_suffix('.part').replace(path)
    return output


def freeze(jobs, repeats):
    names = ['patch_study','patch_execution','projection_test','tangent_score','compact_path','bench_cases',
             'multi_edit','detect_edit','conditional_test','paired','simulate','inputs','audit_pairs']
    files = [Path(__file__).with_name(m+'.py') for m in names]
    protocol = dict(jobs=jobs, repeats=repeats, rank=8, shots=1024, permutations=99,
                    primary='Paired gain in combined over raw joint permutation Pearson on changed patches. '
                            'Family-width cluster bootstrap. Same compiler and 1024 shots per arm.',
                    secondary='Extents, cached exact reruns, same-output edits, bet and loss of each component. '
                              'Statically eliminated cases charge zero and return no alarm.',
                    sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
    path = FOLDER/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(protocol))
    else:
        path.write_text(json.dumps(protocol, indent=2))


def effects(data):
    df = data.copy()
    df['method'] = df.route + '_' + df['mode']
    for label, group in df.groupby('label'):
        table = group.pivot(index=['family','width','program','edit'], columns='method',
                            values=['combined','pearson','bet','projection'])
        for baseline in [('pearson','raw_direct'),('bet','raw_joint'),('pearson','raw_joint'),
                         ('combined','raw_direct'),('combined','raw_joint'),('combined','compact_direct'),
                         ('pearson','compact_joint'),('projection','compact_joint')]:
            values = table[[baseline, ('combined','compact_joint')]].copy()
            values.columns = ['prior','new']
            values = values.reset_index()
            values['program'] = values.family + '_' + values.width.astype(str)
            for edit, subset in [('all',values), *values.groupby('edit')]:
                yield dict(label=label, edit=edit, baseline='_'.join(baseline), **compare(subset,'prior','new'))


def run(stage):
    FOLDER.mkdir(exist_ok=True)
    smoke = stage=='smoke'
    jobs = ([(f,6,-17) for f,_,_ in panel(True)] if smoke else [(f,w,d+30) for f,w,d in panel(False)])
    repeats = 48 if smoke else 128
    if not smoke:
        freeze(jobs, repeats)
    rows = []
    start = perf_counter()
    with ProcessPoolExecutor(min(6, max(1,(os.cpu_count() or 4)//4))) as pool:
        for i, batch in enumerate(pool.map(process, [(job,repeats) for job in jobs]),1):
            rows.extend(batch)
            if i%20 == 0:
                print(i, len(jobs), round(perf_counter()-start,1), flush=True)
    data = pd.DataFrame(rows)
    assert data.program.nunique()==len(jobs) and not data.isna().any().any()
    assert data.groupby(['program','edit']).size().eq(4).all()
    assert not data.duplicated(['program','edit','route','mode']).any()
    for metric in ['bet','combined','pearson','projection','sham']:
        assert data[metric].between(0,1).all()
    report = pd.DataFrame(effects(data))
    data.to_csv(OUT/f'patch_{stage}.csv', index=False)
    report.to_csv(OUT/f'patch_effects_{stage}.csv', index=False)
    print(data.groupby(['label','route','mode'])[['bet','pearson','projection','combined','sham']].mean().round(5))
    print(report.query('label=="changed" & baseline=="pearson_raw_joint"').round(5).to_string(index=False))
    print('Largest residual',data.residual.max(), 'Elapsed', round(perf_counter()-start,1))


if __name__ == '__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
