"""Reconcile stored trials against frozen manifests before comparing matched edits."""
import sys
import pandas as pd
import numpy as np
from angle_inference import check
from inputs import OUT, seeds
from inference import locked


def compare(frame, before, after, trials=4000):
    pairs = frame[['program', before, after]].copy()
    pairs.columns = ['program', 'before', 'after']
    assert pairs.notna().all().all()
    pairs['delta'] = pairs.after - pairs.before
    pairs['count'] = 1
    clusters = pairs.groupby('program').sum()
    n = len(clusters)
    draws = seeds('audit_pairs', n).multinomial(n, np.full(n, 1/n), size=trials)
    samples = draws @ clusters.to_numpy()
    bounds = np.quantile(samples[:, :3] / samples[:, 3:], [.025, .975], axis=0)
    report = dict(programs=n, edits=len(frame))
    for i, name in enumerate(['before', 'after', 'delta']):
        report[name] = pairs[name].mean()
        report[name+'_low'], report[name+'_high'] = bounds[:, i]
    return report


def routing(stage):
    original = locked(stage).query('mode=="screen" & method=="bet" & cap==1024 & setting=="switch" & version!="base"')
    runs = pd.read_csv(OUT/f'{stage}_routing.csv')
    key = ['program', 'version']
    pd.testing.assert_frame_equal(runs[original.columns].set_index(key).sort_index(),
                                 original.set_index(key).sort_index())
    controls = pd.read_csv(OUT/f'{stage}_routed_controls.csv').query('mode=="probe"')
    eligible = runs.loc[runs.use_probe].set_index(key).sort_index()
    probes = controls.set_index(key).sort_index()
    assert eligible.index.is_unique and eligible.index.equals(probes.index)
    for field in ['tv', 'alarm', 'shots']:
        assert np.allclose(eligible[field+'_probe'], probes[field])
        assert runs[field+'_probe'].notna().equals(runs.use_probe)
    for field in ['alarm', 'shots']:
        assert np.allclose(runs['routed_'+field], runs[field+'_probe'].fillna(runs[field]))
    assert np.allclose(eligible.tv, probes.tv, atol=1e-8)
    for source, group in runs.groupby('source'):
        for name, subset in [('all', group), ('eligible', group[group.use_probe]),
                             ('fallback', group[~group.use_probe])]:
            if subset.empty:
                continue
            for label, panel in [('all', subset), *subset.groupby('label')]:
                field = 'shots' if label=='all' else 'alarm'
                yield dict(source=source, scope=name, label=label, measure=field,
                           supported=panel.use_probe.sum(), **compare(panel, field, 'routed_'+field))


def angles(stage):
    counts = check(stage)
    trials = pd.read_csv(OUT/f'angle_{stage}.csv.gz')
    keys = ['program','site','edit']
    assert not trials.duplicated(keys+['mode','method','setting','cap']).any()
    assert trials.single_shift_tv.isna().equals(trials.degree.eq(1))
    assert trials.drop(columns='single_shift_tv').notna().all().all()
    main = trials.query('method=="bet" & cap==1024 & mode=="probe" & setting=="switch"')
    assert main.groupby('program').size().to_dict()==counts
    assert np.allclose(main.tv, main.scale*main.probe_tv, atol=1e-8)
    qoin = main.query('source=="QOIN"').set_index(keys).sort_index()
    alt = pd.read_csv(OUT/f'angle_{stage}_comparators.csv')
    for _, part in alt.groupby(['method','mode']):
        pd.testing.assert_series_equal(part.set_index(keys).sort_index().label, qoin.label)
    port = pd.read_csv(OUT/f'angle_{stage}_qoin.csv').query('label!="sham"')
    for _, part in port.groupby('method'):
        pd.testing.assert_series_equal(part.set_index(keys).sort_index().label, qoin.label)
    print('QOIN',len(qoin),qoin.index.get_level_values(0).nunique())
    fixed = trials.query('method=="bet" & mode in ["probe","direct"] & source=="QOIN"').copy()
    fixed['gate'] = fixed.site.str.split('_').str[-1]
    fixed['distance'] = pd.cut(fixed.tv, [-1,1e-8,.001,.01,.05,.1,1.00001])
    groups = ['setting','mode','label','cap']
    for key in ['distance','gate','edit','tested']:
        for group, panel in fixed.groupby(groups+[key], observed=True):
            yield dict(zip(groups, group[:-1]), factor=key, value=str(group[-1]),
                       programs=panel.program.nunique(), edits=len(panel),
                       alarm=panel.alarm.mean(), shots=panel.shots.mean())


def run(smoke):
    stage = 'smoke' if smoke else 'holdout'
    panel = 'pilot' if smoke else 'confirm'
    route = pd.DataFrame(routing(stage))
    boundary = pd.DataFrame(angles(panel))
    if not smoke:
        check('extension')
    route.to_csv(OUT/f'{stage}_routing_intervals.csv', index=False)
    boundary.to_csv(OUT/f'angle_{panel}_boundary.csv', index=False)
    print(route.query('scope=="all"').round(5).to_string(index=False))
    print(boundary.query('setting=="switch" & label=="changed" & cap==1024 & factor=="gate"').round(4).to_string(index=False))


if __name__=='__main__':
    run(sys.argv[1]=='smoke')
