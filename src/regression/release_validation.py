"""Rebuild regression outcomes from trial records and verify the frozen inputs."""
import sys
import json
from hashlib import sha256
from release_evidence import read, reconcile, np, pd, STUDY, DATA
from release_catalog import CATALOG


KEY = ['panel','package','fix','device']
TREATMENT = ['branch','policy','merged','n','mode']
PRICES = ['shots','cx','gates','bits']


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def protocols():
    records = []
    for path in sorted(CATALOG.glob('*_protocol.json')):
        spec = json.loads(path.read_bytes())
        for file,expected in {**spec['sha256'],**{'data/regression/angles/bell_sweep_'+d+'_raw.json':v
                              for d,v in spec.get('sha256_counts',{}).items()}}.items():
            assert digest(DATA.parent/file)==expected,(path,file)
            records.append(dict(protocol=path.name,file=file,digest=expected))
    return pd.DataFrame(records)


def catalog(stage, prefix):
    source = CATALOG/'placed' if prefix else CATALOG
    index = read(prefix+'catalog',stage)
    assert not index.duplicated(KEY).any()
    for r in index.itertuples():
        path = source/r.filename
        assert digest(path)==r.digest
        info = json.loads(path.read_bytes())
        assert all(getattr(r,k)==v for k,v in info['key'].items())
        rows = info['entries']
        assert len(rows)==r.cases and sum(e['meta']['changed'] for e in rows)==r.changed
        assert sum(bool(e['choices']) for e in rows)==r.active
        for e in rows:
            assert e['choices'] or not e['meta']['changed']
            for plan in e['choices'].values():
                assert plan['residual']<1e-8
                assert plan['cost']==e['choices']['direct']['cost']
    return index


def audit_runs(stage,prefix):
    extra = prefix=='additional_'
    repeats = 256 if stage=='full' else (48 if prefix=='placed_' else 32)
    log = read(prefix+'runs',stage,True)
    groups = KEY+TREATMENT
    assert (log.hits.between(0,log.changed)&log.false.between(0,log.active-log.changed)).all()
    assert (log.exact==((log.hits==log.changed)&(log.false==0))).all()
    assert (log.any_hit==(log.hits>0)).all()
    assert not log.duplicated(groups+['trial']).any() and log.trial.between(0,repeats-1).all()
    for resource in PRICES:
        assert log[resource].between(0,log[resource+'_cap']).all()
    assert (log.shots_cap==log.active*log.n*2).all()
    log['any_false'] = log.false>0
    by = log.groupby(groups,sort=True)
    assert (by.size()==repeats).all()
    table = by[['active','changed','hits','false','exact','any_hit','any_false',*PRICES]].mean()
    assert (table.reset_index().query('mode=="rerun"').changed==0).all()
    assert (table.reset_index().groupby(KEY+['n']).size()==(12 if extra else 14)).all()
    if not extra:
        cases = read(prefix+'cases',stage,True)
        assert not cases.duplicated(groups+['index']).any()
        assert cases.alarms.between(0,repeats).all() and (cases.repeats==repeats).all()
        assert (cases.positive==((cases.tv>1e-10)&(cases['mode']=='released'))).all()
        cases['hits'] = cases.positive*cases.alarms
        cases['false'] = cases.alarms-cases.hits
        reconstructed = cases.groupby(groups).agg(active=('index','size'),changed=('positive','sum'),
                                                  hits=('hits','sum'),false=('false','sum'))
        reconstructed[['hits','false']] /= repeats
        assert reconstructed.index.equals(table.index)
        np.testing.assert_allclose(reconstructed,table[reconstructed.columns],atol=1e-12,rtol=0)
        if stage=='full':
            index = catalog(stage,prefix).set_index(KEY).sort_index()
            data = table.reset_index().query('mode=="released"').groupby(KEY)[['active','changed']].mean()
            assert data.index.equals(index.index)
            np.testing.assert_array_equal(index[['active','changed']],data)
    else:
        for key,part in table.reset_index().groupby(KEY):
            panel,_,fix,device = key
            path = CATALOG/'additional'/f'{panel}_{fix}_{device}.json'
            rows = json.loads(path.read_bytes())['entries']
            assert (part.active==sum(bool(e['choices']) for e in rows)).all()
            changed = sum(e['meta']['changed'] for e in rows)
            assert (part[part['mode']=='released'].changed==changed).all()
    print(prefix or 'original',len(log),len(table),flush=True)
    return table.reset_index()


def replay(stage):
    raw = read('ibm_runs',stage,True)
    keys = ['device','n','mode','method','policy']
    assert not raw.duplicated(keys+['offset','trial']).any()
    assert raw.shots.between(0,12*raw.n).all() and (raw.hits<=raw.changes).all()
    assert (raw.any_false==(raw.false>0)).all() and (raw.false<=6-raw.changes).all()
    counts = raw.groupby(keys).agg(hits=('hits','sum'),changes=('changes','sum'),
                         family_error=('any_false','mean'),shots=('shots','mean'))
    counts['recall'] = counts.hits/counts.changes.replace(0,np.nan)
    actual = read('ibm_summary',stage).set_index(keys).sort_index()
    assert counts.index.equals(actual.index)
    np.testing.assert_allclose(counts,actual,atol=1e-12,rtol=0,equal_nan=True)
    return counts.reset_index()


def downstream_counts(stage,evidence):
    reuse = read('reuse',stage)
    assert not reuse.duplicated(['panel','fix','budget','method']).any()
    if stage=='full':
        joined = reuse.merge(evidence[['panel','fix','inputs','unique','flips']],
                    on=['panel','fix'],suffixes=('','_raw'),validate='many_to_one')
        assert len(joined)==len(reuse)==len(evidence)*9
        for field in ['unique','flips']:
            assert (joined[field]==joined[field+'_raw']*joined.repeats).all()
        assert (joined.checks==joined.inputs_raw*joined.repeats).all()
    for name in ['native','evolution']:
        outcomes = read(name,stage)
        keys = ['family','width','initial','device','cap']
        if name=='evolution':
            keys.append('cycle')
            assert (outcomes.supported==(outcomes.cycle|(outcomes.device=='ideal')|(outcomes.method!='two'))).all()
            outcomes = outcomes[outcomes.supported]
        assert not outcomes.duplicated([*keys,'method']).any()
        assert (outcomes.groupby(keys)[['flips','unique','checks']].nunique()==1).all().all()
        assert (outcomes.max_bias<=outcomes.max_bound+1e-8).all()
        assert outcomes.shots.between(1,outcomes.cap).all()
        assert (outcomes.certified_flip<=outcomes.flips).all()
        assert (outcomes.errors<=outcomes.certified).all()
    assert (reuse.certified_flip<=reuse.flips).all() and (reuse.errors<=reuse.certified).all()
    return reuse
