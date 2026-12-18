"""Cross probe construction with eight decision rules on blinded repair suites."""
from release_catalog import CATALOG, STUDY, freeze, ProcessPoolExecutor, Path, np, pd, json, sys, WORKERS
from release_evidence import read
from power_scores import compare
from inputs import seeds


def make_rows(files,branch):
    groups = [json.loads(path.read_bytes())['entries'] for path in files]
    for block in zip(*groups,strict=True):
        meta = block[0]['meta']
        assert all(r['meta']==meta for r in block)
        if not block[0]['choices']:
            assert not meta['changed'] and not any(r['choices'] for r in block)
            continue
        options = [r['choices'][branch] for r in block]
        distributions = [np.array(c['pair']) for c in options]
        signals = [np.array(c['signal']) for c in options]
        costs = np.concatenate([np.array(c['cost']) for c in options])
        yield meta['value'],meta['basis'],meta['changed'],distributions,signals,costs


def assess(job):
    panel,fix,files,repeats,size,quotas = job
    results = []
    for branch in ['direct','plain','reflected']:
        rows = list(make_rows(files,branch))
        costs = np.stack([r[5] for r in rows])
        for quota in quotas:
            for regime in ['mixed','rerun']:
                key = ('release_factorial',panel,fix,quota,regime)
                ratio = .25 if regime=='mixed' else 1.
                mask = seeds(*key).random((repeats,len(rows)))<ratio
                truth = ~mask & np.array([r[2] for r in rows])
                for method,alarm,first,extra in compare(rows,mask,quota,size,key):
                    usage = (first+extra)@costs
                    assert (usage<=quota*costs.sum(0)).all()
                    shots = usage[:,::4].sum(1)
                    false = (alarm&~truth).any(1)
                    missed = (truth&~alarm).sum(1)
                    results.append(pd.DataFrame(dict(panel=panel,fix=fix,method=method,branch=branch,
                           regime=regime,quota=quota,trial=np.arange(repeats),changes=truth.sum(1),
                           missed=missed,any_false=false,exact=(missed==0)&~false,shots=shots,
                           cap=quota*costs[0,::4].sum()*len(rows))))
    return pd.concat(results,ignore_index=True)


def run(stage):
    smoke = stage=='smoke'
    repeats,size = (48,32768) if smoke else (256,524288)
    quotas = [8] if smoke else [8,16]
    cases = read('placed_catalog','full').sort_values('device')
    groups = {(panel,fix):[CATALOG/'placed'/name for name in rows.filename]
              for (panel,fix),rows in cases.groupby(['panel','fix'])}
    for fix in read('additional_client','full').fix.unique():
        groups['echo_full',fix] = sorted((CATALOG/'additional').glob(f'echo_full_{fix}_*.json'))
    assert len(groups)==30 and all(len(g)==5 for g in groups.values())
    if not smoke:
        code = [Path(__file__).with_name(file+'.py') for file in
                ('blinded_releases','power_scores','staged_scores','matched_mergers','calibrated_rules')]
        freeze('blinded_releases',dict(repeats=repeats,size=size,quotas=quotas,primary=8,
              task='Mask 25% of input comparisons with identical reference calls before sampling. '
              'One decision per unmerged active context, independent measurement streams across '
              'five calibrations. Retain original same-reference suites as negative controls. '
              'Rank calibration of published aggregation scores with identical adaptive design.'),
              code+[CATALOG/'placement_protocol.json',CATALOG/'additional_protocol.json']+
              [path for files in groups.values() for path in files])
    tasks = [(panel,fix,files,repeats,size,quotas) for (panel,fix),files in groups.items()
             if not smoke or (panel!='fresh_full' and fix in ('router','issue5308','unroll'))]
    with ProcessPoolExecutor(min(WORKERS,len(tasks))) as pool:
        tables = []
        for result in pool.map(assess,tasks):
            tables.append(result)
            if len(tables)%5==0:
                print('suites',len(tables),flush=True)
    log = pd.concat(tables,ignore_index=True)
    assert len(log)==len(tasks)*len(quotas)*repeats*3*8*2
    assert (log.shots<=log.cap).all()
    assert (log.groupby(['panel','fix','quota','regime','trial']).changes.nunique()==1).all()
    summary = log.groupby(['panel','quota','regime','method','branch'])[
        ['exact','any_false','changes','missed','shots']].mean().reset_index()
    log.to_csv(STUDY/f'blind_runs_{stage}.csv.gz',index=False)
    summary.to_csv(STUDY/f'blind_summary_{stage}.csv',index=False)
    print(summary.query('panel=="full" and quota==8 and regime=="mixed"').pivot(
          index='method',columns='branch',values='exact').round(4).to_string())


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
