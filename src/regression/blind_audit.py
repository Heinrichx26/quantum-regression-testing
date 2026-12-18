"""Audit the blinded factorial comparison and report repair-paired effects."""
from release_audit import effect, read, write, pd, np, sys


def holm(values):
    order = np.argsort(values)
    correction = np.maximum.accumulate(np.asarray(values)[order]*np.arange(len(values),0,-1))
    return np.minimum(1,correction[np.argsort(order)])


def run(stage):
    raw = read('blind_runs',stage,True)
    keys = ['panel','quota','regime','method','branch']
    unit = ['panel','fix','quota','regime','trial']
    assert not raw.duplicated([*keys,'fix','trial']).any()
    assert raw.missed.between(0,raw.changes).all() and raw.shots.between(1,raw.cap).all()
    assert (raw.exact==((raw.missed==0)&~raw.any_false)).all()
    assert (raw[raw.regime=='rerun'].changes==0).all()
    assert (raw.groupby(unit).size()==24).all()
    assert (raw.groupby(unit)[['changes','cap']].nunique()==1).all().all()
    expected = read('blind_summary',stage).set_index(keys).sort_index()
    actual = raw.groupby(keys)[list(expected.columns)].mean()
    assert actual.index.equals(expected.index)
    np.testing.assert_allclose(actual,expected,atol=1e-9,rtol=0)
    rows = []
    selected = raw[(raw.regime=='mixed') & (raw.branch=='reflected')]
    for (panel,quota),t in selected.groupby(['panel','quota']):
        data = t.groupby(['method','fix'])[['exact','shots']].mean()
        ref = data.loc['pooled']
        series = []
        for method in sorted(set(t.method)-{'pooled'}):
            baseline = data.loc[method]
            gain = effect(panel,method,'exact_gain',ref.exact-baseline.exact)
            cost = effect(panel,method,'shots_saved',baseline.shots-ref.shots,baseline.shots)
            series.append(dict(**gain,quota=quota,baseline=baseline.exact.mean(),method_rate=ref.exact.mean(),
                               saved=cost['estimate'],saved_low=cost['low'],saved_high=cost['high']))
        block = pd.DataFrame(series)
        block['holm_sign_p'] = holm(block.sign_p.to_numpy())
        rows.append(block)
    results = pd.concat(rows,ignore_index=True)
    print(results.query('panel=="full" and quota==8')[['comparison','estimate','low','high','wins',
          'ties','losses','holm_sign_p','saved']].round(5).to_string(index=False))
    write('blind_effects',stage,results)


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full') and __debug__
    run(sys.argv[1])
