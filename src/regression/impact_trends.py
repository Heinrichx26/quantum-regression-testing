"""Matched caller outcomes across precisions with repair-level sensitivity analysis."""
from release_audit import read, effect, write, pd, np, sys


def public_calls(stage,primary):
    sdk = read('public_chain',stage)
    keys = ['panel','fix','value','state']
    qiskit = primary[primary.package=='Qiskit'].set_index(keys).sort_index()
    check = sdk.set_index(keys).sort_index()
    assert check.index.is_unique and check.index.equals(qiskit.index)
    assert check.error.max()<1e-9
    assert (check.unique==qiskit.unique).all() and (check.flip==qiskit.mode_change).all()
    np.testing.assert_allclose(check.distance,qiskit.distance,atol=1e-9,rtol=0)
    assert (check.flip==((check.old_output!=check.new_output)&check.unique)).all()


def trends(frame,stage):
    summaries = []
    for panel,block in frame.groupby(np.where(frame.panel=='fresh_full','new_parameters','historical')):
        levels = sorted(block.precision.unique())
        data = block.pivot(index=['fix','value','state'],columns='precision',values=['unique','mode_change'])
        assert not data.isna().any().any()
        eligible = data.unique.all(axis=1)
        matched = data.mode_change[eligible].astype(int)
        counts = matched.groupby(level=0).sum()
        sizes = matched.groupby(level=0).size()
        for level in levels:
            for scope,sub in [('shared',matched[level]),('individual',data.mode_change[level][data.unique[level]])]:
                cases = sub.groupby(level=0).size()
                flips = sub.groupby(level=0).sum().astype(int)
                row = effect(panel,scope,'flip_fraction',flips,cases)
                left = (flips.sum()-flips)/(cases.sum()-cases)
                summaries.append(dict(**row,precision=level,inputs=cases.sum(),changed=flips.sum(),
                                      omit_one_min=left.min(),omit_one_max=left.max()))
        if len(levels)>1:
            delta = counts[levels[-1]]-counts[levels[0]]
            row = effect(panel,'shared','five_minus_two',delta,sizes)
            summaries.append(dict(**row,precision='5-2',inputs=sizes.sum(),changed=delta.sum()))
    summary = pd.DataFrame(summaries)
    write('precision_effects',stage,summary)
    print(summary.query('comparison=="shared" or precision==3')[['panel','comparison','metric','precision',
          'inputs','changed','estimate','low','high','wins','ties','losses']].round(5).to_string(index=False))


def run(stage):
    frame = read('impact',stage)
    public_calls(stage,frame[frame.precision==3])
    trends(frame[frame.equiv&frame.changed],stage)


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full') and __debug__
    run(sys.argv[1])
