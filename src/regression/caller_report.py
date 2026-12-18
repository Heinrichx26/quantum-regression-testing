"""Export the affected argument, input state, caller precision, and version pair."""
from phase_distance import distributions, corpus
from release_audit import read, write, np, pd, sys


KEY = ['panel','package','fix','value','precision','state']


def peak(p):
    idx = p.argmax(1)
    ordered = np.sort(p,axis=1)
    gap = ordered[:,-1]-ordered[:,-2]
    return pd.array(np.where(gap>1e-9,idx,np.nan),dtype='Int64'), gap


def run(stage):
    impact = read('impact',stage)
    fixes = read('repair_sources',stage)
    sources = fixes[['panel','package','fix','version','reference','source']]
    blocks = []
    for panel,package,fix,value,pair in corpus(stage=='smoke'):
        for precision in sorted(impact.precision.unique()):
            cells = 2**int(precision)
            new,old = [distributions(op,cells) for op in pair]
            before,gap_old = peak(old)
            after,gap_new = peak(new)
            states = [format(i,'0'+str(len(pair[0]).bit_length()-1)+'b') for i in range(len(pair[0]))]
            blocks.append(pd.DataFrame(dict(panel=panel,package=package,fix=fix,value=value,precision=precision,
                     state=np.arange(len(old)),input=[*states,'uniform'],old_output=before,new_output=after,
                     old_gap=gap_old,new_gap=gap_new)))
    report = pd.concat(blocks,ignore_index=True).merge(impact[KEY+['changed','equiv','distance','unique',
             'mode_change','controlled','transport_error']],on=KEY,validate='one_to_one')
    report = report.merge(sources,on=['panel','package','fix'],validate='many_to_one')
    assert len(report)==len(impact)
    report['scalar_change'] = report.changed & report.equiv
    tied = report.old_output.isna() | report.new_output.isna()
    changed = (report.old_output!=report.new_output).fillna(False)
    assert (tied==~report.unique).all() and (changed==report.mode_change).all()
    report['outcome'] = np.where(tied,'tie',np.where(changed,'changed','stable'))
    distance = (report.old_output-report.new_output).abs() / (2**report.precision)
    report['turns'] = np.minimum(distance,1-distance)
    reference = read('caller_distance',stage).set_index(KEY).sort_index()
    np.testing.assert_allclose(report.set_index(KEY).sort_index().turns.to_numpy(dtype=float,na_value=np.nan),
                               reference.turns,equal_nan=True)
    sdk = read('public_chain',stage)
    check = report.query('package=="Qiskit" and precision==3').merge(sdk,
         on=['panel','fix','value','state'],suffixes=('','_sdk'),validate='one_to_one')
    assert len(check)==len(sdk)
    for which in ['old_output','new_output']:
        assert (check[which].isna()|(check[which]==check[which+'_sdk'])).all()
    report['verified_native'] = (report.package=='Qiskit') & (report.precision==3)
    fields = ['package','fix','version','reference','value','input','precision','outcome','old_output',
              'new_output','turns','distance','old_gap','new_gap','scalar_change','controlled',
              'transport_error','verified_native','source','panel']
    exports = report[fields].rename(columns={'version':'old_version','reference':'fixed_version',
                   'value':'argument','distance':'total_variation','controlled':'controlled_probe_at_example_threshold'})
    write('caller_report',stage,exports)
    print(report[report.scalar_change & ~report.controlled].groupby(
          [report.panel.eq('fresh_full'),'precision'])[['unique','mode_change']].sum().to_string())
    print(len(report),len(check))


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full') and __debug__
    run(sys.argv[1])
