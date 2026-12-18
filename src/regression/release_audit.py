"""Validate trial outputs and quantify paired differences with repairs as clusters."""
from scipy.stats import binomtest
from release_validation import (audit_runs, protocols, catalog, replay, downstream_counts,
                                STUDY, read, reconcile, pd, np, sys, PRICES)


def effect(panel, comparison, metric, gain, denominator=None):
    numerator = gain.to_numpy(dtype=float)
    assert gain.index.is_unique and np.isfinite(numerator).all()
    base = np.ones_like(numerator) if denominator is None else denominator.loc[gain.index].to_numpy()
    count = len(numerator)
    draws = np.random.default_rng(19764).integers(0,count,size=(20000,count))
    weights = base[draws].sum(1)
    usable = weights>0
    values = numerator[draws].sum(1)[usable]/weights[usable]
    low,high = np.quantile(values,[.025,.975])
    wins,losses = (numerator>1e-12).sum(),(numerator< -1e-12).sum()
    p = binomtest(wins,wins+losses).pvalue if wins+losses else 1.
    return dict(panel=panel,comparison=comparison,metric=metric,repairs=count,
                estimate=numerator.sum()/base.sum(),low=low,high=high,wins=wins,
                ties=count-wins-losses,losses=losses,sign_p=p,valid_draws=usable.sum())


def comparison_rows(placed,original,extra):
    def at_primary(table):
        return table[(table['mode']=='released')&(table.n==32)].copy()
    block = pd.concat([at_primary(placed),at_primary(extra)])
    block['method'] = block.branch+'_'+block.policy+np.where(block.merged,'','_uncached')
    for panel,data in block.groupby('panel'):
        if panel.startswith('native_'):
            continue
        groups = data.groupby(['method','fix'])[['exact',*PRICES]].mean()
        main = groups.loc['reflected_adaptive']
        for name in groups.index.get_level_values(0).unique():
            if name=='reflected_adaptive':
                continue
            base = groups.loc[name]
            yield effect(panel,name,'exact_gain',main.exact-base.exact)
            for unit in PRICES:
                if base[unit].sum()>0:
                    yield effect(panel,name,unit+'_saved',base[unit]-main[unit],base[unit])
    old = at_primary(original)
    def layout_summary(table):
        return table.query('branch=="reflected" and merged and policy=="adaptive"').groupby(['panel','fix']).exact.mean()
    new = layout_summary(at_primary(placed[placed.device.isin(old.device)]))
    previous = layout_summary(old)
    if new.index.equals(previous.index):
        for panel, gain in (new-previous).groupby(level=0):
            yield effect(panel,'original_layout','exact_gain',gain)


def reuse_effects(reuse,primary):
    subset = reuse[reuse.budget==primary].copy()
    subset['stratum'] = np.where(subset.panel=='fresh_full','fresh_full','historical')
    for panel,group in subset.groupby('stratum'):
        methods = group.set_index(['method','fix']).sort_index()
        baseline = methods.loc['cache']
        proposed = methods.loc['same_cost']
        assert (proposed.shots<=baseline.shots).all()
        yield effect(panel,'cache','calls_saved',baseline.calls-proposed.calls,baseline.calls)
        for key,den in [('certified','unique'),('certified_flip','flips')]:
            if baseline[den].sum()>0:
                yield effect(panel,'cache',key+'_gain',proposed[key]-baseline[key],baseline[den])


def write(name,stage,table):
    path = STUDY/(name+'_'+stage+'.csv')
    partial = path.with_suffix('.partial')
    table.to_csv(partial,index=False,encoding='utf-8-sig')
    partial.replace(path)


def run(stage):
    locks = protocols()
    notes, repairs = reconcile(stage)
    reuse = downstream_counts(stage,repairs)
    replay(stage)
    if stage=='smoke':
        catalog(stage,'')
        catalog(stage,'placed_')
    original,placed,extra = [audit_runs(stage,p) for p in ('','placed_','additional_')]
    all_runs = pd.concat([table.assign(layout=name) for table,name in
                          [(original,'original'),(placed,'placed'),(extra,'extra')]])
    group = ['layout','panel','n','mode','branch','policy','merged']
    metrics = ['any_hit','exact','any_false','changed','hits',*PRICES]
    unit = all_runs.groupby([*group,'package','fix'])[metrics].mean().reset_index()
    summary = unit.groupby(group)[metrics].mean()
    summary['repairs'] = unit.groupby(group).size()
    comparisons = list(comparison_rows(placed,original,extra))
    comparisons.extend(reuse_effects(reuse,512 if stage=='smoke' else 2048))
    results = pd.DataFrame(comparisons)
    for name,table in [('verified_summary',summary.reset_index()),('paired_effects',results),
                       ('repair_means',unit),('repair_sources',repairs),('verified_inputs',locks),
                       ('note_screen',notes)]:
        write(name,stage,table)
    print(results.query('panel=="full" and metric in ["exact_gain","shots_saved"]').round(5).to_string(index=False))
    print('Files',len(locks),'repairs',repairs.fix.nunique())


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full') and __debug__
    run(sys.argv[1])
