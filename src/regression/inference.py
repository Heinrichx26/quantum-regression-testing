"""Report locked program-cluster intervals with paired differences and separate null groups."""
from inputs import DATA, OUT, seeds, np, sha256
import json
import sys
import pandas as pd


def locked(stage):
    protocol = json.loads((DATA/'regression'/'protocol.json').read_text())
    for name, digest in protocol['sha256'].items():
        if sha256((DATA.parent/name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    manifest = json.loads((OUT/f'{stage}_manifest.json').read_text())
    data = pd.read_csv(OUT/f'{stage}_trials.csv')
    if stage == 'holdout':
        assert set(data.program) == set(protocol['holdout'])
        assert not set(protocol['dev']).intersection(protocol['holdout'])
        data = data[~data.program.isin(protocol['omit_from_primary'])]
    for row in manifest:
        f = DATA/'regression'/f"{stage}_{row['program']}.npz"
        assert sha256(f.read_bytes()).hexdigest() == row['sha256'] and row['error'] < 1e-8
    return data


def estimates(frame, key, n):
    ref = frame.query('method=="bet" & mode=="raw"').set_index(['program','version'])
    for (mode,method), g in frame.groupby(['mode','method']):
        offered = g.set_index(['program','version']).loc[ref.index]
        for measure in ('alarm','fraction'):
            if (measure=='fraction') != (key=='edits'):
                continue
            observations = pd.DataFrame({'value':offered[measure], 'delta':offered[measure]-ref[measure], 'weight':1})
            groups = observations.groupby(level=0).sum().to_numpy()
            k = len(groups)
            draws = seeds('programs', k).multinomial(k,np.full(k,1/k),size=n) @ groups
            intervals = np.quantile(draws[:,:2]/draws[:,2:], [.025,.975], axis=0)
            yield dict(mode=mode,method=method,outcome=key,programs=k,versions=len(g),
                       mean=observations.value.mean(),low=intervals[0,0],high=intervals[1,0],
                       delta=observations.delta.mean(),delta_low=intervals[0,1],delta_high=intervals[1,1])


def report(stage):
    data=locked(stage)
    primary=data.query('cap==1024 & setting=="switch"')
    rows=[]
    for source, group in primary.groupby('source'):
        for key, subset in [*group.groupby('label'),('edits',group.query('label!="sham"'))]:
            for row in estimates(subset,key,4000 if stage!='smoke' else 100):
                rows.append(dict(source=source,**row))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/f'{stage}_intervals.csv',index=False)
    print(result.query('mode=="screen" & method=="bet"').round(5).to_string(index=False))
    detail=data.query('mode=="screen" & method=="bet" & label=="changed"').copy()
    detail['effect']=pd.cut(detail.tv,[0,.01,.05,.1,.2,1.00001])
    detail.groupby(['source','setting','cap','effect'],observed=True).agg(
        versions=('alarm','size'),power=('alarm','mean'),fraction=('fraction','mean')).to_csv(OUT/f'{stage}_effects.csv')
    data.groupby(['source','setting','mode','method','cap','label']).agg(
        programs=('program','nunique'),versions=('alarm','size'),alarm=('alarm','mean'),
        shots=('shots','mean'),fraction=('fraction','mean')).to_csv(OUT/f'{stage}_analysis.csv')


if __name__=='__main__':
    report(sys.argv[1])
