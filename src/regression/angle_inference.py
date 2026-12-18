"""Frozen primary analyses, paired by edit and clustered by program or graph."""
from angle_study import pd, json, freeze, FOLDER, OUT, sha256, sys, Path
from inputs import np, seeds


def check(stage):
    protocol=freeze()
    if stage=='extension':
        protocol=json.loads((FOLDER/'graph_protocol.json').read_text())
        for name,digest in protocol['sha256'].items():
            assert sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==digest
    manifest=json.loads((OUT/f'angle_{stage}_manifest.json').read_text())
    if stage!='pilot':
        assert [r['program'] for r in manifest]==protocol.get('programs',protocol.get('graphs'))
    for r in manifest:
        file=FOLDER/f"{stage}_{r['program']}.npz"
        assert r['sha256']==sha256(file.read_bytes()).hexdigest() and r['error']<1e-8
    return {r['program']:r['edits'] for r in manifest if r['edits']}


def paired(frame,quantity,draws=4000):
    table=frame.pivot(index=['program','site','edit'],columns='mode',values=quantity)
    assert table.notna().all().all()
    table['delta']=table.probe-table.direct
    table=table[['direct','probe','delta']]
    mean=table.mean().values
    table['weight']=1.
    groups=table.groupby(level=0).sum().to_numpy()
    n=len(groups)
    sample=seeds('angle_clusters',n).multinomial(n,np.full(n,1/n),size=draws) @ groups
    bounds=np.quantile(sample[:,:3]/sample[:,3:],[.025,.975],axis=0)
    result=dict(programs=n,edits=len(table),measure=quantity)
    for i,method in enumerate(['direct','probe','delta']):
        result[method]=mean[i]
        result[method+'_low']=bounds[0,i]
        result[method+'_high']=bounds[1,i]
    return result


def analyze(stage):
    counts=check(stage)
    if stage!='extension':
        data=pd.read_csv(OUT/f'angle_{stage}.csv.gz')
        frame=data.query('setting=="switch" & cap==1024 & mode in ["direct","probe"]')
        one=frame.query('method=="bet" & mode=="probe"')
        assert one.groupby('program').size().to_dict()==counts
        semantic=data.query('method=="bet" & cap==1024 & setting=="switch" & mode!="sham"').copy()
        semantic['altered']=[(getattr(row,row.mode+'_tv')>1e-8)!=(row.tv>1e-8) for row in semantic.itertuples()]
        semantic.groupby(['source','mode','label']).agg(edits=('altered','size'),
                    altered=('altered','sum'),alarm=('alarm','mean')).to_csv(OUT/f'angle_{stage}_semantics.csv')
    cut=pd.read_csv(OUT/f'angle_{stage}_cut.csv').query('cap==1024 & mode in ["direct","probe"]')
    assert cut.query('method=="cut_spend" & mode=="probe"').groupby('program').size().to_dict()=={
        k:n for k,n in counts.items() if k.startswith('shared_')}
    all_data=cut if stage=='extension' else pd.concat([frame,cut])
    for (source,method),sub in all_data.groupby(['source','method']):
        for label,panel in [*sub.groupby('label'), ('all',sub),('measured_null',sub.query('tested>0 & label=="same_output"'))]:
            if panel.empty:
                continue
            for quantity in (['shots'] if label=='all' else ['alarm','shots']):
                yield dict(stage=stage,source=source,method=method,label=label,**paired(panel,quantity))


if __name__=='__main__':
    smoke=sys.argv[1]=='smoke'
    stages=['pilot'] if smoke else ['confirm','extension']
    result=pd.DataFrame(row for stage in stages for row in analyze(stage))
    result.to_csv(OUT/('angle_smoke_intervals.csv' if smoke else 'angle_intervals.csv'),index=False)
    print(result.query('method in ["bet","cut_spend"] & measure=="alarm" & label!="measured_null"').round(4).to_string(index=False))
