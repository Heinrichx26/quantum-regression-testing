"""Reconcile operator, client and public source records by repair and input."""
from zipfile import ZipFile
import re
import yaml
from verified_versions import NOTES
from pl_releases import EVIDENCE
from cirq_releases import CHANGES
from additional_releases import FIXES, DATA
from release_catalog import STUDY, pd, np


def read(name, stage, archive=False):
    suffix = '.csv.gz' if archive else '.csv'
    return pd.read_csv(STUDY/(name+'_'+stage+suffix),float_precision='round_trip',
                       keep_default_na=False,na_values=[''])


def screen():
    tokens = {**NOTES, **{fix:row[2] for fix,row in FIXES.items()}}
    expr = re.compile(r'\b(?:global|relative)[\s_-]+phases?\b', re.I)
    notes, links = [], {}
    with ZipFile(DATA/'regression'/'qiskit_notes.zip') as archive:
        revision = archive.comment.decode()
        for name in archive.namelist():
            if not name.endswith(('.yaml','.yml')):
                continue
            contents = yaml.safe_load(archive.read(name)) or {}
            fixes = contents.get('fixes',[]) or []
            if isinstance(fixes,str):
                fixes = [fixes]
            match = sum(bool(expr.search(str(item))) for item in fixes)
            path = name.split('/',1)[1]
            address = f'https://github.com/Qiskit/qiskit/blob/{revision}/{path}'
            selected = [key for key,token in tokens.items() if token in name]
            for fix in selected:
                assert fix not in links and fixes
                links[fix] = address
            notes.append(dict(file=path,has_fixes=bool(fixes),matches=match,
                              selected=','.join(selected),address=address))
    assert links.keys()==tokens.keys()
    for fix, pulls in EVIDENCE.items():
        links[fix] = ' '.join('https://github.com/PennyLaneAI/pennylane/pull/'+n
                             for n in re.findall(r'\d+',pulls))
    for fix,(pr,_,_) in CHANGES.items():
        if fix!='reversed_wires':
            links[fix] = 'https://github.com/quantumlib/Cirq/pull/'+pr[1:]
    return pd.DataFrame(notes), links


def reconcile(stage):
    client, impact, added = [read(name,stage) for name in ['client','impact','additional_client']]
    client['state'] = [2**w if s=='plus' else int(s) for w,s in zip(client.width,client.input)]
    keys = ['panel','package','fix','value','precision','state']
    native = impact[impact.panel!='additional'].set_index(keys).sort_index()
    exact = client.set_index(keys).sort_index()
    assert exact.index.is_unique and exact.index.equals(native.index)
    assert exact.residual.max()<1e-9
    for field in ['equiv','visible','unique','mode_change','distance']:
        np.testing.assert_allclose(exact[field],native[field],atol=1e-10,rtol=0)
    assert (exact.operator_change==native.changed).all()
    assert (exact.mode_change==(exact.unique & (exact.old_mode!=exact.reference_mode))).all()
    assert (impact.loc[impact.equiv,'transport_error']<1e-9).all()
    primary = impact[impact.precision==3].copy()
    extra = primary[primary.panel=='additional'].groupby(['fix','value'])
    compare = added.set_index(['fix','value']).sort_index()
    assert (compare.corrected<1e-9).all()
    assert extra.size().index.equals(compare.index)
    np.testing.assert_allclose(compare.max_tv,extra.distance.max(),atol=1e-10,rtol=0)
    assert (extra.mode_change.any()==compare.mode_change).all()
    assert (extra.changed.any()==(compare.error>1e-9)).all()
    versions = pd.concat([client[['fix','version','reference']],
                 added.rename(columns={'wrong':'version'})[['fix','version','reference']]]).drop_duplicates()
    assert len(versions)==versions.fix.nunique()==19
    notes, links = screen()
    assert set(links)==set(versions.fix)
    primary['scalar'] = primary.changed & primary.equiv
    summary = []
    for (panel,package,fix), group in primary.groupby(['panel','package','fix']):
        scalar = group[group.scalar]
        probes = scalar.drop_duplicates('value')
        assert (probes.doctor_tv<1e-9).all()
        summary.append(dict(panel=panel,package=package,fix=fix,pairs=group.value.nunique(),
              changed_pairs=group.loc[group.changed,'value'].nunique(),inputs=len(group),
              visible=group.visible.sum(),unique=group.unique.sum(),flips=group.mode_change.sum(),
              scalar_pairs=len(probes),scalar_inputs=len(scalar),scalar_visible=scalar.visible.sum(),
              scalar_unique=scalar.unique.sum(),scalar_flips=scalar.mode_change.sum(),
              standalone=probes.doctor.sum(),controlled=probes.controlled.sum(),
              controlled_visible=(probes.controlled_tv>1e-9).sum(),
              nearest_miss=scalar.nearest_miss.sum(),linear_miss=scalar.linear_miss.sum(),
              transport_miss=scalar.transport_miss.sum(),source=links[fix]))
    evidence = pd.DataFrame(summary).merge(versions,on='fix',validate='many_to_one')
    print('Notes',len(notes),notes.has_fixes.sum(),(notes.matches>0).sum(),notes.matches.sum())
    return notes,evidence
