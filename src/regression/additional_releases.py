"""Replication on additional named, publicly documented changes with independent matrix targets."""
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
import subprocess
import sys
import json
from release_catalog import CATALOG, STUDY, WORKERS, freeze, write_json, np, pd, Path, ProcessPoolExecutor
from placement_study import TRANSFER, DEVICES, placed, simulate, patch
from release_contexts import complex_matrix, matrix_context
from release_factorial import distribution
from release_catalog import signature
from phase_guard import upper_bound, TOLERANCE
from release_budget import compare
from downstream_qpe import downstream
from inputs import DATA, sha256

ADDED=CATALOG/'additional'
FIXES={'empty_gate':('0.23.3','0.24.2','fix-unroll-custom-definitions-empty-definition'),
       'copy':('0.45.0','1.3.1','fix-blueprintcircuit-phase'),
       'x_rotation':('1.3.1','current','fix-commcanc-phase'),
       'unroll':('1.3.1','current','fix-unroll-forloops-global-phase'),
       'template':('current','2.6.2','fix-template-optimization-global-phase')}


def export(job):
    version,requests=job
    callback=Path(__file__).with_name('extra_callbacks.py')
    proc=subprocess.run([sys.executable,str(callback),version],input=json.dumps(requests),
                        capture_output=True,text=True)
    if proc.returncode:
        raise ValueError(proc.stderr)
    raw=json.loads(proc.stdout)
    assert all(r['version']==('2.4.2' if version=='current' else version) for r in raw)
    return raw


def collect(stage):
    small=stage=='smoke'
    jobs={}
    for fix,(before,after,_) in FIXES.items():
        witness={'unroll':np.pi/7,'template':np.pi/4}.get(fix,.3)
        values=[witness] if small else [0.,.017,.083,.235,witness,.79,1.07,1.49,2.51]
        for version in (before,after):
            jobs.setdefault(version,[]).extend((fix,x) for x in values)
    with ThreadPoolExecutor(4) as pool:
        rows=dict(zip(jobs,pool.map(export,jobs.items()),strict=True))
    write_json(ADDED/f'matrices_{stage}.json',rows)
    table={(v,row['fix'],row['value']):row for v,batch in rows.items() for row in batch}
    client=[]
    released={}
    with ZipFile(DATA/'regression'/'qiskit_notes.zip') as z:
        for fix,(before,after,token) in FIXES.items():
            note,=[f for f in z.namelist() if token in f]
            assert b'fixes:' in z.read(note)
            released[fix]=[]
            for name,x in jobs[before]:
                if name!=fix:
                    continue
                old,new=[table[v,fix,x] for v in (before,after)]
                np.testing.assert_allclose(old['expected'],new['expected'],atol=1e-10,rtol=0)
                assert new['error']<1e-9
                pair=[complex_matrix(r['actual']) for r in (new,old)]
                scalar=np.trace(pair[0].conj().T@pair[1])/len(pair[0])
                assert abs(pair[1]-scalar*pair[0]).max()<1e-9
                released[fix].append((x,pair))
                a,b=[downstream(mat,3)[0] for mat in pair]
                tv=abs(a-b).sum(1)/2
                gap=np.minimum(*[np.diff(np.sort(prob,axis=1)[:,-2:]).ravel() for prob in (a,b)])
                client.append(dict(note=note,fix=fix,value=x,wrong=old['version'],reference=new['version'],
                   error=old['error'],corrected=new['error'],max_tv=tv.max(),visible=(tv>1e-9).any(),
                   mode_change=((gap>1e-9)&(a.argmax(1)!=b.argmax(1))).any()))
    report=pd.DataFrame(client)
    print(report.groupby('fix')[['visible','mode_change']].sum(),flush=True)
    report.to_csv(STUDY/f'additional_client_{stage}.csv',index=False)
    return released


def panel(job):
    device,fix,rows,stage,variant=job
    key=dict(device=device,package='Qiskit',fix=fix,panel=variant+'_'+stage)
    entries=[]
    with patch.dict(simulate.DEVICES,TRANSFER):
        for x,pair in rows:
            if variant=='echo':
                # Apply the same inverse on the controlled path after each call.
                # Fuse the adjacent small unitary blocks before common-layout synthesis.
                inverse=pair[0].conj().T
                pair=[inverse@u for u in pair]
            for controlled in [False,True]:
                for basis in 'XYZ':
                    left,right=[matrix_context(u,controlled,basis) for u in pair]
                    plans={} if upper_bound(left,right)<=TOLERANCE else placed(left,right,device)[0]
                    delta=simulate.ideal(right)-simulate.ideal(left)
                    tv=float(abs(delta).sum()/2)
                    assert tv<1e-9 or (plans and controlled and basis!='Z')
                    meta=dict(value=x,flag=controlled,basis=basis,tv=tv,changed=tv>1e-9)
                    choices={}
                    for method,case in plans.items():
                        a,b=map(simulate.ideal,case.arms)
                        assert abs(delta-case.scale*(b-a)).max()<1e-8
                        choices[method]=dict(arms=list(map(signature,case.arms)),cost=(case.cost*2).tolist(),
                               pair=distribution(case.arms,device).tolist(),signal=case.signal.tolist())
                    if choices:
                        assert all(c['cost']==choices['direct']['cost'] for c in choices.values())
                    entries.append(dict(meta=meta,choices=choices))
    data=dict(key=key,entries=entries)
    write_json(ADDED/f'{variant}_{stage}_{fix}_{device}.json',data)
    repeats=32 if stage=='smoke' else 256
    return pd.concat([compare(data,m,policy,32,repeats,mode)[0] for m in ('direct','plain','reflected')
                      for mode in ('released','rerun') for policy in ['fixed','adaptive']],ignore_index=True)


def run(stage):
    ADDED.mkdir(exist_ok=True)
    smoke=stage=='smoke'
    devices=['lagos'] if smoke else [*DEVICES,*TRANSFER]
    if not smoke:
        freeze('additional',dict(fixes=FIXES,primary=32,repeats=256,devices=devices,
            criteria='Selected global-phase notes with reproducible unitary callback and ordinary pass output. '
            'Includes preliminary witness inputs. Retain untriggered values. No parameter or policy changes.'),
            [Path(__file__),Path(__file__).with_name('extra_callbacks.py'),CATALOG/'placement_protocol.json',
             CATALOG/'client_protocol.json',DATA/'regression'/'qiskit_notes.zip'])
    bank=collect(stage)
    jobs=[(d,f,r,stage,variant) for f,r in bank.items() for d in devices for variant in ['native','echo']]
    with ProcessPoolExecutor(min(WORKERS,len(jobs))) as pool:
        log=pd.concat(pool.map(panel,jobs),ignore_index=True)
    log.to_csv(STUDY/f'additional_runs_{stage}.csv.gz',index=False)
    print(log.query('mode=="released"').groupby(['panel','branch','policy'])[
          ['exact','any_hit','shots','changed']].mean().round(4))


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
