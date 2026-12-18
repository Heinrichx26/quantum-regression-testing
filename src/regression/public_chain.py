"""Compare native Qiskit end-to-end calls to the pinned common client and exact reference."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import subprocess
from release_catalog import STUDY, CATALOG, write_json, freeze, Path, sys, json, np, pd
from impact_study import corpus
from additional_releases import FIXES
from release_pairs import CASES


def run_sdk(job):
    version,requests = job
    callback = Path(__file__).with_name('public_callback.py')
    result = subprocess.run([sys.executable,str(callback),version],input=json.dumps(requests),
                            capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError((version,result.stderr[-1600:]))
    rows = json.loads(result.stdout)
    assert len(rows)==len(requests)
    assert all(r['version']==('2.4.2' if version=='current' else version) for r in rows)
    return rows


def exact(matrix):
    d = len(matrix)
    basis = np.column_stack((np.eye(d),np.ones(d)/np.sqrt(d)))
    path = [basis]
    for _ in range(7):
        path.append(matrix@path[-1])
    return (abs(np.fft.fft(path,axis=0)/8)**2).sum(1).T


def run(stage):
    smoke = stage=='smoke'
    if not smoke:
        freeze('public_chain',dict(precision=3,source='All Qiskit native-circuit exports. Each version '
               'uses its public phase estimation API. Compare exact distributions independently.'),
               [Path(__file__).with_name(name+'.py') for name in ['public_chain','public_callback',
                 'export_release','versions','extra_callbacks']]+[CATALOG/'impact_replay_protocol.json'])
    jobs = defaultdict(list)
    entries = []
    for panel,package,fix,value,pair in corpus(smoke):
        if package!='Qiskit':
            continue
        before,after = FIXES[fix][:2] if fix in FIXES else CASES[fix]
        for version in (before,after):
            jobs[version].append((fix,value,fix in FIXES))
        entries.append((panel,fix,value,before,after,pair))
    with ThreadPoolExecutor(3) as pool:
        rows = dict(zip(jobs,pool.map(run_sdk,jobs.items()),strict=True))
    write_json(CATALOG/f'public_chain_{stage}.json',rows)
    look = {(v,r['fix'],r['value']):r for v,batch in rows.items() for r in batch}
    records = []
    for panel,fix,value,old,new,pair in entries:
        left,right = [look[v,fix,value] for v in (new,old)]
        a,b = [np.array(row['histograms']) for row in (left,right)]
        for table in [a,b]:
            np.testing.assert_allclose(table.sum(1),1.,atol=1e-9,rtol=0)
        err = np.maximum(abs(a-exact(pair[0])).sum(1),abs(b-exact(pair[1])).sum(1))/2
        dist = abs(a-b).sum(1)/2
        gap = np.minimum(*[np.diff(np.sort(t,axis=1)[:,-2:]).ravel() for t in (a,b)])
        for i in range(len(a)):
            records.append(dict(panel=panel,fix=fix,value=value,state=i,old=right['version'],new=left['version'],
               old_phase=right['phase'],new_phase=left['phase'],old_output=b[i].argmax(),new_output=a[i].argmax(),
               unique=gap[i]>1e-9,flip=gap[i]>1e-9 and a[i].argmax()!=b[i].argmax(),
               distance=dist[i],visible=dist[i]>1e-9,error=err[i]))
    table = pd.DataFrame(records)
    print(table.groupby('fix').agg(n=('state','size'),visible=('visible','sum'),unique=('unique','sum'),
            flip=('flip','sum'),error=('error','max')).to_string())
    table.to_csv(STUDY/f'public_chain_{stage}.csv',index=False)


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    run(sys.argv[1])
