"""Compare interventions using identical compiler, stopping rules and shot limits."""
import json
from angle_sim import FOLDER, DEVICES, generate, np, sha256
from paired import streams, monitor, CAPS
from inputs import seeds


def events(stage, name):
    with np.load(FOLDER/f'{stage}_{name}.npz') as data:
        for index, row in enumerate(json.loads(str(data['meta']))):
            prefix = f'{index}_'
            matrices = {key[len(prefix):]:data[key] for key in data.files if key.startswith(prefix)}
            yield row, matrices


def conditions(mode):
    yield 'switch',[(d,d) for d in DEVICES]
    if mode in ('probe','direct'):
        for d in DEVICES:
            yield d, [(d,d)]
        yield 'stale', [(DEVICES[0],d) for d in DEVICES]


def trials(stage,name,repeats):
    for meta, data in events(stage,name):
        count = meta['tested']
        for mode in ('direct','probe','one_side','derivative','single_shift','sham'):
            if mode=='single_shift' and meta['degree']==1:
                continue
            for setting,schedule in conditions(mode):
                if count:
                    seed = ('angle',name,meta['site'],meta['edit'],mode,setting)
                    if mode=='sham':
                        pairs = {d:data['probe_'+d][[0,0]] for d in DEVICES}
                    else:
                        pairs = {d:data[mode+'_'+d] for d in DEVICES}
                    draws=streams(pairs,np.arange(count),seeds('draw',*seed),repeats,schedule)
                    results=monitor(draws,seeds('match',*seed),repeats,count)
                else:
                    results=((m,n,False,0) for m in ('bet','spend','pooled','pearson','combined') for n in CAPS)
                for method,cap,alarm,when in results:
                    if setting!='switch' and method!='bet':
                        continue
                    shots = float(np.mean(when)*2*count)
                    yield dict(**meta,mode=mode,setting=setting,method=method,cap=cap,repeats=repeats,
                               alarm=float(np.mean(alarm)),shots=shots,fraction=shots/(2*cap*meta['inputs']))


def process(job):
    stage,name,repeats=job
    manifest = generate((stage,name))
    return manifest,list(trials(stage,name,repeats))
