"""Verify probe identities on independent ideal and calibrated noisy outputs."""
from simulate import circuits_on_chip, hardware, ideal, split, normalize, np, OUT, DATA
from angle_cases import ANGLE, templates
from spectral import interventions, integrate
from specialize import specialize
from pathlib import Path
import json
from hashlib import sha256

DEVICES = ('jakarta','nairobi','lagos')
FOLDER = DATA/'regression'/'angles'


def bind(circuit,value):
    if not circuit.num_parameters:
        return circuit
    return circuit.assign_parameters({ANGLE:float(value)})


def noisy(compiled, angles, device):
    _, noise, simulator = hardware(device)
    bodies, responses = [], []
    for qc in compiled:
        body, wires = split(qc)
        body.save_probabilities(wires)
        bodies.append(body)
        readout = np.eye(1)
        for wire in wires:
            err = noise._local_readout_errors.get((wire,))
            readout = np.kron(np.eye(2) if err is None else err.probabilities,readout)
        responses.append(readout)
    ready = [bind(qc,a) for a in angles for qc in bodies]
    result = simulator.run(ready,shots=1,seed_simulator=19764).result()
    values = normalize([np.asarray(result.data(i)['probabilities']) @ responses[i%len(compiled)]
                        for i in range(len(ready))])
    return dict(zip(angles,values.reshape(len(angles),len(compiled),-1)))


def compare(table, pairs, scale):
    outputs = {mode:integrate(table,terms) for mode,terms in pairs.items()}
    direct = outputs['direct']
    probe = outputs['probe']
    gap = abs(direct[1]-direct[0]-scale*(probe[1]-probe[0])).max()
    if gap>1e-8:
        raise ValueError(f'spectral residual {gap}')
    return outputs, float(gap)


def max_tv(pair):
    return float(abs(pair[1]-pair[0]).sum(axis=-1).max()/2)


def simulate_site(name, template):
    settings = {k:interventions(a,b,template.degree) for k,(a,b) in template.edits.items()}
    angles = sorted({x for _,pairs in settings.values() for terms in pairs.values() for _,a,b in terms for x in (a,b)})
    raw = template.programs
    truth = {a:normalize([ideal(bind(qc,a)) for qc in raw]) for a in angles}
    simplified = [specialize(qc) for qc in raw]
    active = [i for i,qc in enumerate(simplified) if qc.num_parameters]
    # Keep only inputs with a parameter remaining after static specialization.
    reduced = [simplified[i] for i in active]
    for a in angles:
        if abs(normalize([ideal(bind(qc,a)) for qc in simplified])-truth[a]).max()>1e-8:
            raise ValueError('specialization')
    hw = [hardware(d)[0] for d in DEVICES]
    assert all(set(d.coupling_map.get_edges())==set(hw[0].coupling_map.get_edges()) for d in hw)
    mapped = circuits_on_chip(reduced,hw[0]) if active else []
    tables = {d:noisy(mapped,angles,d) for d in DEVICES} if active else {}
    if active:
        for a in angles:
            if abs(normalize([ideal(bind(qc,a)) for qc in mapped])-truth[a][active]).max()>1e-8:
                raise ValueError('compiler changed noiseless outputs')
    for edit,(scale,pairs) in settings.items():
        actual, gap = compare(truth,pairs,scale)
        effect = max_tv(actual['direct'])
        if not active and effect>1e-8:
            raise ValueError('invalid elimination')
        matrices = {}
        residual = 0.
        for device,table in tables.items():
            outputs, err = compare(table,pairs,scale)
            residual = max(residual,err)
            for key,value in outputs.items():
                matrices[key+'_'+device] = value
        meta = dict(source=template.source,program=name,site=template.site,edit=edit,degree=template.degree,
                    start=template.edits[edit][0],stop=template.edits[edit][1],scale=scale,
                    bindings=len(pairs['probe'])*2,inputs=len(raw),tested=len(active),tv=effect,
                    label='changed' if effect>1e-8 else 'same_output',ideal_gap=gap,noisy_gap=residual,
                    cx=sum(qc.count_ops().get('cx',0) for qc in mapped),
                    **{k+'_tv':max_tv(v) for k,v in actual.items()})
        yield meta, matrices


def generate(task):
    stage,name=task
    payload, rows = {}, []
    for template in templates(name):
        for meta, matrices in simulate_site(name,template):
            payload.update({f'{len(rows)}_{k}':v for k,v in matrices.items()})
            rows.append(meta)
    path=FOLDER/f'{stage}_{name}.npz'
    with path.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f,meta=json.dumps(rows),**payload)
    path.with_suffix('.part').replace(path)
    return dict(program=name,edits=len(rows),changed=sum(r['label']=='changed' for r in rows),
                tested=sum(r['tested']>0 for r in rows),sha256=sha256(path.read_bytes()).hexdigest(),
                error=max((max(r['ideal_gap'],r['noisy_gap']) for r in rows),default=0.))
