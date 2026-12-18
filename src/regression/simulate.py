"""Generate exact reference and noisy circuit distributions for subsequent shot experiments."""
import os
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[variable] = '1'
import sys
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import json
from hashlib import sha256
from inputs import DATA, OUT, BUGS, suite, np, Path
from fetch import NUMBERS
from specialize import specialize
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'oracle' / 'vendor'))
from qiskit import transpile
from qiskit.quantum_info import Statevector, DensityMatrix
from qiskit_ibm_runtime.fake_provider import FakeLagosV2, FakeNairobiV2, FakeJakartaV2, FakeGuadalupeV2
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

DEVICES = {'jakarta': FakeJakartaV2, 'nairobi': FakeNairobiV2, 'lagos': FakeLagosV2, 'guadalupe': FakeGuadalupeV2}


@lru_cache(None)
def hardware(name):
    backend = DEVICES[name]()
    noise = NoiseModel.from_backend(backend)
    simulator = AerSimulator(method='density_matrix', noise_model=noise, max_parallel_threads=1)
    return backend, noise, simulator


def split(circuit):
    wires = [None] * circuit.num_clbits
    for op in circuit:
        if op.operation.name == 'measure':
            wires[circuit.find_bit(op.clbits[0]).index] = circuit.find_bit(op.qubits[0]).index
    clean = circuit.remove_final_measurements(inplace=False)
    if None in wires or clean.count_ops().get('measure') or len(set(wires)) != len(wires):
        raise ValueError('requires one terminal measurement per output bit')
    return clean, wires


def ideal(circuit):
    clean, wires = split(circuit)
    simulator = DensityMatrix if 'reset' in clean.count_ops() else Statevector
    return simulator.from_instruction(clean).probabilities(qargs=wires)


def normalize(x):
    x = np.asarray(x)
    if x.min() < -1e-9 or np.max(abs(x.sum(axis=-1)-1)) > 1e-7:
        raise ArithmeticError('invalid distribution')
    x = x.clip(0, 1)
    return x / x.sum(axis=-1, keepdims=True)


def circuits_on_chip(circuits, backend):
    n = min(8, backend.num_qubits)
    edges = [list(edge) for edge in backend.coupling_map if max(edge) < n]
    # Each backend has the same fixed placement policy for both versions.
    return transpile(circuits, basis_gates=['rz','sx','x','cx','reset','id'], coupling_map=edges,
                     seed_transpiler=19764, initial_layout=list(range(circuits[0].num_qubits)),
                     optimization_level=1, num_processes=1)


def execute(circuits, device, check):
    backend, noise, simulator = hardware(device)
    mapped = circuits_on_chip(circuits, backend)
    ready, response = [], []
    for circuit in mapped:
        body, wires = split(circuit)
        body.save_probabilities(wires)
        ready.append(body)
        readout = np.eye(1)
        for wire in wires:
            err = noise._local_readout_errors.get((wire,))
            readout = np.kron(np.eye(2) if err is None else err.probabilities, readout)
        response.append(readout)
    results = simulator.run(ready, shots=1, seed_simulator=21).result()
    p = normalize([np.asarray(results.data(i)['probabilities']) @ r for i, r in enumerate(response)])
    audit = 0.0
    if check:
        # Independently execute the transpiled circuit including final measurements.
        counts = simulator.run(mapped[0], shots=65536, seed_simulator=88).result().get_counts()
        sampled = np.zeros(p.shape[1])
        for word, count in counts.items():
            sampled[int(word.replace(' ', ''), 2)] = count/65536
        audit = float(abs(sampled-p[0]).max())
        if audit > .014:
            raise ValueError((audit, counts, p[0]))
    return p, [qc.count_ops().get('cx', 0) for qc in mapped], audit


def panel(stage):
    if stage == 'check':
        return ['pea_n5', 'sat_n7','vqe_uccsd_n4','P101']
    if stage == 'smoke':
        return ['deutsch_n2', 'qaoa_n3', 'se9', 'grover'] + ['P'+str(i) for i in NUMBERS[:3]]
    if stage == 'holdout':
        extra = sorted(f.stem for f in (DATA/'regression').glob('*_n*.qasm')
                       if f.stem not in ('ipea_n2', 'shor_n5', 'qec_sm_n5', 'inverseqft_n4'))
        return ['P'+str(i) for i in NUMBERS[103:]] + extra
    return sorted(p.stem for p in (DATA/'qasmbench').glob('*.qasm')) + list(BUGS) + ['P'+str(i) for i in NUMBERS[3:103]]


def generate(task):
    stage, name = task
    source, variants = suite(name)
    path = DATA / 'regression' / f'{stage}_{name}.npz'
    circuits = [qc for cases in variants.values() for qc in cases]
    devices = ['guadalupe'] if circuits[0].num_qubits == 8 else list(DEVICES)[:3]
    shape = (len(variants), len(variants['base']), -1)
    truth = normalize([ideal(qc) for qc in circuits]).reshape(shape)
    records = dict(source=source, variants=list(variants), ideal=truth, devices=devices)
    normalized = [specialize(qc) for qc in circuits]
    delta = float(abs(normalize([ideal(qc) for qc in normalized]).reshape(shape)-truth).max())
    if delta > 1e-8:
        raise ValueError((name, 'specialization changed output', delta))
    active = [[qc != ref for qc, ref in zip(normalized[i:i+shape[1]], normalized[:shape[1]])]
              for i in range(0, len(normalized), shape[1])]
    records['active'] = np.asarray(active)
    if (abs(truth-truth[0]).sum(-1)[~records['active']] > 1e-8).any():
        raise AssertionError('missed a visible change')
    audit = []
    for device in devices:
        probs, costs, error = execute(circuits, device, stage in ('check', 'smoke'))
        records[device] = probs.reshape(shape)
        records[device+'_cx'] = np.array(costs).reshape(shape[:2])
        sp, sc, other = execute(normalized, device, stage == 'smoke')
        records['spec_'+device] = sp.reshape(shape)
        records['spec_'+device+'_cx'] = np.array(sc).reshape(shape[:2])
        audit.extend([error,other])
    with path.with_suffix('.partial').open('wb') as f:
        np.savez_compressed(f, **records)
    path.with_suffix('.partial').replace(path)
    tv = np.max(np.abs(truth[1:]-truth[0]).sum(axis=-1)/2, axis=1)
    return dict(program=name, source=source, circuits=len(circuits), distinct=int((tv>1e-8).sum()),
                versions=len(tv), max_tv=float(tv.max()), error=delta, active=int(np.sum(active)), audit=max(audit), sha256=sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    start = perf_counter()
    stage = sys.argv[1]
    names = panel(stage)
    with ProcessPoolExecutor(max_workers=min(8, max(1,(os.cpu_count() or 2)//3),len(names))) as workers:
        rows = []
        for row in workers.map(generate, [(stage,k) for k in names]):
            rows.append(row)
            if stage == 'smoke' or len(rows)%20 == 0:
                print(len(rows), row, round(perf_counter()-start, 2), flush=True)
    (OUT / f'{stage}_manifest.json').write_text(json.dumps(rows,indent=2))
    print(len(rows),sum(r['circuits'] for r in rows),round(perf_counter()-start, 2))
