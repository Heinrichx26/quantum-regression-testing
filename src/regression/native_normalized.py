"""Verify physical and compact output distributions on the same probability scale."""
from native_replay import simulator, unfused, sys, Path, CATALOG, freeze, native_study
from native_client import place, split, QuantumCircuit, probabilities, normalize, np


def validated(circuit, device, angles, rho=None):
    if rho is not None:
        return probabilities(circuit,device,angles,rho)
    mapping, readout, compact = place(circuit,device)
    body, wires = split(circuit)
    boundary = next(i for i,item in enumerate(body) if item.operation.name=='barrier')
    prefix = body.copy_empty_like()
    prefix.data = body.data[:boundary]
    prefix.save_density_matrix()
    state = compact.run(prefix,shots=1,seed_simulator=19764).result().data(0)['density_matrix']
    suffix = body.copy_empty_like()
    suffix.data = body.data[boundary+1:]
    jobs = []
    for angle in angles:
        job = QuantumCircuit(body.num_qubits)
        job.set_density_matrix(state)
        job.compose(suffix.assign_parameters([angle]),inplace=True)
        job.save_probabilities(wires)
        jobs.append(job)
    result = compact.run(jobs,shots=1,seed_simulator=19764).result()
    raw = np.stack([result.data(i)['probabilities']@readout for i in range(len(jobs))])
    native = normalize(raw)
    chip, _, engine = unfused(device)
    ideal_jobs = []
    for i in [0,len(angles)//2,len(angles)-1]:
        test = body.assign_parameters([angles[i]])
        reference = QuantumCircuit(chip.num_qubits)
        reference.compose(test,qubits=list(mapping),inplace=True)
        reference.save_probabilities([mapping[q] for q in wires])
        physical = engine.run(reference,shots=1,seed_simulator=19764).result().data(0)['probabilities']@readout
        np.testing.assert_allclose(physical,raw[i],atol=1e-9,rtol=0)
        np.testing.assert_allclose(normalize(physical),native[i],atol=1e-9,rtol=0)
        test.save_probabilities(wires)
        ideal_jobs.append(test)
    noiseless = simulator(method='density_matrix',max_parallel_threads=1)
    exact = noiseless.run(ideal_jobs,shots=1,seed_simulator=19764).result()
    return native,np.array([exact.data(i)['probabilities'] for i in range(3)]),mapping


native_study.probabilities = validated


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    if sys.argv[1]=='full':
        freeze('native_normalized',dict(reason='On Oslo the physical and compact raw probabilities agreed '
               'to 1e-15 but the raw sum was 0.9999999971. Compare raw to raw and normalized to '
               'normalized at three phases with the original tolerance.'),
               [Path(__file__),CATALOG/'native_replay_protocol.json'])
    native_study.run(sys.argv[1])
