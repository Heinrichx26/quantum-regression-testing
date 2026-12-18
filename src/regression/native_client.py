"""Compile once and bind phase offsets under a common device calibration."""
from itertools import permutations
from collections import Counter
from simulate import hardware, split, normalize, transpile, AerSimulator, NoiseModel, np
from phase_measurement import QFTGate, QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector


def operation(record):
    step = QuantumCircuit(record['width'])
    for gate, wires, params in record['gates']:
        getattr(step,gate)(*params,*wires)
    return step


def reference_state(record, initial):
    step = operation(record)
    state = QuantumCircuit(record['width'])
    if initial=='alternating':
        state.x(list(range(0,record['width'],2)))
    trajectory = [Statevector(state)]
    for _ in range(7):
        trajectory.append(trajectory[-1].evolve(step))
    vectors = np.stack([state.data for state in trajectory])
    return vectors @ vectors.conj().T / 8


def place(circuit, device):
    chip, noise, _ = hardware(device)
    paths = Counter(tuple(circuit.find_bit(q).index for q in i.qubits)
                    for i in circuit if i.operation.name=='cx')
    _, wires = split(circuit)
    cx = chip.target['cx']
    def cost(order):
        gate = sum(count*np.log1p(-cx[order[i],order[j]].error) for (i,j),count in paths.items())
        contrast = [1-2*chip.target['measure'][order[i],].error for i in wires]
        return gate + np.log(np.maximum(contrast, 1e-12)).sum()
    valid = (order for order in permutations(range(chip.num_qubits), circuit.num_qubits)
             if all((order[i],order[j]) in cx for i,j in paths))
    order = max(valid, key=cost)
    reverse = {physical:logical for logical,physical in enumerate(order)}
    assert all(chip.target['rz'][q,].error==0 for q in order)
    local = NoiseModel()
    for gate, records in noise._local_quantum_errors.items():
        for qubits, error in records.items():
            if all(q in reverse for q in qubits):
                local.add_quantum_error(error,gate,[reverse[q] for q in qubits])
    readout = np.eye(1)
    for i in wires:
        readout = np.kron(noise._local_readout_errors[order[i],].probabilities,readout)
    backend = AerSimulator(noise_model=local, method='density_matrix', max_parallel_threads=1)
    return order, readout, backend


def controlled_step(circuit, control, record):
    # Only the central rotation needs a control. Basis and parity gates cancel
    # on the idle branch and are uncomputed on the active branch.
    for gate, wires, (angle,) in record['gates']:
        if gate=='rx':
            circuit.crx(angle,control,3+wires[0])
            continue
        left, right = (3+q for q in wires)
        assert gate in ('rxx','ryy','rzz')
        if gate=='ryy':
            circuit.sdg([left,right])
        if gate!='rzz':
            circuit.h([left,right])
        circuit.cx(left,right)
        circuit.crz(angle,control,right)
        circuit.cx(left,right)
        if gate!='rzz':
            circuit.h([left,right])
        if gate=='ryy':
            circuit.s([left,right])


def compile_circuit(record, initial):
    width = record['width'] if record else 0
    circuit = QuantumCircuit(3+width,3)
    if record:
        if initial=='alternating':
            circuit.x(list(range(3,3+width,2)))
        circuit.h(range(3))
        for j in range(3):
            for _ in range(2**j):
                controlled_step(circuit,j,record)
    circuit.barrier()
    theta = Parameter('phase')
    for j in range(3):
        circuit.rz((2**j)*theta,j)
    circuit.barrier()
    circuit.append(QFTGate(3).inverse(),range(3))
    circuit.measure(range(3),range(3))
    count = circuit.num_qubits
    connected = [0,1,2,3,5,4,6][:count]
    edges = [[connected.index(i),connected.index(j)] for i,j in hardware('lagos')[0].coupling_map
             if i in connected and j in connected]
    return transpile(circuit, coupling_map=edges, basis_gates=['rz','sx','x','cx'],
                     initial_layout=None if record else list(range(count)),
                     seed_transpiler=19764,optimization_level=2)


def probabilities(circuit, device, angles, rho=None):
    order, readout, backend = place(circuit, device)
    body, wires = split(circuit)
    def prepare(value):
        job = QuantumCircuit(body.num_qubits)
        if rho is not None:
            job.set_density_matrix(rho)
        job.compose(body.assign_parameters([value]),inplace=True)
        job.save_probabilities(wires)
        return job
    probes = [prepare(a) for a in angles[[0,len(angles)//2,-1]]]
    original = body
    if rho is None:
        boundary = next(i for i,x in enumerate(body.data) if x.operation.name=='barrier')
        prefix = body.copy_empty_like()
        prefix.data = body.data[:boundary]
        prefix.save_density_matrix()
        rho = backend.run(prefix,shots=1,seed_simulator=19764).result().data(0)['density_matrix']
        body = original.copy_empty_like()
        body.data = original.data[boundary+1:]
    pending = [prepare(value) for value in angles]
    result = backend.run(pending, shots=1, seed_simulator=19764).result()
    native = normalize([np.asarray(result.data(i)['probabilities'])@readout for i in range(len(pending))])
    if original is not body:
        # Verify compact noise remapping with a full device simulation.
        reference = QuantumCircuit(hardware(device)[0].num_qubits)
        reference.compose(original.assign_parameters([angles[0]]),qubits=list(order),inplace=True)
        reference.save_probabilities([order[i] for i in wires])
        check = hardware(device)[2].run(reference,shots=1,seed_simulator=19764).result()
        np.testing.assert_allclose(check.data(0)['probabilities']@readout,native[0],atol=1e-9,rtol=0)
    noiseless = AerSimulator(method='density_matrix',max_parallel_threads=1)
    ideal = noiseless.run(probes,shots=1,seed_simulator=19764).result()
    return native, np.array([ideal.data(i)['probabilities'] for i in range(3)]), order
