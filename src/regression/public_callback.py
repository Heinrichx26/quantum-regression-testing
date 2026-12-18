"""Pass a release's native circuit directly to its own phase estimation API."""
from export_release import extra, version, qiskit, np, sys, json
from extra_callbacks import exercise
from qiskit.circuit import library
from qiskit.quantum_info import Statevector


def invoke(fix,value,added):
    circuit = exercise(fix,value)[1] if added else extra(fix,value)
    build = getattr(library,'phase_estimation',None)
    if not callable(build):
        build = library.PhaseEstimation
    client = build(3,circuit)
    size = 2**circuit.num_qubits
    states = np.vstack((np.eye(size),np.ones(size)/np.sqrt(size)))
    outputs = []
    for item in states:
        state = Statevector(np.kron(item,np.eye(8)[0])).evolve(client)
        probabilities = (abs(state.data.reshape(size,8))**2).sum(0)
        outputs.append([float(probabilities[int(format(i,'03b')[::-1],2)]) for i in range(8)])
    return dict(version=qiskit.__version__,fix=fix,value=value,interface=build.__name__,
                phase=float(circuit.global_phase),histograms=outputs)


if __name__=='__main__':
    assert version=='current' or qiskit.__version__==version
    print(json.dumps([invoke(*job) for job in json.load(sys.stdin)]))
