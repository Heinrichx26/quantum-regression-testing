"""Shared compilation and independent identity audit for parameter-pair experiments."""
from simulate import hardware, split, ideal, normalize, transpile, np
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import CollectLinearFunctions, HighLevelSynthesis


def map_template(template, device):
    chip, _, _ = hardware(device)
    reduced = PassManager([CollectLinearFunctions(), HighLevelSynthesis()]).run(template)
    def cost(qc):
        return sum(-np.log1p(-chip.target[x.operation.name][tuple(qc.find_bit(q).index for q in x.qubits)].error)
                   for x in qc if x.operation.name in ('measure','cx','sx','x'))
    candidates = [transpile(qc, backend=chip, optimization_level=2,
                            seed_transpiler=19764, num_processes=1) for qc in (template, reduced)]
    mapped = min(candidates, key=cost)
    assert list(mapped.parameters) == list(template.parameters)
    return mapped


def evaluate(mapped, points, device):
    _, noise, simulator = hardware(device)
    body, wires = split(mapped)
    readout = np.eye(1)
    for wire in wires:
        readout = np.kron(noise._local_readout_errors[wire,].probabilities, readout)
    body.save_probabilities(wires)
    batch = [body.assign_parameters(point) for point in points]
    job = simulator.run(batch, shots=1, seed_simulator=19764).result()
    return normalize([np.asarray(job.data(i)['probabilities']) @ readout for i in range(len(batch))])


def execute_path(path, truth, device='jakarta'):
    if len(path.start) == 0:
        output = ideal(path.template)
        np.testing.assert_allclose(truth, [output,output], atol=1e-9, rtol=0)
        return None, None, dict(scale=0., settings=0, residual=0., cx=0, operations=0)
    scale, weights, pairs = path.settings()
    mapped = map_template(path.template, device)
    points = np.vstack([path.start, path.stop, pairs.reshape(-1, len(path.start))])
    compiled = np.stack([ideal(mapped.assign_parameters(x)) for x in points[:2]])
    np.testing.assert_allclose(truth, compiled, atol=1e-9, rtol=0)
    clean = np.stack([ideal(path.template.assign_parameters(x)) for x in points])
    np.testing.assert_allclose(truth, clean[:2], atol=1e-9, rtol=0)
    observed = evaluate(mapped, points, device)
    tables = np.stack([clean, observed])
    direct = tables[:, :2]
    joint = np.einsum('s,bsik->bik', weights, tables[:, 2:].reshape(2,len(weights),2,-1))
    residual = abs(direct[:,1] - direct[:,0] - scale*(joint[:,1]-joint[:,0])).max()
    assert residual < 1e-8
    operations = sum(n for k,n in mapped.count_ops().items() if k not in ('barrier','measure'))
    return direct[1], joint[1], dict(scale=scale, settings=len(weights)*2, residual=residual,
                                    cx=mapped.count_ops().get('cx',0), operations=operations)
