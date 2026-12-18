"""Choose interventions from bound circuits without consulting any output probabilities."""
from dataclasses import dataclass
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
import numpy as np
from detect_edit import detect
from multi_edit import plan
from local_phase import local_phase


@dataclass
class Design:
    route: str
    scale: float
    settings: list[tuple[float, QuantumCircuit, QuantumCircuit]]


def terminal(qc):
    measured = False
    for item in qc:
        if item.operation.name == 'measure':
            measured = True
        elif item.operation.name == 'barrier':
            continue
        elif measured or item.clbits or item.operation.name == 'reset':
            return False
    return measured


def choose(left, right):
    direct = Design('direct', 1., [(1., left, right)])
    if not all(terminal(qc) for qc in (left, right)):
        return direct
    intervention = detect(left, right)
    route = 'rotation'
    if intervention is None:
        path = plan(left, right)
        if path is not None:
            scale, weights, pairs = path.settings()
            if not 0 < scale < 1:
                return direct
            settings = [(w, path.template.assign_parameters(a), path.template.assign_parameters(b))
                        for w, (a, b) in zip(weights, pairs, strict=True) if w > 0]
            return Design('joint', scale, settings)
        try:
            intervention = local_phase(left, right)
        except QiskitError:
            return direct
        route = 'local_phase'
    if intervention is None:
        return direct
    scale, pairs = intervention.settings()
    if not 0 < scale < 1:
        return direct
    assert np.isclose(sum(w for w, _, _ in pairs), 1.)
    template = intervention.circuit
    settings = [(w, template.assign_parameters([a]), template.assign_parameters([b]))
                for w, a, b in pairs if w > 0]
    return Design(route, scale, settings)
