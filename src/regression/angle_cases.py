"""Fixed mutation operators, without inspecting simulation results."""
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from qiskit.circuit import Parameter
from qiskit.circuit.library import (RXGate, RYGate, RZGate, RXXGate, RYYGate, RZZGate,
    RZXGate, U1Gate, U3Gate, UGate, PhaseGate, CPhaseGate, CU1Gate)
from inputs import DATA, seeds, qasm, qoin, qasmbench, prepared, np, QuantumCircuit
from fetch import NUMBERS, download

PANEL = random.Random(519764).sample(sorted(set(range(1000))-set(NUMBERS)), 240)
ANGLE = Parameter('sweep_angle')
FIRST = (RXGate, RYGate, RZGate, RXXGate, RYYGate, RZZGate, RZXGate,
         PhaseGate, CPhaseGate, U1Gate, CU1Gate, U3Gate, UGate)


@dataclass
class Template:
    source: str
    site: str
    programs: list
    edits: dict
    degree: int = 1


def fetch_panel():
    with ThreadPoolExecutor(6) as workers:
        files = list(workers.map(download, [f'P{n}.qasm' for n in PANEL]))
    print(len(files), 'fresh QOIN programs')


def native(name):
    number = int(name[1:])
    if number in NUMBERS:
        circuits = qoin(number)['base']
    else:
        body = qasm((DATA/'regression'/f'{name}.qasm').read_text())
        circuits = [prepared(body, format(i,'03b')) for i in range(8)]
    base = circuits[0]
    candidates = [i for i, op in enumerate(base) if isinstance(op.operation,FIRST)]
    seeds('native',name).shuffle(candidates)
    for pos in candidates[:2]:
        op = base.data[pos].operation
        original = float(op.params[0])
        templates = []
        for qc in circuits:
            trial = qc.copy()
            idx = pos + len(trial)-len(base)
            item = trial.data[idx]
            if item.operation != op:
                raise AssertionError('input prefix misaligned')
            changed = op.to_mutable()
            changed.params = [ANGLE, *op.params[1:]]
            trial.data[idx] = item.replace(operation=changed)
            templates.append(trial)
        edits = {'round':(original,round(original,1)), 'offset':(original,original+.10),
                 'sign':(original,-original)}
        yield Template('QOIN', f'{pos}_{op.name}', templates, edits)


def inserted(name):
    versions = qasmbench(name)
    for variant in versions:
        if not variant.startswith('small_'):
            continue
        templates = []
        for a,b in zip(versions['base'], versions[variant]):
            for i, item in enumerate(b):
                if item.operation != RYGate(.1):
                    continue
                trial = b.copy()
                del trial.data[i]
                if trial == a:
                    break
            else:
                raise ValueError((name,variant))
            trial = b.copy()
            trial.data[i] = item.replace(operation=RYGate(ANGLE))
            templates.append(trial)
        yield Template('QASMBench',variant.split('_')[1],templates,{'small':(0.,.1),'medium':(0.,.32)})


def stationary():
    for gate in ('rx', 'ry'):
        for copies in (1, 2, 4):
            qc = QuantumCircuit(copies,copies)
            for j in range(copies):
                getattr(qc,gate)(ANGLE,j)
            qc.measure(range(copies),range(copies))
            yield Template('Symmetry',f'{gate}_{copies}',[qc],{'symmetric':(-.32,.32),'shift':(.2,.21)},copies)


def templates(name):
    if name=='symmetry':
        return stationary()
    if name.startswith('P'):
        return native(name)
    if name.startswith('shared_'):
        from shared_cases import benchmark
        return benchmark(name)
    return inserted(name)


if __name__ == '__main__':
    fetch_panel()
