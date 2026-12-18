"""Executed output specifications. Only the benchmark adapters know which version was fixed."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
from zipfile import ZipFile
import re
import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit.library import RYGate, XGate, ZGate

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
OUT = ROOT / 'results' / 'regression'
STAGES = {'smoke': 11, 'full': 37}


def seeds(*fields):
    digest = sha256('|'.join(map(str, fields)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], 'little'))


def qasm(source):
    return qasm2.loads(source, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)


def prepared(body, bits):
    circuit = QuantumCircuit(body.num_qubits, body.num_clbits)
    for q, bit in enumerate(bits):
        if bit == '1':
            circuit.x(q)
    return circuit.compose(body)


@lru_cache(None)
def archive(name):
    return ZipFile(DATA / (name + '.zip'))


def qoin(number):
    inputs = [format(i, '03b') for i in range(8)]
    result = {}
    for suffix in ['', '_M1', '_M2', '_M3']:
        path = f'QOIN-main/random_circuits/P{number}{suffix}.qasm'
        body = qasm(archive('QOIN').read(path).decode('utf8'))
        if suffix:
            # The released variants wrap the baseline body in a named composite.
            body = body.decompose(gates_to_decompose=[f'gate_P{number}'])
        result[suffix[1:] or 'base'] = [prepared(body, x) for x in inputs]
    return result


def qasmbench(name):
    path = DATA / 'qasmbench' / (name + '.qasm')
    if not path.exists():
        path = DATA / 'regression' / path.name
    code = path.read_text()
    if name.startswith('vqe_uccsd'):
        # Upstream declares reg and refers to undeclared q and c in terminal measurements.
        width = int(name[-1])
        code = code.replace('measure q[', 'measure reg[').replace('qreg reg', f'creg c[{width}]; qreg reg')
    program = qasm(code)
    body = program.remove_final_measurements(inplace=False)
    width = body.num_qubits
    readout = [None] * program.num_clbits
    for op in program.data:
        if op.operation.name == 'measure':
            readout[program.find_bit(op.clbits[0]).index] = program.find_bit(op.qubits[0]).index
    if None in readout or len(set(readout)) != len(readout) or body.num_clbits:
        raise ValueError(name)
    rng = seeds('sites', name)
    sites = [i for i, op in enumerate(body) if op.operation.name != 'barrier']
    rng.shuffle(sites)
    # The original initialization and three fixed computational inputs.
    bits = ['0' * width, '1' * width, ('10' * width)[:width], ('01' * width)[:width]]
    result = {}

    def add(label, candidate, wires):
        qc = QuantumCircuit(width, len(wires))
        qc.compose(candidate, inplace=True)
        qc.measure(wires, range(len(wires)))
        result[label] = [prepared(qc, x) for x in bits]

    add('base', body, readout)
    add('mapping', body, readout[::-1])
    for index, site in enumerate(sites[:4]):
        changed = body.copy()
        del changed.data[site]
        add(f'delete_{index}', changed, readout)
        gates = [('small', RYGate(.10)), ('medium', RYGate(.32)), ('flip', XGate()), ('phase', ZGate())]
        target = body.data[site].qubits[-1]
        for label, gate in gates:
            changed = body.copy()
            changed.data.insert(site+1, body.data[site].replace(operation=gate, qubits=(target,)))
            add(f'{label}_{index}', changed, readout)
    return result


BUGS = {
    'aer7': 'Aer/bug_7', 'se9': 'StackExchange/9', 'se15': 'StackExchange/15',
    'bell': 'StackExchange_2/bug_2', 'toffoli': 'stackoverflow-6-10/bug_1',
    'hadamard': 'stackoverflow-6-10/bug_2', 'fourier': 'stackoverflow-6-10/bug_3',
    'grover': 'StackExchange/4',
}


def bugs4q(name):
    from ports import port
    z = archive('Bugs4Q')
    folder = 'Bugs4Q-main/' + BUGS[name] + '/'
    fixed = 'fix.py' if folder + 'fix.py' in z.namelist() else 'fixed.py'
    return {key: [port(name, z.read(folder + file).decode('utf8'))]
            for key, file in [('base', fixed), ('bug', 'buggy.py')]}


def suite(name):
    if name in BUGS:
        return 'Bugs4Q', bugs4q(name)
    if re.fullmatch('P[0-9]+', name):
        return 'QOIN', qoin(int(name[1:]))
    return 'QASMBench', qasmbench(name)
