from abc import ABC
from qiskit import QuantumCircuit


class Mutator(ABC):
    def generate_circuit(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """
        Generate circuit using specified template.
        :param circuit: A qiskit quantum circuit instance.
        :type circuit: qiskit.QuantumCircuit
        :return: A qiskit quantum circuit instance.
        :rtype: qiskit.QuantumCircuit
        """
        ...


class Projector(ABC):
    def project_circuit(self, qc: QuantumCircuit, qubit_num: int) -> tuple[QuantumCircuit, list[int]]:
        """
        Project current quantum preparation circuit on random circuit. Practically implement by random select qubits and
         return qubits index and circuit.
        :param qc: Quantum circuit need to be projected
        :param qubit_num: Random projected subspace, which specified by randomly choosing qubits. number of qubits needs
        to be measured.
        :return: [Quantum Circuit, which add measurement on some random qubits for partial trace(projecting), qubit
        index which remines after projection.
        """
        ...