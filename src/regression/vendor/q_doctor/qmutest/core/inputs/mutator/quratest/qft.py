import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFT, UnitaryGate
from ._utils import haar_unitary
from ._base import Mutator


class QFTMutator(Mutator):
    def __init__(self, with_amplitude_amplification: bool = False, seed: int | None = None):
        self.type = "QFT"
        self.with_amplitude_amplification = with_amplitude_amplification
        if seed is not None:
            np.random.seed(seed)

    @staticmethod
    def _add_haar_single_qubit(qc: QuantumCircuit, qid: int):
        """给单个比特添加 Haar 随机的单比特酉门"""
        U = haar_unitary(2)  # 单比特 → 2×2 Haar 随机酉矩阵
        gate = UnitaryGate(U)
        qc.append(gate, [qid])

    # --------------------------
    # Grover diffusion (amplitude amplification)
    # --------------------------
    @staticmethod
    def _add_amplitude_amplification(qc: QuantumCircuit):
        n = qc.num_qubits
        if n == 0:
            return

        for i in range(n): qc.h(i)
        for i in range(n): qc.x(i)

        target = n - 1
        controls = list(range(0, target))

        qc.h(target)
        if len(controls) == 0:
            qc.z(target)
        else:
            qc.mcx(controls, target)
        qc.h(target)

        for i in range(n): qc.x(i)
        for i in range(n): qc.h(i)

    # --------------------------
    # mutator 主逻辑
    # --------------------------
    def generate_circuit_from_qiskit(self, qc: QuantumCircuit) -> QuantumCircuit:
        n = qc.num_qubits

        # 替换为 Haar 单比特门
        for i in range(n):
            self._add_haar_single_qubit(qc, i)

        # 添加 QFT（逆）
        qft = QFT(num_qubits=n, inverse=True, do_swaps=True,
                  approximation_degree=0, insert_barriers=False)
        qc.append(qft.to_instruction(), qc.qubits)

        if self.with_amplitude_amplification:
            self._add_amplitude_amplification(qc)

        return qc

    def generate_circuit(self, circuit):
        return self.generate_circuit_from_qiskit(circuit)