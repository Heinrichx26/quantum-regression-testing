from abc import abstractmethod, ABC
from typing import overload
from copy import deepcopy
from qiskit.quantum_info import Statevector
from qiskit import (
    # IBMQ,
    QuantumCircuit,
    QuantumRegister,
    ClassicalRegister,
    transpile,
)
from qiskit_aer import AerSimulator
import random
import numpy as np
import warnings


class Gate(ABC):
    @overload
    def __call__(self, code: QuantumCircuit, idx: int) -> None:
        pass

    @overload
    def __call__(self, code: QuantumCircuit, idx: int, has_entangle=False, entangle_line_idx=0) -> None:
        pass

    @abstractmethod
    def __call__(self, code: QuantumCircuit, idx: int, has_entangle=False, entangle_line_idx=0) -> None:
        pass

    @abstractmethod
    def strs(self):
        pass


class HGate(Gate):
    def __init__(self):
        self.has_entangle = True
        self.has_parameter = False

    def __call__(self, code, idx, has_entangle=False, entangle_line_idx=0):
        if has_entangle:
            code.ch(entangle_line_idx, idx)
        else:
            code.h(idx)

    def strs(self):
        return "|H |"


class XGate(Gate):
    def __init__(self):
        self.has_entangle = False
        self.has_parameter = False

    def __call__(self, code, idx, *args, **kwargs):
        code.x(idx)

    def strs(self):
        return "|X |"


class TGate(Gate):
    def __init__(self):
        self.has_entangle = False
        self.has_parameter = False

    def __call__(self, code, idx, *args, **kwargs):
        code.t(idx)

    def strs(self):
        return "|T |"


class TDGGate(Gate):
    def __init__(self):
        self.has_entangle = False
        self.has_parameter = False

    def __call__(self, code, idx, *args, **kwargs):
        code.tdg(idx)

    def strs(self):
        return "|T+|"


class SGate(Gate):
    def __init__(self):
        self.has_entangle = False
        self.has_parameter = False

    def __call__(self, code, idx, *args, **kwargs):
        code.s(idx)

    def strs(self):
        return "|S |"


class ZGate(Gate):
    def __init__(self):
        self.has_entangle = True
        self.has_parameter = False

    def __call__(self, code, idx, has_entangle=False, entangle_line_idx=0):
        if has_entangle:
            code.cz(entangle_line_idx, idx)
        else:
            code.z(idx)

    def strs(self):
        return "|Z |"


class PGate(Gate):
    def __init__(self, lamb=0.0):
        self.lamb = lamb
        self.has_entangle = True
        self.has_parameter = True

    def __call__(self, code, idx, has_entangle=False, entangle_line_idx=0):
        lamb = random.randint(1, 10)
        if has_entangle:
            code.cp(lamb, entangle_line_idx, idx)
        else:
            code.p(lamb, idx)

    def strs(self):
        return "|P |"


class RxGate(Gate):
    def __init__(self, lamb=0.0):
        self.lamb = lamb
        self.has_entangle = True
        self.has_parameter = True

    def __call__(self, code, idx, has_entangle=False, entangle_line_idx=0):
        lamb = random.randint(1, 10)
        if has_entangle:
            code.crx(lamb, entangle_line_idx, idx)
        else:
            code.rx(lamb, idx)

    def strs(self):
        return "|RX|"


class RyGate(Gate):
    def __init__(self, lamb=0.0):
        self.lamb = lamb
        self.has_entangle = True
        self.has_parameter = True

    def __call__(self, code, idx, has_entangle=False, entangle_line_idx=0):
        lamb = random.randint(1, 10)
        if has_entangle:
            code.cry(lamb, entangle_line_idx, idx)
        else:
            code.ry(lamb, idx)

    def strs(self):
        return "|RY|"


class RzGate(Gate):
    def __init__(self, lamb=0.0):
        self.lamb = lamb
        self.has_entangle = True
        self.has_parameter = True

    def __call__(self, code, idx, has_entangle=False, entangle_line_idx=0):
        lamb = random.randint(1, 10)
        if has_entangle:
            code.crz(lamb, entangle_line_idx, idx)
        else:
            code.rz(lamb, idx)

    def strs(self):
        return "|RZ|"


class InverseQft(Gate):
    def strs(self):
        return "|IQ|"

    def __call__(self, *args, **kwargs):
        pass


class UGate(Gate):
    # Basic quantum gate
    def __init__(self, theta, phi, lamb):
        self.theta = theta
        self.phi = phi
        self.lamb = lamb
        self.has_entangle = True

    def __call__(self, code, idx, has_entangle=False, entangle_line_idx=0):
        if has_entangle:
            code.u(self.theta, self.phi, self.lamb, 0)
        else:
            code.u(self.theta, self.phi, self.lamb, idx)

    def strs(self):
        return "|U |"


class CNOTGate(Gate):
    def __init__(self):
        self.type = CNOTGate
        self.has_entangle = True
        self.has_parameter = True

    def __call__(self, code, idx, has_entangle=False, entangle_line_idx=0):
        code.cx(entangle_line_idx, idx)

    def strs(self):
        return "|N |"

class CCNOTGate(Gate):
    def __init__(self):
        self.type = CCNOTGate
        self.has_entangle = False

    def strs(self):
        return "|x |"

    def __call__(self, *args, **kwargs):
        pass


class ControlledPoint(Gate):
    def __init__(self):
        self.type = ControlledPoint

    def __call__(self, code, idx, *args, **kwargs):
        return

    def strs(self):
        return "|x |"


class EmptyGate(Gate):
    def __init__(self):
        self.type = None

    def __call__(self, code, idx, *args, **kwargs):
        code.barrier(idx)

    def strs(self):
        return "|==|"


class ClassicalLine(Gate):
    def __init__(self):
        self.type = "Classical"

    def strs(self):
        return ""

    def __call__(self, *args, **kwargs):
        pass


class Line(object):
    # object of a single qubit line, recording gates and transitions
    def __init__(self):
        self.route = list()
        self.initial_value = 0

    def add_control_not_gate(self):
        self.route.append(CNOTGate())

    def add_controlled_not_gate(self):
        self.route.append(CCNOTGate())

    def add_u_gate(self, theta, phi, lamb):
        self.route.append(UGate(theta, phi, lamb))

    def add_empty_gate(self):
        self.route.append(EmptyGate())

    def add_gate(self, gate):
        self.route.append(gate)

    def __len__(self):
        return len(self.route)

    def __str__(self):
        output = "=|0>==="
        for r in self.route:
            output = output + r.strs()
            output = output + "=="
        return output


class Circuit(object):
    def __init__(self, num_qubits):
        """
        初始化的时候过度包装，需要重构
        :param num_qubits:
        """
        self.lines = list()
        self.num_qubits = num_qubits
        self.num_cbits = num_qubits
        self.last_modified_line_len = 0
        for i in range(num_qubits):
            line = Line()
            self.lines.append(line)
        self.code: QuantumCircuit = self.initial_seeds(self.num_qubits, self.num_cbits)
        self.results = self.generate_binary_dict(self.num_qubits)

    @staticmethod
    def generate_binary_dict(qubit):
        if qubit <= 0:
            return {}

        # 生成所有可能的n位二进制数
        binary_dict = {}
        for i in range(2 ** qubit):
            # 将数字转换为二进制，去掉'0b'前缀，并用zfill填充到n位
            binary_str = bin(i)[2:].zfill(qubit)
            binary_dict[binary_str] = 0

        return binary_dict

    def get_longest_length(self):
        len_max = max([len(x) for x in self.lines])
        return len_max

    def _add_superposition(self):
        hadamard_gate = HGate()
        for i in range(len(self.lines)):
            # todo
            self.lines[i].add_gate(hadamard_gate)
            hadamard_gate.__call__(code=self.code, idx=i)

    def __str__(self):
        strs = ""
        for i, l in enumerate(self.lines):
            strs = strs + str(l)
            if i == len(self.lines) - 1:
                return strs
            else:
                strs = strs + "\n"
        # logger.warning(strs)

    def add_qft(self, qft):
        self.code.append(qft, list(range(self.num_qubits)))
        for line in self.lines:
            line.route.append(InverseQft())

    def run_code(self, shots=10000):
        self.code.measure_all()

        simulator = AerSimulator()
        compiled_circuit = transpile(self.code, backend=simulator)
        result = simulator.run(compiled_circuit, shots=shots).result().get_counts()
        for k, v in result.items():
            self.results[k] = v
        assert sum(list(self.results.values()))==shots
        return self.results

    def run_code_statevector(self, use_gpu: bool = False):
        """
        直接返回量子电路的 Statevector（不再做 shots 抽样）。
        优先使用 Statevector.from_instruction(self.code)；
        若失败则尝试对 circuit 深拷贝并移除测量指令后再构造 Statevector。

        参数:
            use_gpu: 仍保留该参数以保持接口兼容，但当前实现优先用 Statevector.from_instruction，
                     对 statevector 的构造一般无需 GPU。若你明确希望用 AerSimulator 获取 statevector
                    （例如为兼容某些复杂 circuit），可以在此基础上扩展。

        返回:
            qiskit.quantum_info.Statevector 对象
        抛出:
            RuntimeError 如果无法得到 statevector，会包含两个尝试的异常信息。
        """
        # 首先尝试直接从 circuit 构建 Statevector（不改变 self.code）
        try:
            sv = Statevector.from_instruction(self.code)
            self.statevector = sv
            return sv
        except Exception as e_direct:
            # 尝试深拷贝并移除测量指令后再试
            try:
                qc_copy = deepcopy(self.code)
                # 过滤掉测量指令（一般 tuple 格式为 (inst, qargs, cargs)）
                filtered_data = []
                for inst_tuple in qc_copy.data:
                    inst = inst_tuple[0]
                    # inst 可能为 Instruction/InstructionBase，使用 name 判断是否为 measure
                    name = getattr(inst, "name", None)
                    if name is None:
                        # 保守处理：保留该指令
                        filtered_data.append(inst_tuple)
                    else:
                        if name.lower().startswith("measure"):
                            # 跳过 measure 指令
                            continue
                        else:
                            filtered_data.append(inst_tuple)
                qc_copy.data = filtered_data

                sv = Statevector.from_instruction(qc_copy)
                self.statevector = sv
                warnings.warn("原始 circuit 无法直接用 Statevector 构造，已尝试移除测量指令并成功构造 statevector。")
                return sv
            except Exception as e_filtered:
                # 最后说明失败原因
                raise RuntimeError(
                    f"无法构造 Statevector：直接尝试失败（{e_direct}）；"
                    f"移除测量后再次尝试也失败（{e_filtered}）。"
                )

    def get_statevector_and_counts(self, shots: int = 10000, use_gpu: bool = False):
        """
        返回 (Statevector, counts_dict)：
          - Statevector: qiskit.quantum_info.Statevector
          - counts_dict: 包含所有 2^n 二进制键且计数和 == shots（兼容原 run_code 输出格式）
        use_gpu: 尝试使用 AerSimulator(method='statevector', device='GPU')，失败则回退。
        """
        # 构造精确态向量（不修改 self.code）
        try:
            sv = Statevector(self.code)
        except Exception as e:
            raise RuntimeError(f"无法从 circuit 构造 Statevector: {e}")

        # helper：把部分 counts 补齐为包含所有二进制键的字典
        def _fill_full_counts(partial):
            full = self.generate_binary_dict(self.num_qubits)
            for k, v in partial.items():
                full[str(k)] = int(v)
            return full

        # 1) 优先尝试 GPU 路径（在 circuit 副本上添加测量，不改变 self.code）
        if use_gpu:
            try:
                try:
                    qc_copy = self.code.copy()
                except Exception:
                    qc_copy = self.code.__class__(self.code.num_qubits, self.code.num_clbits)
                    qc_copy = qc_copy.compose(self.code)
                qc_copy.measure_all()
                sim = AerSimulator(method="statevector", device="GPU")
                compiled = transpile(qc_copy, backend=sim)
                job = sim.run(compiled, shots=shots)
                result = job.result()
                counts = {str(k): int(v) for k, v in result.get_counts().items()}
                full_counts = _fill_full_counts(counts)
                self.results = full_counts.copy()
                return sv, full_counts
            except Exception as e_gpu:
                warnings.warn(f"尝试使用 Aer GPU 失败（{e_gpu}），回退为基于 Statevector 的抽样。")

        # 2) Statevector 抽样（兼容不同 qiskit 版本）
        try:
            # 若 qiskit Statevector 支持 sample_counts，优先使用
            if hasattr(sv, "sample_counts"):
                counts = sv.sample_counts(shots)
                counts = {str(k): int(v) for k, v in counts.items()}
            else:
                raise AttributeError("Statevector.sample_counts 不可用")
        except Exception:
            # 手工用概率向量 + multinomial 抽样
            probs = np.abs(sv.data) ** 2
            probs = probs / probs.sum()
            raw = np.random.multinomial(shots, probs)
            counts = {format(i, f"0{self.num_qubits}b"): int(c) for i, c in enumerate(raw) if c}

        full_counts = _fill_full_counts(counts)

        # 保证 counts 总和等于 shots（若不等，把差额补到全零态）
        total = sum(full_counts.values())
        if total != shots:
            zero_key = format(0, f"0{self.num_qubits}b")
            diff = shots - total
            warnings.warn(f"counts 总和 {total} != shots {shots}，将差额 {diff} 补偿到 {zero_key}")
            full_counts[zero_key] += diff

        self.results = full_counts.copy()
        return sv, full_counts

    def run_vec(self):
        result = Statevector(self.code)
        return result

    # add multiple controled gate
    def add_mcgate(self, idx_list, target_line):
        self.code.mcx(idx_list, target_line, mode="noancilla")
        for i in idx_list:
            self.lines[i].add_controled_not_gate()
        self.lines[target_line].add_gate(XGate())

    def add_ccx_gate(self, line_idx, first_control, second_control):
        self.lines[line_idx].add_control_not_gate()
        self.lines[first_control].add_controled_not_gate()
        self.lines[second_control].add_controled_not_gate()

    def add_gate(self, line_idx, gate, has_entangle=False, entangle_line_idx=0):
        self.lines[line_idx].add_gate(gate())
        self.last_modified_line_len = max(map(len, self.lines))
        obj = gate()
        if has_entangle:
            self.add_controlled_point(entangle_line_idx)
            obj(
                code=self.code,
                idx=line_idx,
                has_entangle=True,
                entangle_line_idx=entangle_line_idx,
            )
        else:
            obj(code=self.code, idx=line_idx)

    def add_u_gate(self, line_idx, rotation, has_entangle=False, entangle_line_idx=0):
        theta, fi, lamb = rotation
        self.last_modified_line_len = self.get_longest_length()
        u_gate = UGate(theta, fi, lamb)
        # todo
        self.lines[line_idx].add_gate(u_gate)
        if has_entangle:
            u_gate(
                code=self.code,
                idx=line_idx,
                has_entangle=True,
                entangle_line_idx=entangle_line_idx,
            )
        else:
            u_gate(code=self.code, idx=line_idx)

    def add_controlled_point(self, line_idx):
        self.add_gate(line_idx, ControlledPoint)
        self.last_modified_line_len = len(self.lines[line_idx])

    @staticmethod
    def initial_seeds(num_qubits, num_cbits):
        q = QuantumRegister(num_qubits)
        c = ClassicalRegister(num_cbits)
        qc = QuantumCircuit(q, c)
        # After some rotations on initial qubits
        return qc
