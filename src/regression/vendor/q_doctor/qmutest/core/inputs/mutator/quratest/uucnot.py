from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import UnitaryGate, XGate
import random
import numpy as np
from ._base import Mutator
from ._utils import haar_unitary


class QuantumCircuitGenerator:
    """
    层调度生成器
    layers: list of dict {'occupied': set(qubit indices), 'ops': list of ops}
    op types: ('U', q, U_matrix, label)  or ('CX', control, target)
    """

    def __init__(
        self,
        n_qubits: int,
        max_depth: int,
        seed: int | None = None,
        p_uucnot: float = 0.5,
    ):
        if n_qubits < 1:
            raise ValueError("n_qubits 必须 >= 1")
        if max_depth < 1:
            raise ValueError("max_depth 必须 >= 1")
        if not (0.0 <= p_uucnot <= 1.0):
            raise ValueError("p_uucnot 必须在 [0,1]")

        self.n_qubits = int(n_qubits)
        self.max_depth = int(max_depth)
        self.p_uucnot = float(p_uucnot)
        self.seed = None if seed is None else int(seed)

        if self.seed is None:
            self.rng = None
            random.seed()
        else:
            self.rng = np.random.default_rng(self.seed)
            random.seed(self.seed)

        # layers 初始化为空（还没占用任何层）
        self.layers = []  # 每项 {'occupied': set(), 'ops': [ ... ] }

    def _sample_single_qubit_U(self):
        return haar_unitary(2, rng=self.rng)

    # ---------- 层调度辅助函数 ----------
    def _ensure_layers(self, num):
        """确保层数至少为 num（len(self.layers) >= num）"""
        while len(self.layers) < num:
            self.layers.append({"occupied": set(), "ops": []})

    def _find_earliest_layer_where_qubits_free(self, qubits, min_index=0):
        """
        在现有层中寻找 earliest index >= min_index 使得这些 qubits 都空闲，
        如果没有找到则返回 len(self.layers) (即需新建层索引)
        """
        qset = set(qubits)
        for idx in range(min_index, len(self.layers)):
            if self.layers[idx]["occupied"].isdisjoint(qset):
                return idx
        return len(self.layers)  # 需新建层并放在这里

    def _simulate_uucnot_resulting_depth(self, pair):
        """
        在不修改 self.layers 的情况下，计算把一个 UUCNOT (pair=(a,b))
        安排到最早可行位置后，生成的总层数（即最终 len(layers)）。
        返回 resulting_depth (int)。
        """
        a, b = pair
        # U1 层最早可以放在 idx >= 0
        u1_idx = self._find_earliest_layer_where_qubits_free([a, b], min_index=0)
        # CNOT 层必须在 u1_idx + 1 或更晚
        cnot_idx = self._find_earliest_layer_where_qubits_free(
            [a, b], min_index=u1_idx + 1
        )
        # U2 层必须在 cnot_idx + 1 或更晚
        u2_idx = self._find_earliest_layer_where_qubits_free(
            [a, b], min_index=cnot_idx + 1
        )
        resulting_len = max(len(self.layers), u2_idx + 1)
        return resulting_len

    def _schedule_uucnot(self, pair):
        """
        实际把 UUCNOT 的三层插入到 layers（在最早可行的位置），并把对应 ops 放入这些层。
        假设调用前已确认插入后不会超过 max_depth。
        """
        a, b = pair
        u1_idx = self._find_earliest_layer_where_qubits_free([a, b], min_index=0)
        # ensure capacity
        self._ensure_layers(u1_idx + 1)
        # 添加 U1（两个单比特并行）
        Ua = self._sample_single_qubit_U()
        Ub = self._sample_single_qubit_U()
        self.layers[u1_idx]["ops"].append(("U", a, Ua, "U1"))
        self.layers[u1_idx]["ops"].append(("U", b, Ub, "U1"))
        self.layers[u1_idx]["occupied"].update({a, b})

        # CNOT 层
        cnot_idx = self._find_earliest_layer_where_qubits_free(
            [a, b], min_index=u1_idx + 1
        )
        self._ensure_layers(cnot_idx + 1)
        control, target = (a, b) if random.random() < 0.5 else (b, a)
        # match random.choice([1, 2, 3]):
        #     case 1:
        #         self.layers[cnot_idx]['ops'].append(('CX', control, target))
        #     case 2:
        #         self.layers[cnot_idx]['ops'].append(('CZ', control, target))
        #     case 3:
        #         self.layers[cnot_idx]['ops'].append(('CY', control, target))
        self.layers[cnot_idx]["ops"].append(("CX", control, target))
        self.layers[cnot_idx]["occupied"].update({a, b})

        # U2 层
        u2_idx = self._find_earliest_layer_where_qubits_free(
            [a, b], min_index=cnot_idx + 1
        )
        self._ensure_layers(u2_idx + 1)
        Uc = self._sample_single_qubit_U()
        Ud = self._sample_single_qubit_U()
        self.layers[u2_idx]["ops"].append(("U", a, Uc, "U2"))
        self.layers[u2_idx]["ops"].append(("U", b, Ud, "U2"))
        self.layers[u2_idx]["occupied"].update({a, b})

    def _simulate_ulayer_resulting_depth(self, qubits):
        """
        模拟把一组单比特 U（作用在 qubits 列表）放到最早层的结果 depth。
        """
        idx = self._find_earliest_layer_where_qubits_free(qubits, min_index=0)
        return max(len(self.layers), idx + 1)

    def _schedule_ulayer(self, qubits):
        """把单比特 U 层（并行作用若干 qubit）实际插入到最早可行层。"""
        idx = self._find_earliest_layer_where_qubits_free(qubits, min_index=0)
        self._ensure_layers(idx + 1)
        for q in qubits:
            U = self._sample_single_qubit_U()
            self.layers[idx]["ops"].append(("U", q, U, "U"))
            self.layers[idx]["occupied"].add(q)

    # ---------- 生成主逻辑 ----------
    def generate_circuit(self):
        """
        主生成循环：随机选择生成 U_LAYER 或 UUCNOT（由 p_uucnot 控制），
        但在实际把结构放入 layers 之前，会模拟插入后的最小可能总层数，
        若超过 max_depth 则尝试其他选择或停止。
        """
        # 当 n_qubits < 2 或 max_depth < 3 时，UUCNOT 不可用
        allow_uucnot_global = (self.n_qubits >= 2) and (self.max_depth >= 3)

        # 我们反复尝试添加结构直到无法再添加（即所有可选结构都将超过深度）
        while True:
            # decide candidate type
            can_try_uucnot = allow_uucnot_global and (len(self.layers) < self.max_depth)
            # 当能尝试 UUCNOT，按 p_uucnot 决定优先尝试哪种
            if can_try_uucnot and (random.random() < self.p_uucnot):
                # 先尝试插入 UUCNOT（单个 pair），若失败再回退到尝试 U_LAYER
                # 选择一对随机不同 qubit
                a, b = random.sample(range(self.n_qubits), 2)
                needed_depth = self._simulate_uucnot_resulting_depth((a, b))
                if needed_depth <= self.max_depth:
                    # 安排并继续循环
                    self._schedule_uucnot((a, b))
                    # 继续生成
                    continue
                else:
                    # 尝试作为备选插入 U_LAYER（尽可能找最大的 k）
                    # 我们尝试 k 从 n_qubits..1（越大并行性越好）
                    put_ulayer = False
                    for k in range(self.n_qubits, 0, -1):
                        qubits_try = random.sample(range(self.n_qubits), k)
                        if (
                            self._simulate_ulayer_resulting_depth(qubits_try)
                            <= self.max_depth
                        ):
                            self._schedule_ulayer(qubits_try)
                            put_ulayer = True
                            break
                    if put_ulayer:
                        continue
                    else:
                        break  # 无法插入任何结构而不超深度 -> 结束
            else:
                # 尝试插入 U_LAYER 优先
                put_ulayer = False
                # 这里策略：优先尝试尽可能大的并行（k 从 n_qubits 降至 1）
                for k in range(self.n_qubits, 0, -1):
                    qubits_try = random.sample(range(self.n_qubits), k)
                    if (
                        self._simulate_ulayer_resulting_depth(qubits_try)
                        <= self.max_depth
                    ):
                        self._schedule_ulayer(qubits_try)
                        put_ulayer = True
                        break
                if put_ulayer:
                    continue
                else:
                    # 再尝试 UUCNOT（如果允许的话，随机一对）
                    if can_try_uucnot:
                        a, b = random.sample(range(self.n_qubits), 2)
                        if (
                            self._simulate_uucnot_resulting_depth((a, b))
                            <= self.max_depth
                        ):
                            self._schedule_uucnot((a, b))
                            continue
                    # 两种都不能放 -> 结束生成
                    break

        # 最终把 layers 转化为 qiskit QuantumCircuit
        qc = QuantumCircuit(self.n_qubits)
        for layer in self.layers:
            # 在同一层内，按 ops 列表顺序添加（ops 已保证互不冲突）
            for op in layer["ops"]:
                if op[0] == "U":
                    _, q, Umat, label = op
                    qc.unitary(Umat, [q], label=label)
                elif op[0] == "CX":
                    _, control, target = op
                    qc.cx(control, target)
                elif op[0] == "CY":
                    _, control, target = op
                    qc.cy(control, target)
                elif op[0] == "CZ":
                    _, control, target = op
                    qc.cz(control, target)
                else:
                    raise RuntimeError("未知操作类型: " + str(op[0]))
        return qc


from .pattern_generator.line import Circuit


class UCNOTMutator(Mutator):
    @staticmethod
    def generate_circuit(
        num_qubits: int, max_depth: int = 20
    ) -> tuple[QuantumCircuit, list]:
        code = QuantumCircuitGenerator(
            num_qubits, max_depth=max_depth, p_uucnot=0.9
        ).generate_circuit()
        return code, list(range(num_qubits))


class UCNOTMutatorUXU(UCNOTMutator):
    @staticmethod
    def generate_circuit(circuit: Circuit, max_depth: int = 20) -> Circuit:
        # 生成基础电路
        qc = QuantumCircuitGenerator(
            circuit.num_qubits, max_depth=max_depth, p_uucnot=0.9
        ).generate_circuit()
        n_qubits = qc.num_qubits
        target_qubit = random.randrange(n_qubits)
        insert_pos = random.randint(0, len(qc.data))

        # ---- 使用 Haar 分布采样两个单比特随机 U ----
        U1 = haar_unitary(2)  # 2x2 unitary
        U2 = haar_unitary(2)

        ugate1 = UnitaryGate(U1)
        ugate2 = UnitaryGate(U2)
        xgate = XGate()

        # ---- 插入三连门序列 ----
        qc.data.insert(insert_pos, (ugate1, [qc.qubits[target_qubit]], []))
        qc.data.insert(insert_pos + 1, (xgate, [qc.qubits[target_qubit]], []))
        qc.data.insert(insert_pos + 2, (ugate2, [qc.qubits[target_qubit]], []))

        # ---- 写回包装类 ----
        circuit.code = qc
        return circuit


class UCNOTMutatorKB(UCNOTMutator):
    @staticmethod
    def generate_circuit(
        circuit: Circuit,
        max_depth: int = 20,
        mask_max_targets: int = 1,
        seed: int | None = None,
    ) -> tuple[Circuit, list[int]]:
        """
        Knowledge-based mutator for phase-kickback experiments (updated behavior).

        - 生成基础电路（QuantumCircuitGenerator）
        - 识别所有 CNOT/CX/uucnot 的 control 和 target
        - 优先遮盖 target（最多 mask_max_targets 个）
        - 若 target 不足，则优先从未参与任何 CNOT 的 qubit 中随机补齐
        - 若仍不足，从剩余未被遮盖的 qubit 随机补齐，直到达到目标数量或无可选
        - 不修改电路；返回 (circuit, unmasked_qubit_idx_list)

        注意：为避免把所有 qubit 都遮盖，实际允许的最大遮盖数被限制为 min(mask_max_targets, n_qubits-1)。
        """
        if seed is not None:
            random.seed(seed)

        # 1) 生成基础电路
        qc: QuantumCircuit = QuantumCircuitGenerator(
            circuit.num_qubits, max_depth=max_depth, p_uucnot=0.9
        ).generate_circuit()

        n_qubits = qc.num_qubits
        if n_qubits == 0:
            circuit.code = qc
            return circuit, []

        # 限制最大遮盖数，至少保留 1 个未被遮盖
        max_mask_allowed = min(mask_max_targets, max(0, n_qubits - 1))

        # 2) 遍历电路，收集 CNOT 的 control 和 target（去重）
        control_set = set()
        target_set = set()
        cnot_names = {"cx", "cnot", "uucnot"}  # 如需加其它名字，在此扩展
        for instr, qargs, _ in qc.data:
            name = getattr(instr, "name", "").lower()
            if name in cnot_names and len(qargs) >= 2:
                try:
                    ctrl_idx = qc.qubits.index(qargs[0])
                    tgt_idx = qc.qubits.index(qargs[1])
                except ValueError:
                    continue
                control_set.add(ctrl_idx)
                target_set.add(tgt_idx)

        target_list = sorted(target_set)
        control_list = sorted(control_set)

        masked = set()

        # 3) 优先遮盖 target（按随机顺序选取）
        if len(target_list) > 0 and max_mask_allowed > 0:
            k1 = min(len(target_list), max_mask_allowed)
            masked.update(random.sample(target_list, k=k1))

        # 4) 若还不足，从未参与任何 CNOT (既不在 control_set 也不在 target_set) 的 qubit 中补齐
        need = max_mask_allowed - len(masked)
        if need > 0:
            non_participating = [
                i
                for i in range(n_qubits)
                if i not in control_set and i not in target_set and i not in masked
            ]
            if len(non_participating) > 0:
                take = min(len(non_participating), need)
                masked.update(random.sample(non_participating, k=take))
                need = max_mask_allowed - len(masked)

        # 5) 若仍不足，从剩下的未被遮盖的 qubit 中随机补齐（允许选 control 或其他 previously-participating）
        if need > 0:
            remaining_candidates = [i for i in range(n_qubits) if i not in masked]
            # 为避免意外把所有qubit遮盖（尽管上面已经限制了），再次确保至少留 1 个
            if len(remaining_candidates) <= need:
                # 只允许遮盖到 n_qubits - 1
                # 也就是说最终 masked 大小 = n_qubits - 1
                to_select = len(remaining_candidates) - 1
            else:
                to_select = need
            if to_select > 0:
                masked.update(random.sample(remaining_candidates, k=to_select))

        # 6) 计算未被遮盖的qubit索引
        unmasked = [i for i in range(n_qubits) if i not in masked]

        # 7) 写回 circuit.code 并返回（不修改 qc 的 gates）
        circuit.code = qc
        return circuit, unmasked


import warnings

warnings.filterwarnings(
    "ignore", category=DeprecationWarning, message=".*CircuitInstruction.*"
)


class UCNOTMutatorPureKB(UCNOTMutator):
    @staticmethod
    def generate_circuit(
        num_qubits: int = 2,
        max_depth: int = 20,
        kb_qubits: int = 1,
        ratio: float = 0.2,
        seed: int | None = None,
    ) -> tuple[QuantumCircuit, list[int]]:
        """
        Pure KB mutator: 在原电路任意位置以概率 ratio 插入 PKB 模块 (U - CX - U)。
        - kb_qubits: 数量为 k 的辅助 qubit（ancilla），循环复用作为 PKB 的 target。
        - ratio: 在每个原电路 gate 之前插入 PKB 的概率（范围 0..1）。
        - 返回 (circuit, unmasked_indices)。unmasked_indices = 原电路 qubit 的索引列表（不包含新增 ancilla）。
        注意：不修改原有 gate 的语义，只是构建了包含 ancilla 的新电路并在复制时插入模块。
        """
        if seed is not None:
            random.seed(seed)

        # 1) 生成基础电路
        orig_qc: QuantumCircuit = QuantumCircuitGenerator(
            num_qubits, max_depth=max_depth, p_uucnot=0.9
        ).generate_circuit()

        orig_n = orig_qc.num_qubits
        # 若不需要辅助 qubit 或 ratio 非正，则直接返回原电路
        if kb_qubits == 0:
            return orig_qc, []
        assert kb_qubits > 0 and ratio > 0

        # 2) 创建新的电路，使用两个寄存器：主寄存器 q，辅助寄存器 pkb（便于 draw 区分）
        qreg = QuantumRegister(orig_n, name="q")
        pkb_reg = QuantumRegister(kb_qubits, name="pkb")
        creg = None
        if len(orig_qc.clbits) > 0:
            creg = ClassicalRegister(len(orig_qc.clbits), name="c")
            new_qc = QuantumCircuit(qreg, pkb_reg, creg)
        else:
            new_qc = QuantumCircuit(qreg, pkb_reg)

        insert_count = 0
        kb_details = []
        # 可选：记录插入信息供后续分析（control, anc, position_index）

        # 可选在电路最开始处插入一次
        if random.random() < ratio:
            anc = pkb_reg[insert_count % kb_qubits]
            control_idx = random.randrange(orig_n)
            control = qreg[control_idx]
            U1 = haar_unitary(2)
            U2 = haar_unitary(2)
            ug1 = UnitaryGate(U1, label="pkb_unitary")
            ug2 = UnitaryGate(U2, label="pkb_unitary")
            new_qc.append(ug1, [anc])
            new_qc.cx(control, anc)
            new_qc.append(ug2, [anc])
            kb_details.append(
                {
                    "control": control_idx,
                    "ancilla_global": orig_n + (insert_count % kb_qubits),
                    "where": "start",
                }
            )
            insert_count += 1

        # 逐条复制并在每条 instruction 之后按概率插入 PKB（插入位置为该 instruction 之后）
        orig_data = list(orig_qc.data)
        for idx, item in enumerate(orig_data):
            # 统一解析 instruction, qubits, clbits （兼容两种结构）
            if isinstance(item, tuple) and len(item) >= 1:
                # 旧版形式 (instr, qargs, cargs)
                instr_obj = item[0]
                qargs = item[1] if len(item) > 1 else []
                cargs = item[2] if len(item) > 2 else []
            else:
                # 新版 CircuitInstruction
                instr_obj = getattr(item, "operation", item)
                qargs = list(getattr(item, "qubits", []))
                cargs = list(getattr(item, "clbits", []))

            # 将 qargs/clbits 映射到 new_qc 的寄存器
            mapped_qs = []
            for q in qargs:
                try:
                    qi = orig_qc.qubits.index(q)
                    mapped_qs.append(qreg[qi])
                except ValueError:
                    # 如果无法找到对应索引，跳过该量子位（罕见）
                    pass

            mapped_cs = []
            if creg is not None and len(cargs) > 0:
                for cb in cargs:
                    try:
                        ci = orig_qc.clbits.index(cb)
                        mapped_cs.append(creg[ci])
                    except ValueError:
                        pass

            # 将 instruction append 到 new_qc （注意传入的是 Instruction/Operation 对象）
            try:
                if len(mapped_cs) > 0:
                    new_qc.append(instr_obj, mapped_qs, mapped_cs)
                else:
                    new_qc.append(instr_obj, mapped_qs)
            except Exception:
                # 如果 append 失败，退而使用 compose / 或跳过（保持稳健）
                try:
                    # 尝试用 new_qc.data.append 保底（老方法，不推荐但作为兜底）
                    new_qc.data.append((instr_obj, tuple(mapped_qs), tuple(mapped_cs)))
                except Exception:
                    # 忽略该指令，继续复制下一个
                    pass

            # 在该 instruction 之后按概率插入 PKB
            if random.random() < ratio:
                anc = pkb_reg[insert_count % kb_qubits]
                control_idx = random.randrange(orig_n)
                control = qreg[control_idx]
                U1 = haar_unitary(2)
                U2 = haar_unitary(2)
                ug1 = UnitaryGate(U1, label="pkb_unitary")
                ug2 = UnitaryGate(U2, label="pkb_unitary")
                new_qc.append(ug1, [anc])
                new_qc.cx(control, anc)
                new_qc.append(ug2, [anc])
                kb_details.append(
                    {
                        "control": control_idx,
                        "ancilla_global": orig_n + (insert_count % kb_qubits),
                        "where": f"after_instr_{idx}",
                    }
                )
                insert_count += 1

        unmasked = list(
            range(orig_n)
        )  # 不把 ancilla 作为后续输入（ancilla 被视为 masked）
        return new_qc, unmasked


if __name__ == "__main__":
    generated_circuit, ummasked_idx = UCNOTMutatorPureKB().generate_circuit(
        num_qubits=3, max_depth=20, kb_qubits=0
    )
    print(generated_circuit, ummasked_idx)
