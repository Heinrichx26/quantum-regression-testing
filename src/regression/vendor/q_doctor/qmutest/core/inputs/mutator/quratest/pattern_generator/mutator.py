import math
from old.pattern_generator.line import *
from copy import deepcopy
from old.pattern_generator.rotation import UU_Cal
from qiskit.circuit.library import QFT

class QFTMutator(object):
    def __init__(self):
        self.type = "QFT"
        self.with_amplitude_amplification = False

    def inverse_QFT(self, num_qs):
        qft = QFT(num_qubits = num_qs, approximation_degree = 0, do_swaps = True, inverse = True, insert_barriers = False, name = "qft")
        return qft

    def add_amplitude_amplification(self, circuit):
        for i in range(circuit.num_qubits):
            circuit.add_gate(i, HGate)
        for i in range(circuit.num_qubits):
            circuit.add_gate(i, XGate)
        circuit.add_gate(circuit.num_qubits - 1, HGate)
        # circuit.fill_with_empty_gate()
        controlled_idx = list(range(0, circuit.num_qubits-1))
        circuit.add_mcgate(controlled_idx, circuit.num_qubits-1)
        circuit.add_gate(circuit.num_qubits - 1, HGate)
        # circuit.fill_with_empty_gate()
        for i in range(circuit.num_qubits):
            circuit.add_gate(i, XGate)
        for i in range(circuit.num_qubits):
            circuit.add_gate(i, HGate)

    def generate_circuit(self, circuit):
        num_qubits = circuit.num_qubits
        #拿到circuit的qubit数量
        qft = self.inverse_QFT(num_qubits)
        #插入一个iqft
        new_circuit = deepcopy(circuit)
        #将原本的电路复制一份
        #向当前电路中的所有qubit上分别添加一个随机酉矩阵，现在的方法是通过haar采样->反求zyz->作为U3参数添加
        for i in range(num_qubits):
            theta, phi, lamb = UU_Cal()
            new_circuit.add_u_gate(i, (theta, phi, lamb))
        #添加一个iqft
        new_circuit.add_qft(qft)
        if self.with_amplitude_amplification == True:
            #是否添加aa部分？
            self.add_amplitude_amplification(new_circuit)
        return new_circuit

class RandomMutator(object):
    def __init__(self):
        self.seed_dict = {
            "h_gate": HGate,
            "z_gate": ZGate,
            # "cnot_gate": CNOT_Gate,
            "p_gate": PGate,
            "rx_gate": RxGate,
            "ry_gate": RyGate,
            "rz_gate": RzGate,
            # "rv_gate": reverse_Gate,
            "t_gate": TGate,
            "td_gate": TDGGate,
            "s_gate": SGate
        }
        self.controled_point = ControlledPoint()
        self.num_all_gates = len(self.seed_dict)
        self.num_gates = 10

    def generate_circuit(self, circuit):
        stop_add_gate = False
        true_false_choice_list = [True, False]
        num_qubits = circuit.num_qubits
        line_index = [x for x in range(num_qubits)]
        new_circuit = deepcopy(circuit)
        # new_circuit = circuit
        num_gate = 0

        # for i in range(circuit.num_qubits):
        #     new_circuit.add_gate(i, H_Gate)

        while not stop_add_gate:
            # select a line
            line = random.choice(line_index)
            # select a gate
            gate_idx = random.choice(list(self.seed_dict.keys()))
            gate = deepcopy(self.seed_dict[gate_idx])
            # select whether to add parameter
            if gate.has_parameter == True:
                gate.lamb = random.random()
            # select whether to add entangle
            add_entangle = random.choice(true_false_choice_list)
            if add_entangle == True and gate.has_entangle == True:
                controled_line = random.choice([x for x in line_index if x != line])
                new_circuit.add_gate(line, gate, has_entangle = True, entangle_line_idx = controled_line)
            else:
                controled_line = 0
                new_circuit.add_gate(line, gate)
            # new_circuit.fill_with_empty_gate()
            num_gate += 1
            # a threshold to stop adding gate
            # if random.random() > 0.9:
            if num_gate > int(circuit.num_qubits):
            # stop when total amout of gates larger than 10
                stop_add_gate = True
        return new_circuit

# class UCNOTMutator(object):
#     def random_tf_machine(self):
#         if random.randint(0,1) == 0:
#             return False
#         return True
#
#     def uu_gate(self, idx, circuit):
#         theta, fi, lamb = UU_Cal()
#         circuit.add_u_gate(idx, (theta, fi, lamb))
#
#     def uu_cnot_uu(self, idx_1, idx_2, circuit):
#         u1 = (UU_Cal())
#         u2 = (UU_Cal())
#         u3 = (UU_Cal())
#         u4 = (UU_Cal())
#         circuit.add_u_gate(idx_1, u1)
#         circuit.add_u_gate(idx_2, u2)
#         circuit.add_gate(idx_2, CNOTGate, True, idx_1)
#         circuit.add_u_gate(idx_1, u3)
#         circuit.add_u_gate(idx_2, u4)
#         # circuit.fill_with_empty_gate()
#
#     def uu_notc_uu(self, idx_1, idx_2, circuit):
#         u1 = (UU_Cal())
#         u2 = (UU_Cal())
#         u3 = (UU_Cal())
#         u4 = (UU_Cal())
#         circuit.add_u_gate(idx_1, u1)
#         circuit.add_u_gate(idx_2, u2)
#         circuit.add_gate(idx_1, CNOTGate, True, idx_2)
#         circuit.add_u_gate(idx_1, u3)
#         circuit.add_u_gate(idx_2, u4)
#         # circuit.fill_with_empty_gate()
#
#     def generate_u_gate_list(self, num_qubits):
#         if num_qubits == 1:
#             num_u_gates = 1
#             num_ucnot_gates = 0
#
#         elif num_qubits == 2:
#             if self.random_tf_machine() == True:
#                 num_u_gates = 2
#                 num_ucnot_gates = 0
#             else:
#                 num_u_gates = 0
#                 num_ucnot_gates = 2
#         else:
#             num_ucnot_gates = math.ceil(num_qubits / 2.5)
#             if num_ucnot_gates % 2 != 0:
#                 num_ucnot_gates += 1
#             num_u_gates = num_qubits - num_ucnot_gates
#         idx_list = list(range(num_qubits))
#         u_idx_list = random.sample(idx_list, num_u_gates)
#         uucnot_idx_list = list(set(idx_list) - set(u_idx_list))
#         return u_idx_list, uucnot_idx_list
#
#     def generate_circuit(self, old_circuit) -> Circuit:
#         new_circuit = deepcopy(old_circuit)
#         num_qubits = new_circuit.num_qubits
#         u_idx_list, uucnot_idx_list = self.generate_u_gate_list(num_qubits)
#         for u in u_idx_list:
#             self.uu_gate(u, new_circuit)
#         uucnot_idx_list_copy = deepcopy(uucnot_idx_list)
#         while len(uucnot_idx_list_copy) > 0:
#             idx_1 = uucnot_idx_list_copy.pop()
#             idx_2 = uucnot_idx_list_copy.pop()
#             # decide to use uu_cnot or uu_notc
#             choice = self.random_tf_machine()
#             if choice == True:
#                 self.uu_cnot_uu(idx_1, idx_2, new_circuit)
#             elif choice == False:
#                 self.uu_notc_uu(idx_1, idx_2, new_circuit)
#         # new_circuit.fill_with_empty_gate()
#         return new_circuit





class UCNOTMutator2(object):
    def __init__(self):
        self.num_qubits = 0
        self.circuit = None

    def random_tf_machine(self):
        if random.randint(0,1) == 0:
            return False
        return True

    def uu_gate(self, idx, circuit):
        theta, fi, lamb = UU_Cal()
        theta = theta / 100
        fi = fi / 80
        lamb = lamb / 50
        circuit.add_u_gate(idx, (theta, fi, lamb))

    def uu_cnot_uu(self, idx_1, idx_2, circuit):
        u1 = (UU_Cal())
        u2 = (UU_Cal())
        u3 = (UU_Cal())
        u4 = (UU_Cal())
        circuit.add_u_gate(idx_1, u1)
        circuit.add_u_gate(idx_2, u2)
        circuit.add_gate(idx_2, CNOTGate, True, idx_1)
        circuit.add_u_gate(idx_1, u3)
        circuit.add_u_gate(idx_2, u4)
        # circuit.fill_with_empty_gate()
    
    def uu_notc_uu(self, idx_1, idx_2, circuit):
        u1 = (UU_Cal())
        u2 = (UU_Cal())
        u3 = (UU_Cal())
        u4 = (UU_Cal())
        circuit.add_u_gate(idx_1, u1)
        circuit.add_u_gate(idx_2, u2)
        circuit.add_gate(idx_1, CNOTGate, True, idx_2)
        circuit.add_u_gate(idx_1, u3)
        circuit.add_u_gate(idx_2, u4)
        # circuit.fill_with_empty_gate()

    def generate_u_gate_list(self, num_qubits):
        if num_qubits == 1:
            num_u_gates = 1
            num_ucnot_gates = 0

        elif num_qubits == 2:
            if self.random_tf_machine() == True:
                num_u_gates = 2
                num_ucnot_gates = 0
            else:
                num_u_gates = 0
                num_ucnot_gates = 2
        else:
            num_ucnot_gates = math.ceil(num_qubits / 2.5)
            if num_ucnot_gates % 2 != 0:
                num_ucnot_gates += 1
            num_u_gates = num_qubits - num_ucnot_gates
        idx_list = list(range(num_qubits))
        u_idx_list = random.sample(idx_list, num_u_gates)
        uucnot_idx_list = list(set(idx_list) - set(u_idx_list))
        return u_idx_list, uucnot_idx_list

    def generate_circuit(self, old_circuit):
        new_circuit = deepcopy(old_circuit)
        num_qubits = new_circuit.num_qubits
        u_idx_list, uucnot_idx_list = self.generate_u_gate_list(num_qubits)
        for u in u_idx_list:
            self.uu_gate(u, new_circuit)
        uucnot_idx_list_copy = deepcopy(uucnot_idx_list)
        while len(uucnot_idx_list_copy) > 0:
            idx_1 = uucnot_idx_list_copy.pop()
            idx_2 = uucnot_idx_list_copy.pop()
            # decide to use uu_cnot or uu_notc
            choice = self.random_tf_machine()
            if choice == True:
                self.uu_cnot_uu(idx_1, idx_2, new_circuit)
            elif choice == False:
                self.uu_notc_uu(idx_1, idx_2, new_circuit)
        # new_circuit.fill_with_empty_gate()
        return new_circuit
    
class AllHadmard(object):
    def __init__(self):
        self.num_qubits = 0
        self.circuit = None

    def generate_circuit(self, old_circuit):
        new_circuit = deepcopy(old_circuit)
        for i in range(new_circuit.num_qubits):
            new_circuit.add_gate(i, HGate)
        return new_circuit

if __name__ == "__main__":
    circuit = Circuit(4)
    mutator = QFTMutator()
    new_circuit = mutator.generate_circuit(circuit)
    print(new_circuit.code)
    print(new_circuit.results)
    # result = new_circuit.run_vec()
    # print(result[0].real)
    # print(result[0].imag)
    # results = new_circuit.results
    # bit_value, freq = list(results.keys()), list(results.values())
    # figure = tpl.figure()
    # figure.barh(freq, bit_value, show_vals = False)
    # figure.show()
    # print(new_circuit)
    # for i in range(10):
    #     mutator.mutate("Entanglement")
    # print(history_seeds[0], end = "")
