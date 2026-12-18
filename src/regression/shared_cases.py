"""One layer MaxCut benchmark on non-isomorphic connected graphs."""
from functools import lru_cache
import networkx as nx
from angle_cases import Template, ANGLE, QuantumCircuit, np


@lru_cache(None)
def atlas():
    return nx.graph_atlas_g()


def graphs():
    return [f'shared_{i}' for i,g in enumerate(atlas()) if 4<=len(g)<=6 and nx.is_connected(g)]


def benchmark(name):
    graph = atlas()[int(name.split('_')[-1])]
    n = len(graph)
    qc = QuantumCircuit(n,n)
    qc.h(range(n))
    for i,j in sorted(graph.edges()):
        qc.rzz(-.72,i,j)
    qc.rx(ANGLE,range(n))
    qc.measure(range(n),range(n))
    # Three edits to the single shared mixer setting. The last pair is a
    # graph-independent global bit-flip symmetry of the ideal output probabilities.
    yield Template('MaxCut', 'mixer', [qc], {'round':(.437,.4), 'offset':(.437,.537),
                    'period':(.437,.437+np.pi)},degree=n)
