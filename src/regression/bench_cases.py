"""Construct independent MQT Bench instances, binding all external parameters once."""
from pathlib import Path
import sys
import numpy as np
from inputs import seeds

sys.path.insert(0, str(Path(__file__).parent / 'vendor' / 'bench'))
from mqt.bench import get_benchmark_alg


FAMILIES = ['vqe_real_amp', 'vqe_su2', 'vqe_two_local', 'qnn', 'qaoa',
            'bmw_quark_copula', 'bmw_quark_cardinality']


def panel(smoke):
    for family in FAMILIES:
        widths = [4] if smoke else [4, 6] if family == 'bmw_quark_copula' else [3, 4, 5, 6]
        for width in widths:
            for draw in ([-1] if smoke else range(6)):
                yield family, width, draw


def context(qc, shifts):
    result = qc.remove_final_measurements(inplace=False)
    result.h(0)
    for angle in shifts:
        result.rz(angle, 0)
    result.h(0)
    result.measure_all()
    return result


def versions(job):
    family, width, draw = job
    rng = seeds('mqt_path', *job)
    model = get_benchmark_alg(family, width, random_parameters=False)
    if not model.num_clbits:
        model.measure_all()
    start = rng.uniform(-np.pi, np.pi, model.num_parameters)
    base = model.assign_parameters(start)
    order = rng.permutation(len(start))
    for n in sorted({2, 4, len(start)}):
        # The same two parameters change in the nested four-parameter patch.
        stop = start.copy()
        stop[order[:n]] = np.round(stop[order[:n]], 1)
        edit = 'round_all' if n > 4 else f'round_{n}'
        yield edit, base, model.assign_parameters(stop), n
    yield 'cancellation', context(base, [.41, .36]), context(base, [.51, .26]), 2
