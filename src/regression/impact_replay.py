"""Repeat the locked impact experiment with valid empty Clifford measurement circuits."""
import impact_study
from unittest.mock import patch
from release_catalog import freeze, CATALOG, Path, sys
from qdoctor_adapter import build_mutator, default_rotate_measure_library


def suite(left,right,seed):
    mutator=build_mutator(seed=seed,return_counts=True,observe_mode='shots')
    mutator.measure_lib=default_rotate_measure_library(seed=seed)
    mutator.shots=1024
    tests=[mutator.generate(left,right,t=t) for t in range(5)]
    names=[t.qc_measure.name if t.qc_measure is not None else 'Z' for t in tests]
    assert len(set(names))==5
    return tests


if __name__=='__main__':
    stage=sys.argv[1]
    assert stage in ('smoke','full')
    if stage=='full':
        freeze('impact_replay',dict(correction='Distinguish an empty random Clifford from no circuit. '
               'Seed 432623906 produces an identity on one wire. All original seeds retained.'),
               [Path(__file__),CATALOG/'impact_protocol.json'])
    with patch.object(impact_study,'suite',suite):
        impact_study.run(stage)
