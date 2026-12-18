"""Repeat the native calibration experiment with deterministic, unfused noisy gates."""
from functools import partial, lru_cache
from pathlib import Path
import sys
import native_client
import native_study
from release_catalog import CATALOG, freeze
from simulate import hardware, AerSimulator


# Aer can fuse different Kraus operators when simulating the compact circuit
# and the complete device. Evaluate the original channel after each gate.
simulator = partial(AerSimulator, fusion_enable=False, zero_threshold=1e-14)


@lru_cache(None)
def unfused(device):
    chip, noise, _ = hardware(device)
    engine = simulator(noise_model=noise,method='density_matrix',max_parallel_threads=1)
    return chip, noise, engine


native_client.AerSimulator = simulator
native_client.hardware = unfused


if __name__=='__main__':
    assert sys.argv[1] in ('smoke','full')
    if sys.argv[1]=='full':
        freeze('native_replay',dict(reason='The compact and physical Aer check diverged by 1.15e-9. '
           'Disable fusion in both paths and retain the original 1e-9 tolerance and every task.'),
           [Path(__file__),CATALOG/'native_client_protocol.json'])
    native_study.run(sys.argv[1])
