"""Reload a compiled test after the source parameter identities are regenerated."""
from qiskit import qpy
import numpy as np
from patch_execution import map_template, ideal


def restore(file, path, device):
    if file.exists():
        with file.open('rb') as stream:
            mapped, = qpy.load(stream)
        names = [p.name for p in path.template.parameters]
        if [p.name for p in mapped.parameters] != names:
            raise ValueError(f'Unexpected parameter order in {file.name}')
        # Qiskit uses a fresh UUID for each regenerated parameter vector.
        mapped = mapped.assign_parameters(list(path.template.parameters))
    else:
        mapped = map_template(path.template, device)
        partial = file.with_suffix('.part')
        with partial.open('wb') as stream:
            qpy.dump(mapped, stream)
        partial.replace(file)
    for point in (path.start,path.stop):
        np.testing.assert_allclose(ideal(mapped.assign_parameters(point)),
                                   ideal(path.template.assign_parameters(point)), atol=1e-9,rtol=0)
    return mapped
