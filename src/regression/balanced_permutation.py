"""Stratified permutation tails for integer scores observed as paired count histograms."""
import numpy as np
from numba import njit
from scipy.fft import rfft, irfft, next_fast_len


@njit(cache=True)
def subset_laws(pooled):
    """Count subsets by cardinality and score deficit from the best subset.

    Each row holds sorted scores from two arms, with the largest first.
    The recurrence uses the last score among the j largest as origin when
    adding one element to a subset of size j-1. Ties retain multiplicity.
    """
    rows, width = pooled.shape
    size = width // 2
    span = size * np.max(pooled[:, 0] - pooled[:, -1]) + 1
    laws = np.zeros((rows, span))
    work = np.zeros((size + 1, span))
    extent = np.zeros(size + 1, dtype=np.int64)
    for row in range(rows):
        work.fill(0.)
        extent.fill(0)
        work[0, 0] = 1.
        for i in range(width):
            minimum = max(1, size - (width - i - 1))
            for j in range(min(i + 1, size), minimum - 1, -1):
                shift = pooled[row, j-1] - pooled[row, i]
                for k in range(extent[j-1] + 1):
                    work[j, k + shift] += work[j-1, k]
                extent[j] = extent[j-1] + shift
        total = work[size].sum()
        for k in range(extent[size] + 1):
            laws[row, k] = work[size, k] / total
    return laws


def convolve_blocks(laws):
    """Multiply the conditional generating functions in a balanced tree."""
    while laws.shape[1] > 1:
        pairs = laws.shape[1] // 2
        support = 2 * laws.shape[-1] - 1
        length = next_fast_len(support, real=True)
        spectrum = rfft(laws[:, :2*pairs], n=length, axis=-1)
        product = spectrum[:, ::2] * spectrum[:, 1::2]
        combined = irfft(product, n=length, axis=-1)[..., :support]
        if laws.shape[1] % 2:
            leftover = np.zeros_like(combined[:, :1])
            leftover[:, 0, :laws.shape[-1]] = laws[:, -1]
            combined = np.concatenate((combined, leftover), axis=1)
        laws = combined
    return laws[:, 0]


def balanced_tail(counts, codes, rng, block=12):
    """Test a directional contrast, conditioning within device and balanced block.

    A uniform shuffle within each arm reconstructs random order from counts.
    Under the null, all balanced labels in each block are equiprobable given
    its pooled scores. Block sizes depend only on the requested sample size.
    """
    if not 1 <= block <= 16 or not len(counts):
        raise ValueError('Expected a positive block size up to 16 and device counts')
    rows = len(counts[0][0])
    size = int(counts[0][0][0].sum())
    if size < 1:
        raise ValueError('A permutation requires at least one shot per arm')
    blocks = (size + block - 1) // block
    base, extra = divmod(size, blocks)
    parts = []
    observed = np.zeros(rows, dtype=np.int64)
    for pair, code in zip(counts, codes, strict=True):
        if len(pair) != 2 or not np.issubdtype(code.dtype, np.integer) or np.max(np.abs(code)) > 8:
            raise ValueError('Expected two arms with integer scores between -8 and 8')
        arms = []
        for arm in pair:
            if (arm.shape != (rows, len(code)) or not np.issubdtype(arm.dtype, np.integer)
                    or (arm < 0).any() or not (arm.sum(1) == size).all()):
                raise ValueError('Unbalanced or invalid counts')
            values = np.repeat(np.tile(code, rows), arm.ravel()).reshape(rows, size)
            arms.append(rng.permuted(values, axis=1) if blocks > 1 else values)
        observed -= arms[1].sum(1)
        parts.append(arms)
    samples = np.asarray(parts).transpose(2, 0, 1, 3)
    start = 0
    factors = []
    for width, number in ((base, blocks-extra), (base+1, extra)):
        if not number:
            continue
        stop = start + width*number
        groups = samples[..., start:stop].reshape(rows, len(codes), 2, number, width)
        pooled = groups.transpose(0, 1, 3, 2, 4).reshape(-1, 2*width)
        sorted_scores = np.ascontiguousarray(np.sort(pooled, axis=1)[:, ::-1], dtype=np.int64)
        best = sorted_scores[:, :width].sum(1).reshape(rows, -1)
        observed += best.sum(1)
        laws = subset_laws(sorted_scores).reshape(rows, len(codes)*number, -1)
        factors.append(convolve_blocks(laws))
        start = stop
    law = factors[0]
    if len(factors) == 2:
        length = next_fast_len(law.shape[1] + factors[1].shape[1] - 1, real=True)
        law = irfft(rfft(law, n=length) * rfft(factors[1], n=length), n=length)
    if (law.min() < -1e-9 or np.max(np.abs(law.sum(1)-1)) > 1e-9
            or np.any(observed < 0) or np.any(observed >= law.shape[1])):
        raise ArithmeticError('Invalid balanced permutation law')
    mass = (law * (np.arange(law.shape[1]) <= observed[:, None])).sum(1)
    return np.clip(mass + 1e-11, 0., 1.)
