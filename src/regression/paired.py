"""Online tests for different output distributions in matched blocks. No ideal outputs here."""
import numpy as np
from scipy.special import gammaincc

BET = np.array([.04, .10, .25, .50, .85])
LOG_PLUS = np.log1p(BET)
LOG_MINUS = np.log1p(-BET)
ALPHA = .05
LOOKS = (8, 16, 32, 64, 128, 256, 512, 1024)
CAPS = (64, 256, 1024)


def pearson(a, b):
    total = a+b
    score = ((a-b)**2/np.maximum(total, 1)).sum(axis=-1)
    df = ((total > 0).sum(axis=-1)-1).clip(1)
    single = gammaincc(df/2, score/2).min(axis=-1) * a.shape[1]
    pooled = gammaincc(df.sum(axis=1)/2, score.sum(axis=1)/2)
    return single, pooled


def gamble(rng, region, a, b, shots):
    # Pair the shots uniformly inside each input and block. The overlap of
    # selected cells has the exact hypergeometric distribution given margins.
    left = (region*a).sum(axis=-1)
    right = (region*b).sum(axis=-1)
    both = rng.hypergeometric(left, shots-left, right)
    return (right-both)[...,None]*LOG_PLUS + (left-both)[...,None]*LOG_MINUS


def threshold(log_capital):
    # Mix bets for a sparse change with a product for distributed changes.
    # Under conditional exchangeability each factor 1+lambda*sign has mean 1.
    separate = np.exp(np.minimum(log_capital, 20)).mean(axis=(1,2))
    joint = np.exp(np.minimum(log_capital.sum(axis=1), 20)).mean(axis=1)
    return (separate+joint)/2 >= 1/ALPHA


def monitor(stream, rng, repetitions, inputs):
    capital = np.zeros((repetitions, inputs, len(BET)))
    a_total, b_total = 0, 0
    first = {k: np.zeros(repetitions, int) for k in ('bet','spend')}
    for t, (cap, draws, a, b) in enumerate(stream):
        if t:
            # The subset is fixed before seeing this batch.
            capital += gamble(rng, b_total > a_total, a, b, draws)
        a_total = a_total + a
        b_total = b_total + b
        single, pooled = pearson(a_total, b_total)
        for method, reject in [('bet', threshold(capital)), ('spend', np.minimum(single, pooled) < ALPHA/(2*len(LOOKS)))]:
            first[method][reject & (first[method]==0)] = cap
        if cap in CAPS:
            for method, when in first.items():
                yield method, cap, when > 0, np.where(when>0, when, cap)
            for method, result in [('pearson', single), ('pooled', pooled), ('combined', 2*np.minimum(single,pooled))]:
                yield method, cap, result < ALPHA, cap


def streams(matrices, which, rng, repetitions, schedule):
    last = 0
    for t, cap in enumerate(LOOKS):
        # A schedule specifies the common environment of consecutive blocks.
        a_device, b_device = schedule[t % len(schedule)]
        a = matrices[a_device][0,which]
        b = matrices[b_device][1,which]
        n = cap-last
        size = (repetitions, len(which))
        yield cap, n, rng.multinomial(n, a, size), rng.multinomial(n, b, size)
        last = cap
