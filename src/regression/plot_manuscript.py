"""Draw the paper's vector figures from archived observations and analytic identities."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'regression' / 'release_catalog'
RESULTS = ROOT / 'results' / 'regression' / 'release_catalog'
FIGURES = RESULTS / 'figures'
INK, BLUE, ORANGE = '#1d3043', '#006698', '#af4912'
GRID, TICK = '#d6dfe4', '#627584'
WIDTH = 3.50


def chart(height, widths=(1,), gap=.16):
    fig, axes = plt.subplots(1, len(widths), squeeze=False, figsize=(WIDTH, height),
                             gridspec_kw={'width_ratios': widths, 'wspace': gap})
    for ax in axes[0]:
        ax.grid(axis='y', linewidth=.5, color=GRID)
        ax.tick_params(length=2.2, pad=2.8, color=TICK)
    return fig, *axes[0]


def save(fig, name):
    fig.savefig(FIGURES / (name + '.pdf'), metadata={'CreationDate': None})
    fig.savefig(FIGURES / (name + '.svg'))
    plt.close(fig)


def router_histograms():
    catalog = json.loads((DATA / 'public_chain_full.json').read_text(encoding='utf-8'))
    histograms = {}
    for key in ['current', '2.6.2']:
        row, = [r for r in catalog[key] if r['fix'] == 'router' and r['value'] == .3]
        values = np.asarray(row['histograms'][0])
        np.testing.assert_allclose(values.sum(), 1.)
        histograms[row['version']] = values
    return histograms


def router(histograms):
    fig, ax = chart(1.72)
    fig.subplots_adjust(left=.16, right=.99, bottom=.25, top=.96)
    for version, shift, color, fill in [('2.4.2', -.19, ORANGE, '#fbe6d6'),
                                         ('2.6.2', .19, BLUE, BLUE)]:
        values = histograms[version]
        x = np.arange(len(values)) + shift
        ax.bar(x, values, width=.31, color=fill, edgecolor=color, lw=.85,
               label='Qiskit ' + version)
        peak = values.argmax()
        ax.annotate(f'{values[peak]:.3f}', (x[peak], values[peak]), xytext=(2 if shift < 0 else -2, 4),
                    textcoords='offset points', ha='center', color=color, weight='bold')
    ax.set(xticks=range(8), xlabel='Three-bit output (integer)', ylabel='Probability',
           xlim=(-.61, 7.58), ylim=(0, .45), yticks=np.arange(5) / 10)
    ax.legend(loc='upper right', borderaxespad=.08)
    save(fig, 'routing')


def contrast():
    catalog = json.loads((DATA / 'full_Qiskit_router_jakarta.json').read_text(encoding='utf-8'))
    records = [row for row in catalog['entries'] if row['meta']['flag']
               and row['meta']['basis'] == 'X' and row['meta']['value'] <= .6]
    angles = [row['meta']['value'] for row in records]
    np.testing.assert_allclose(angles, [.01, .05, .1, .3, .6])
    # The router binds x and 2x. The X contrast depends on their half difference and midpoint.
    def separations(x):
        reflected = np.ones_like(x) / np.sqrt(2)
        shift = np.abs(np.sin(1.5 * x)) * reflected
        return {'direct': np.abs(np.sin(x / 2)) * shift, 'plain': shift, 'reflected': reflected}

    fig, ax = chart(2.01)
    fig.subplots_adjust(left=.176, right=.975, bottom=.236, top=.94)
    ax.set(xscale='log', yscale='log')
    x = np.geomspace(min(angles), max(angles), 300)
    curves = separations(x)
    for branch, label, pos, color, marker, ls in [
            ('reflected', 'Reflection', (.011, 1.19), BLUE, 'o', '-'),
            ('plain', 'Shift', (.013, .036), ORANGE, 's', '--'),
            ('direct', 'Direct', (.142, .0017), INK, '^', ':')]:
        values = [row['meta']['tv'] / row['choices'][branch]['scale'] for row in records]
        np.testing.assert_allclose(values, separations(np.array(angles))[branch], rtol=1e-9)
        ax.plot(x, curves[branch], lw=1.4, ls=ls, color=color)
        ax.plot(angles, values, ls='none', marker=marker, color=color, ms=3.5,
                mec='white', mew=.45)
        ax.text(*pos, label, color=color, weight='bold')
    ax.set(xlim=(.0089, .668), ylim=(3e-5, 3.8), xlabel='Router phase (radians)',
           ylabel='Total variation distance')
    ax.set_xticks(angles, ['0.01', '0.05', '0.10', '0.30', '0.60'])
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ['10⁻⁴', '10⁻³', '10⁻²', '10⁻¹', '1'],
                  fontfamily='DejaVu Sans', fontsize=7.8)
    ax.minorticks_off()
    save(fig, 'contrast')


def interpolation(histograms):
    # Compute the reference and half-bin histogram of the public two-qubit example.
    bins = 8
    phase = .3
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    unitary = np.exp(1j * phase) * np.kron(hadamard, np.eye(2))[[0, 1, 3, 2]]
    powers = np.stack([np.linalg.matrix_power(unitary, k)[:, 0] for k in range(bins)])
    nodes = np.arange(2 * bins) * np.pi / bins
    amplitudes = np.exp(-1j * np.outer(nodes, np.arange(bins))) @ powers / bins
    samples = np.sum(np.abs(amplitudes)**2, axis=1)
    np.testing.assert_allclose(samples[::2], histograms['2.6.2'], atol=1e-13, rtol=0)

    def predict(bin_positions):
        offsets = np.subtract.outer(bin_positions * 2 * np.pi / bins, nodes)
        frequencies = np.arange(1 - bins, bins)
        kernel = np.cos(offsets[..., None] * frequencies).sum(axis=-1) / (2 * bins)
        return kernel @ samples

    targets = np.arange(bins) - phase * bins / (2 * np.pi)
    np.testing.assert_allclose(predict(targets), histograms['2.4.2'], atol=1e-13, rtol=0)
    fig, ax = chart(1.86)
    fig.subplots_adjust(left=.16, right=.98, bottom=.235, top=.84)
    x = np.linspace(-1.1, 2.1, 501)
    ax.plot(x, predict(x), color=INK, lw=1.2)
    for shift, name, marker, color, face in [(0, 'Reference', 'o', BLUE, BLUE),
                                            (.5, 'Half step', 's', INK, 'white')]:
        sites = np.arange(-1, 3) + shift
        indices = (2 * sites).astype(int) % (2 * bins)
        ax.plot(sites, samples[indices], color=color, ls='none', marker=marker,
                mfc=face, ms=4.5, mew=1, label=name)
    for code, pos in enumerate(targets[:2]):
        y = predict(np.array([pos]))[0]
        ax.vlines(pos, 0, y, lw=.9, ls='--', color=ORANGE)
        ax.annotate('Output ' + str(code), (pos, .153), xytext=(4, 0),
                    textcoords='offset points', color=ORANGE, weight='bold')
    ax.plot(targets[:2], predict(targets[:2]), color=ORANGE, ls='none', marker='D',
            ms=5.5, mec='white', mew=.65, label='Prediction')
    ax.set(xticks=[-1, 0, 1, 2], xlabel='Position on the reference grid (bins)',
           ylabel='Probability', xlim=(-1.1, 2.1), ylim=(0, .47), yticks=np.arange(5)/10)
    ax.legend(loc='lower center', bbox_to_anchor=(.49, 1), ncol=3, borderaxespad=0)
    save(fig, 'interpolation')


def precision():
    data = pd.read_csv(RESULTS / 'angular_sensitivity_full.csv')
    data = data[data.panel == 'historical']
    fig, ax = chart(1.67)
    fig.subplots_adjust(left=.146, right=.965, bottom=.26, top=.827)
    ax.grid(False)
    ax.grid(axis='x', lw=.5, color=GRID)
    for step, name, color, marker, lift in [(1/32, 'Any switch', BLUE, 'o', .15),
                                           (1/8, 'At least 1/8 turn', ORANGE, 's', -.15)]:
        rows = data[data.threshold == step].sort_values('precision')
        assert list(rows.precision) == [2, 3, 5] and rows.inputs.eq(303).all()
        np.testing.assert_allclose(rows.estimate, rows.moved / rows.inputs)
        y = np.arange(2, -1, -1) + lift
        x = 100 * rows.estimate.to_numpy()
        errors = np.array([x - 100 * rows.low, 100 * rows.high - x])
        face = 'white' if marker == 's' else color
        ax.errorbar(x, y, xerr=errors, color=color, marker=marker, mfc=face,
                    label=name, ls='none', capsize=2, lw=1.1, ms=4.2)
        ax.text(100 * rows.high.iloc[-1] + 2.1, y[-1], f'{x[-1]:.1f}%',
                color=color, weight='bold', va='center')
    ax.set(ylim=(-.55, 2.5), xlim=(0, 100), xticks=np.arange(0, 101, 20),
           yticks=[2, 1, 0], yticklabels=['2', '3', '5'], ylabel='Evaluation bits',
           xlabel='Share of matched inputs (%)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1), ncol=2, borderaxespad=0)
    save(fig, 'precision')


def localization():
    runs = pd.read_csv(RESULTS / 'placed_runs_full.csv.gz', usecols=[
        'panel', 'mode', 'branch', 'merged', 'n', 'policy', 'exact', 'shots'])
    runs = runs[(runs.panel == 'full') & (runs['mode'] == 'released')
                & runs.merged & (runs.branch == 'reflected')]
    groups = runs.groupby(['n', 'policy'])
    assert groups.size().eq(17920).all()
    exact = groups.exact.sum().unstack()
    costs = groups.shots.mean().unstack()
    net = exact.adaptive - exact.fixed
    saved = 100 * (1 - costs.adaptive / costs.fixed)
    assert list(net.index) == [16, 32, 64, 128]

    fig, accuracy, cost = chart(1.78, (1, 1), gap=.20)
    fig.subplots_adjust(left=.16, right=.958, bottom=.16, top=.827)
    rows = np.arange(4)[::-1]
    for ax, title, values, ticks, color, marker, fmt in [
            (accuracy, 'Extra recoveries', net, [0, 100, 200, 300, 400], BLUE, 'o', 'd'),
            (cost, 'Shots saved (%)', saved, [0, 25, 50, 75, 100], ORANGE, 's', '.1f')]:
        ax.grid(False)
        ax.grid(axis='x', lw=.5, color=GRID)
        ax.set(xlim=(0, ticks[-1]), xticks=ticks, ylim=(-.55, 3.55), yticks=rows)
        ax.set_title(title, pad=5)
        ax.hlines(rows, 0, values, lw=1.55, color=color)
        ax.plot(values, rows, marker=marker, color=color, ls='none', ms=4.6)
        for value, y in zip(values, rows):
            ax.annotate(format(value, fmt), (value, y), xytext=(5, 0),
                        textcoords='offset points', va='center', color=color, weight='bold',
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': .2})
    accuracy.set_yticklabels(net.index)
    accuracy.set_ylabel('Quota per arm (shots)')
    cost.tick_params(left=False, labelleft=False)
    save(fig, 'recovery')


def pooled_gains():
    runs = pd.read_csv(RESULTS / 'blind_runs_full.csv.gz')
    runs = runs[(runs.panel == 'full') & (runs.regime == 'mixed') & (runs.quota == 8)
                & (runs.branch == 'reflected') & runs.method.isin(['pooled', 'stouffer'])]
    paired = runs.pivot(index=['fix', 'trial'], columns='method', values='exact')
    assert not paired.isna().any().any() and paired.groupby('fix').size().eq(256).all()
    totals = paired.groupby('fix').sum()
    gain = (totals.pooled - totals.stouffer).sort_values(ascending=False)
    assert list(gain.index[:2]) == ['decomposition', 'issue5308'] and len(gain) == 14
    fig, ax = chart(1.67)
    fig.subplots_adjust(left=.165, right=.976, bottom=.266, top=.936)
    ranks = np.arange(len(gain) + 1)
    cumulative = np.r_[0, gain.cumsum()]
    ax.plot(ranks, ranks * gain.mean(), ls='--', lw=1, color=TICK)
    ax.plot(ranks, cumulative, color=BLUE, marker='o', ms=4, lw=1.4, mew=.4, mec='white')
    ax.text(9.4, 115, 'Equal gain per repair', ha='center', va='center', color=INK,
            rotation=19, bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': .3})
    for count, offset in [(1, (11, -10)), (2, (-5, 7)), (14, (0, 6))]:
        ax.annotate(str(cumulative[count]), (count, cumulative[count]), xytext=offset,
                    textcoords='offset points', ha='center', weight='bold', color=BLUE)
    ax.set(xticks=[0, 1, 2, 4, 6, 8, 10, 12, 14], xlim=(0, 14.75), yticks=[0, 80, 160, 240],
           ylim=(0, 292), xlabel='Repairs included, largest gain first', ylabel='Extra recoveries')
    save(fig, 'pooling')


def noise():
    data = pd.read_csv(RESULTS / 'native_full.csv')
    data = data[data.cap == 7680]
    fig, complete, decoder = chart(1.94, (1, 1.85), gap=.18)
    fig.subplots_adjust(left=.145, right=.968, bottom=.225, top=.745)
    for regime, title, ax in [('complete', 'Full circuit', complete),
                              ('decoder', 'Decoder and readout', decoder)]:
        subset = data[data.noise == regime]
        for method, name, color, marker, ls in [('bounded', 'Local fit', BLUE, 'o', '-'),
                ('fourier', 'Fourier', ORANGE, 's', '--'), ('direct', 'Direct', INK, '^', ':')]:
            group = subset[subset.method == method].groupby('width')[['unique','certified']].sum()
            ax.plot(group.index, 100 * group.certified / group.unique,
                    color=color, marker=marker, lw=1.35, ls=ls, ms=4.4,
                    mfc='white' if method == 'fourier' else color, label=name)
        ax.margins(x=.105 if ax is decoder else .18)
        ax.set(ylim=(-3, 82), yticks=range(0, 81, 20), xticks=sorted(subset.width.unique()))
        ax.set_title(title, pad=4)
    decoder.spines['left'].set_visible(False)
    decoder.tick_params(left=False, labelleft=False)
    complete.set_ylabel('Pairs certified (%)')
    fig.legend(*complete.get_legend_handles_labels(), loc='upper center', ncol=3,
               borderaxespad=.12)
    fig.text(.55, .035, 'Work qubits', ha='center')
    save(fig, 'noise')


if __name__ == '__main__':
    mpl.rcParams.update({
        'font.family': 'Arial', 'font.size': 8.3, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65,
        'axes.axisbelow': True, 'axes.edgecolor': TICK, 'axes.labelcolor': INK,
        'axes.labelpad': 2.5, 'axes.titlesize': 8.3, 'axes.titleweight': 'bold',
        'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
        'legend.frameon': False, 'legend.fontsize': 8.2, 'legend.handlelength': 1.6,
        'legend.columnspacing': 1.2, 'legend.handletextpad': .45,
    })
    FIGURES.mkdir(exist_ok=True)
    distributions = router_histograms()
    router(distributions)
    contrast()
    interpolation(distributions)
    precision()
    localization()
    pooled_gains()
    noise()
