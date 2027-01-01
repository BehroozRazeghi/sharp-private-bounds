"""factors.pdf (Fig. 3 of the extended version): factors in bounds on information, divided by (exp(eps)-1)^2/2. Needs numpy and matplotlib.

Right panel: Theorem 2 (vartheta_eps) and the lower bound (30); every value of x gives a valid lower bound, and the supremum over x is
taken over a grid. All curves are explicit formulas.   python make_figure.py [extra output file]
"""
import math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines

HERE = Path(__file__).resolve().parent
BLUE = '#0b5394'


def vartheta_eps(a):
    b, m = a - 1, np.arange(2, int(3 * math.sqrt(a)) + 12)
    return float((2 * np.exp((m - 1) * np.log1p(1 / (m - 1))) / (b + 2 * m)).max())


XG = np.geomspace(1e-6, 6, 20001)


def lower(a):
    return max((2 * a + 1) / (a * (a + 2)), 3 / (a + 3), float((2 * math.e * XG * np.exp(-2 * XG) / (1 - a * np.expm1(-XG))).max()))


def draw():
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 8,
                         'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6})
    e = np.linspace(0, 6, 601); a = np.exp(e)
    up, lo = np.array([vartheta_eps(v) for v in a]), np.array([lower(v) for v in a])
    fig, (p, q) = plt.subplots(1, 2, figsize=(4.9, 2.55), sharey=True, layout='constrained')
    GRAY = '#6b6b6b'                                              # earlier results in gray, results of the paper in blue
    p.plot(e, 2 * np.minimum(4, a**2), color=GRAY, lw=1, ls=(0, (5, 2)))
    p.plot(e, 8 / a, color=GRAY, lw=1.1, ls=(0, (1, 1.2)))
    p.plot(e, np.maximum(1 / a, 2 / (a + 2)), color=BLUE, lw=1.6)
    q.plot(e, 0 * e + 8, color=GRAY, lw=1, ls=(0, (5, 2)))
    with np.errstate(divide='ignore', invalid='ignore'):
        ravi = np.where(e > 0, 2 * a * (np.expm1(e) - e) / np.expm1(e)**2, 1.)
    q.plot(e, ravi, color=GRAY, lw=1.1, ls=(0, (1, 1.2)))
    q.plot(e, 8 / ((1 - math.exp(-2)) * (a + 3)), color=GRAY, lw=1, ls=(0, (4, 1.2, 1, 1.2)))      # implied by Ravi, Thm. 10
    band = q.fill_between(e, lo, up, color=BLUE, alpha=.25, lw=0)
    upper, = q.plot(e, up, color=BLUE, lw=1.6)
    lower_, = q.plot(e, lo, color=BLUE, lw=.8)
    for ax, t in ((p, r'$D_{\mathrm{KL}}(P\mathrm{\mathsf{K}}\|Q\mathrm{\mathsf{K}})\leq c\,\mathrm{TV}^2(P,Q)$'), (q, r'$I(V;Z)\leq c\,S$')):
        ax.set_yscale('log'); ax.set_xlim(0, 6); ax.set_ylim(.003, 14); ax.set_xticks([0, 1, 2, 3, 4, 5, 6]); ax.set_xlabel(r'$\varepsilon$')
        ax.set_yticks([.01, .1, 1, 10], ['0.01', '0.1', '1', '10']); ax.set_title(t, fontsize=8, loc='left')
    p.set_ylabel(r'$c\;/\;[(e^\varepsilon-1)^2/2]$')
    p.text(5.9, 5.3, 'Duchi et al.', color='#555555', ha='right', va='center', fontsize=7)
    p.text(3.1, .9, 'Asoodeh–Zhang', color='#555555', ha='left', va='center', fontsize=7)
    q.text(5.9, 5.3, 'Duchi et al.', color='#555555', ha='right', va='center', fontsize=7)
    q.text(5.9, 1.3, 'Ravi, Lem. 9', color='#555555', ha='right', va='center', fontsize=7)
    q.text(5.9, .33, 'from Ravi,\nThm. 10', color='#555555', ha='right', va='center', fontsize=7, linespacing=.95)
    L = matplotlib.lines.Line2D; o = dict(loc='lower left', frameon=False, fontsize=7, handlelength=1.8, borderaxespad=.3, labelspacing=.35, title_fontsize=7, alignment='left')
    p.legend([L([], [], color=BLUE, lw=1.6)], ['smallest $c$ (Theorem 1)'], **o)
    q.legend([upper, lower_, band], ['upper bound (Theorem 2)', 'lower bound', 'range of the smallest $c$'], **o)
    return fig, (e, up, lo)


if __name__ == '__main__':
    fig, g = draw()
    fig.savefig(HERE / 'factors.pdf')
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1], dpi=300)
    plt.close(fig)
    e, up, lo = g
    print('largest ratio of the two curves:', round(float((up / lo).max()), 6))
