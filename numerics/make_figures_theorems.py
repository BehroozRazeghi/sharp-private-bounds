"""Figures for Theorem 1 and Theorem 4 of the extended version. Needs numpy and matplotlib. All curves are explicit formulas.

pairwise.pdf : supremum of the chi^2-divergence (left) and of the KL divergence (right) from (13), as a function of t = TV(P,Q), divided by kappa t^2 and
               kappa t^2/2, together with the bound (2) of Asoodeh and Zhang (for KL combined with KL <= log(1 + chi^2)).
poisson.pdf  : E|W|/(E W^2)^(1/2) for a centered Poisson random variable W as a function of its mean m, 2 m^(n+1/2) exp(-m)/n!, n = floor(m).

    python make_figures_theorems.py [output directory]      the program first checks the formulas and stops if a check fails
"""
import math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.legend_handler
import matplotlib.lines
import matplotlib.ticker

OUT = Path(sys.argv[1]) if __name__ == '__main__' and len(sys.argv) > 1 else Path(__file__).resolve().parent
DARK, MID = '#1a1a1a', '#6b6b6b'
EPS = ((1, '#0b5394'), (2, '#b45309'), (4, '#3f7d3a'))


def kappa(a):
    return (a - 1)**2 * max(1 / a, 2 / (a + 2))


def largest(t, a, mu):                                    # the maximum of the three values in (13)
    s = (a - 1) * t
    return np.maximum.reduce([(mu(1 + s, 1.) + mu(a - s, a)) / (a + 1), (mu(a, a - s) + mu(1., 1 + s)) / (a + 1), (mu(1 + s, 1.) + mu(1., 1 + s)) / (a + 2)])


def chi(x, y): return (x - y)**2 / y
def kl(x, y): return x * np.log(x / y)


def earlier(t, a, mu):                                    # bound (2), for KL combined with KL <= log(1 + chi^2)
    b = (a - 1)**2 / a * np.minimum(4 * t**2, t)
    return b if mu is chi else np.log1p(b)


def ratio(m):                                             # E|Pi - m| / sqrt(m) for Pi Poisson with mean m
    n = np.floor(m); lg = np.array([math.lgamma(v + 1) for v in np.atleast_1d(n)]).reshape(np.shape(m))
    return 2 * np.exp((n + .5) * np.log(m) - m - lg)


# ---- checks
t = np.geomspace(1e-3, 1, 1201)
for e, _ in EPS:
    a = math.exp(e)
    closed = (a - 1)**2 * t**2 * np.maximum(1 / a, (1 + 1 / (1 + (a - 1) * t)) / (a + 2))
    assert np.allclose(largest(t, a, chi), closed, rtol=1e-9)                                        # (14)
    assert (largest(t, a, chi) <= kappa(a) * t**2 * (1 + 1e-9)).all() and (largest(t, a, kl) <= kappa(a) * t**2 / 2 * (1 + 1e-9)).all()
    assert all((largest(t, a, mu) <= earlier(t, a, mu) * (1 + 1e-9)).all() for mu in (chi, kl))      # (2)
    assert abs(largest(1., a, chi) / ((a - 1)**2 / a) - 1) < 1e-12                                   # (2) is attained at t = 1
    assert abs(largest(1e-3, a, kl) / (kappa(a) * 1e-6 / 2) - 1) < .05
for m in (.1, .5, .9, 1., 1.5, 2.7, 5., 7.5):
    p, tot = math.exp(-m), 0.
    for k in range(200):
        tot += abs(k - m) * p; p *= m / (k + 1)
    assert abs(tot / math.sqrt(m) - ratio(np.array(m))) < 1e-12
g = np.linspace(1e-4, 60, 600001); r = ratio(g); i = r.argmax()
assert abs(g[i] - .5) < 2e-4 and r.max() <= math.sqrt(2 / math.e) + 1e-12
print('largest value %.6f at mean %.4f; sqrt(2/e) = %.6f, sqrt(2/pi) = %.6f' % (r.max(), g[i], math.sqrt(2 / math.e), math.sqrt(2 / math.pi)))
print('values at 1, 3/2, 2, 5/2:', [round(float(ratio(np.array(v))), 4) for v in (1., 1.5, 2., 2.5)])
for e, _ in EPS:
    a = math.exp(e); print('eps = %g: at t = 1, chi^2 %.3f, KL %.3f; bound (2) at t = 1: chi^2 %.3f, KL %.3f' % (e, largest(1., a, chi) / kappa(a), 2 * largest(1., a, kl) / kappa(a), earlier(1., a, chi) / kappa(a), 2 * earlier(1., a, kl) / kappa(a)))
    x = 2 * earlier(t, a, kl) / (kappa(a) * t**2); print('         KL: bound (2) with KL <= log(1 + chi^2) is below the quadratic bound (15) for t >=', round(float(t[x < 1][0]), 3) if (x < 1).any() else 'no t')

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6})

# ---- Theorem 1: the line style shows the source, the color shows eps
def figure_pairwise():
    x = np.linspace(1e-4, 1, 4001)
    fig, ax = plt.subplots(1, 2, figsize=(4.9, 2.75), layout='constrained')
    for p, mu, c, name in ((ax[0], chi, 1., r'$\chi^2(P\mathrm{\mathsf{K}}\|Q\mathrm{\mathsf{K}})\;/\;(\kappa_\varepsilon t^2)$'), (ax[1], kl, 2., r'$D_{\mathrm{KL}}(P\mathrm{\mathsf{K}}\|Q\mathrm{\mathsf{K}})\;/\;(\kappa_\varepsilon t^2/2)$')):
        p.axhline(1, color='black', lw=1.3, ls=(0, (1, 1.4)), zorder=4)
        for e, col in EPS:
            a = math.exp(e); K = kappa(a) * x**2; ours, old = c * largest(x, a, mu) / K, c * earlier(x, a, mu) / K
            p.plot(x, ours, color=col, lw=1.5, zorder=3); p.plot(x, old, color=col, lw=1.1, ls=(0, (4, 1.8)), zorder=2)
            p.annotate(r'$\varepsilon=%d$' % e, (1, ours[-1]), xytext=(3, 0), textcoords='offset points', color=col, fontsize=7, va='center', annotation_clip=False)
            at = .015 if mu is chi else {1: .4, 2: .4, 4: .58}[e]                                   # position of the label on the dashed curve
            p.annotate(r'$\varepsilon=%d$' % e, (at, np.interp(at, x, old)), xytext=(0, 1.5) if mu is chi else (2, 1.5), textcoords='offset points', color=col, fontsize=7, va='bottom')
        p.set_yscale('log'); p.set_xlim(0, 1); p.set_xlabel(r'$t=\mathrm{TV}(P,Q)$'); p.set_ylabel(name)
        p.set_xticks([0, .25, .5, .75, 1], ['0', '0.25', '0.5', '0.75', '1'])
    ax[0].set_ylim(.42, 5.2); ax[0].set_yticks([.5, 1, 2, 5], ['0.5', '1', '2', '5']); ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_ylim(.055, 14); ax[1].set_yticks([.1, 1, 10], ['0.1', '1', '10'])
    L = matplotlib.lines.Line2D
    three = lambda **k: tuple(L([], [], color=col, **k) for _, col in EPS)
    fig.legend([three(lw=1.5), three(lw=1.1, ls=(0, (3, 1.2))), L([], [], color='black', lw=1.3, ls=(0, (1, 1.4)))],
               ['supremum (Theorem 1)', 'Asoodeh–Zhang', 'quadratic bound (Theorem 1)'], loc='outside lower center', ncols=3, frameon=False, fontsize=7, handlelength=5, columnspacing=1.8,
               handler_map={tuple: matplotlib.legend_handler.HandlerTuple(ndivide=None, pad=.35)})
    return fig


# ---- Theorem 4
def figure_poisson():
    m = np.unique(np.r_[np.linspace(1e-4, 8, 8001), np.arange(1, 9), .5])
    fig, p = plt.subplots(figsize=(3.45, 2.0), layout='constrained')
    p.axhline(math.sqrt(2 / math.e), color=DARK, lw=.8); p.axhline(math.sqrt(2 / math.pi), color=MID, lw=.9, ls=(0, (5, 2)))
    p.plot(m, ratio(m), color='#0b5394', lw=1.4); p.plot([.5], [math.sqrt(2 / math.e)], 'o', ms=3.6, color='#0b5394', zorder=5)
    p.set_xlim(0, 8); p.set_ylim(.6, .9); p.set_yticks([.6, .7, .8, .9]); p.set_xticks([0, .5, 1, 2, 3, 4, 5, 6, 7, 8], ['0', r'$\frac{1}{2}$', '1', '2', '3', '4', '5', '6', '7', '8'])
    p.set_xlabel(r'$\nu$'); p.set_ylabel(r'$\mathbb{E}|W|\,/\,(\mathbb{E}W^2)^{1/2}$')
    p.text(1.55, .838, r'$W=\Pi_\nu-\nu$', color='#0b5394', ha='left', va='center', fontsize=7)
    p.text(7.95, .8745, r'$\sqrt{2/e}\approx0.858$ (Theorem 4)', color=DARK, ha='right', va='center', fontsize=7)
    p.text(7.95, .755, r'$\sqrt{2/\pi}\approx0.798$ (Gaussian)', color='#555555', ha='right', va='center', fontsize=7)
    return fig


if __name__ == '__main__':
    for name, fig in (('pairwise', figure_pairwise()), ('poisson', figure_poisson())):
        fig.savefig(OUT / (name + '.pdf')); plt.close(fig)
