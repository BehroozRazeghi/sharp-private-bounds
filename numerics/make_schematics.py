"""Schematic figures of the extended version. Needs matplotlib.

mechanisms.pdf : randomized response on the partitions {1}|{2,3}, {1,3}|{2} and {1}|{3}|{2} of the input alphabet {1,2,3}, with the input
                 distributions P = (t, 0, 1-t) and Q = (0, t, 1-t). K(z|x) = a m if x is in the block z and K(z|x) = m otherwise, where
                 m = 1/(a+1) for two blocks and m = 1/(a+2) for three. The three values in (13) are D_f(PK||QK) for these mechanisms.
subsets.pdf    : the mechanism (56) for the family of Section VII-A (j-element subsets of {1,...,N}), diluted with the symbol 0.
                 One output for each g-element set G and one additional output *. K(G|x) = a m_G if G meets x and m_G otherwise,
                 K(*|x) = m_*, K(G|0) = m_G, K(*|0) = a m_*, with m_G = 1/(binom(N,g)(1+ap)) and m_* = p/(1+ap).

The program first verifies these statements in exact rational arithmetic.

    python make_schematics.py [output directory]
"""
import itertools, math, sys
from fractions import Fraction as F
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

OUT = Path(sys.argv[1]) if __name__ == '__main__' and len(sys.argv) > 1 else Path(__file__).resolve().parent
BLUE, ORANGE, DARK, GRAY, LIGHT = '#0b5394', '#b45309', '#1a1a1a', '#6b6b6b', '#a8a8a8'
THICK = dict(color=BLUE, lw=1.7, solid_capstyle='butt', zorder=2)          # K(z|x) = a m
THIN = dict(color=GRAY, lw=.6, ls=(0, (3, 1.6)), zorder=1)                 # K(z|x) = m
R_IN, R_OUT = .085, .06
PARTITIONS = (({1}, {2, 3}), ({1, 3}, {2}), ({1}, {3}, {2}))


def canvas(w, h):                                        # one unit is one inch
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect('equal'); ax.axis('off')
    return fig, ax


def text(ax, x, y, s, size=7.5, **k):
    k.setdefault('ha', 'center'); k.setdefault('va', 'center')
    ax.text(x, y, s, fontsize=size, **k)


def input_node(ax, x, y, label):
    ax.add_patch(Circle((x, y), R_IN, fc='white', ec=DARK, lw=.7, zorder=3)); text(ax, x, y - .004, label, size=7, zorder=4)


def output_node(ax, x, y):
    ax.add_patch(Circle((x, y), R_OUT, fc=DARK, ec=DARK, lw=.7, zorder=3))


def edge(ax, x0, y0, x1, y1, high):
    d = math.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / d, (y1 - y0) / d
    ax.plot([x0 + R_IN * ux, x1 - R_OUT * ux], [y0 + R_IN * uy, y1 - R_OUT * uy], **(THICK if high else THIN))


def key(ax, high, low):
    ax.plot([.06, .36], [.27, .27], **THICK); text(ax, .42, .27, high, size=7, ha='left')
    ax.plot([.06, .36], [.11, .11], **THIN); text(ax, .42, .11, low, size=7, ha='left')


def mechanisms():
    fig, ax = canvas(4.9, 2.0)
    y = {1: 1.42, 3: .98, 2: .54}                        # the order of the likelihood ratios P(x)/Q(x)
    text(ax, .20, 1.67, r'$P(x)$'); text(ax, .62, 1.67, r'$Q(x)$')
    for sym, (p, q) in {1: (r'$t$', r'$0$'), 3: (r'$1-t$', r'$1-t$'), 2: (r'$0$', r'$t$')}.items():
        text(ax, .20, y[sym], p); text(ax, .62, y[sym], q)
    for k, (tag, blocks) in enumerate(zip(('(a)', '(b)', '(c)'), PARTITIONS)):
        assert sorted(s for b in blocks for s in b) == [1, 2, 3]
        xi = 1.16 + 1.28 * k; xo = xi + .62
        text(ax, xi - R_IN, 1.87, tag, size=8, ha='left')
        text(ax, xi, 1.67, r'input $x$'); text(ax, xo + .10, 1.67, r'output $z$')
        for sym in y:
            input_node(ax, xi, y[sym], str(sym))
        for block in blocks:
            yo = sum(y[s] for s in block) / len(block)
            output_node(ax, xo, yo); text(ax, xo + .11, yo, r'$\{%s\}$' % ','.join(map(str, sorted(block))), ha='left')
            for sym in y:
                edge(ax, xi, y[sym], xo, yo, sym in block)
        text(ax, (xi + xo) / 2 + .05, .20, r'$m=1/(a+%d)$' % (len(blocks) - 1))
    key(ax, r'$\mathrm{\mathsf{K}}(z\,|\,x)=am$', r'$\mathrm{\mathsf{K}}(z\,|\,x)=m$')
    return fig


def subsets():
    n, cell = 12, .125
    x, v, hit, miss = {3, 6, 10}, 6, {2, 5, 10, 12}, {1, 5, 8, 11}       # G meets x in a label other than v
    assert v in x and hit & x and not miss & x and len(hit) == len(miss)
    fig, ax = canvas(4.9, 2.04)

    def strip(x0, y, g=()):
        for i in range(1, n + 1):
            ax.add_patch(Rectangle((x0 + (i - 1) * cell, y - cell / 2), cell, cell, fc=ORANGE if i in g else 'white', ec=DARK if i in g else LIGHT,
                                   lw=.5, zorder=2 if i in g else 1))
            if i in x:
                ax.add_patch(Circle((x0 + (i - .5) * cell, y), .032, fc=BLUE, ec='white', lw=.5, zorder=3))

    xl, xi, xo, xr = .12, 1.88, 2.92, 3.10
    yhead, yx, y0, yhit, ymiss, ystar = 1.92, 1.42, .74, 1.50, .98, .48
    text(ax, xi, yhead, r'input $x$'); text(ax, xo, yhead, r'output $z$')
    strip(xl, yx); input_node(ax, xi, yx, r'$x$'); input_node(ax, xi, y0, r'$0$')
    text(ax, xl, yx + .17, r'set $x$ of $j$ labels', ha='left')
    text(ax, xl + .5 * cell, yx - .14, r'$1$', size=7); text(ax, xl + (n - .5) * cell, yx - .14, r'$N$', size=7)
    text(ax, xl + (v - .5) * cell, yx - .14, r'$v$', size=7)
    text(ax, xi - .16, y0, r'symbol $0$', ha='right')
    for yy, g, label in ((yhit, hit, r'$z=G$ with $G\cap x\neq\emptyset$'), (ymiss, miss, r'$z=G$ with $G\cap x=\emptyset$')):
        output_node(ax, xo, yy); strip(xr, yy, g); text(ax, xr, yy + .17, label, ha='left')
    output_node(ax, xo, ystar); text(ax, xr, ystar, r'$z=\ast$', ha='left')
    for ya, yb, high in ((yx, yhit, True), (yx, ymiss, False), (yx, ystar, False), (y0, yhit, False), (y0, ymiss, False), (y0, ystar, True)):
        edge(ax, xi, ya, xo, yb, high)
    key(ax, r'$\mathrm{\mathsf{K}}(z\,|\,x)=am_z$', r'$\mathrm{\mathsf{K}}(z\,|\,x)=m_z$')
    ax.add_patch(Circle((1.62, .27), .032, fc=BLUE, ec='white', lw=.5)); text(ax, 1.72, .27, r'element of $x$', size=7, ha='left')
    ax.add_patch(Rectangle((1.62 - cell / 2, .11 - cell / 2), cell, cell, fc=ORANGE, ec=DARK, lw=.5))
    text(ax, 1.72, .11, r'element of $G$, $|G|=g$', size=7, ha='left')
    return fig


def check():
    """Exact verification of the statements made by the two figures and their captions."""
    a = F(7, 2)
    mu = lambda x, y: (x - y)**2 / y                     # chi^2-divergence
    for t in (F(1, 7), F(2, 3), F(1)):                   # Fig. 1: rows, and the three values in (13)
        s = (a - 1) * t; P, Q = {1: t, 2: 0, 3: 1 - t}, {1: 0, 2: t, 3: 1 - t}
        values = ((mu(1 + s, 1) + mu(a - s, a)) / (a + 1), (mu(a, a - s) + mu(1, 1 + s)) / (a + 1), (mu(1 + s, 1) + mu(1, 1 + s)) / (a + 2))
        for blocks, value in zip(PARTITIONS, values):
            m = 1 / (a + len(blocks) - 1); K = [{x: a * m if x in b else m for x in (1, 2, 3)} for b in blocks]
            assert all(sum(k[x] for k in K) == 1 for x in (1, 2, 3))
            assert sum(mu(sum(P[x] * k[x] for x in k), sum(Q[x] * k[x] for x in k)) for k in K) == value
    for n, j, g in ((6, 2, 2), (6, 3, 1), (7, 3, 2)):     # Fig. 5: rows, and the limit of I_chi2/t^2 as t -> 0
        X = [frozenset(c) for c in itertools.combinations(range(n), j)]; G = [frozenset(c) for c in itertools.combinations(range(n), g)]
        p = 1 - F(math.comb(n - g, j), math.comb(n, j)); mg, ms = 1 / (len(G) * (1 + a * p)), p / (1 + a * p)
        K = {(z, x): a * mg if z & x else mg for z in G for x in X}
        K.update({(z, 0): mg for z in G}); K.update({('*', x): ms for x in X}); K['*', 0] = a * ms
        assert all(sum(K[z, x] for z in G + ['*']) == 1 for x in X + [0])
        size = math.comb(n - 1, j - 1)                   # Pr(Z = z | V = v) - Pr(Z = z) = t D(v, z), and Pr(Z = z) -> K(z|0)
        D = {(v, z): sum(K[z, x] for x in X if v in x) / size - sum(K[z, x] for x in X) / len(X) for v in range(n) for z in G + ['*']}
        limit = sum(D[v, z]**2 / K[z, 0] for v, z in D) / n
        assert limit == (a - 1)**2 * F(g, n - g) * (1 - p)**2 / (1 + a * p)      # (a-1)^2 c S with c from (61)


if __name__ == '__main__':
    check(); print('transition probabilities, the values in (13), and the limit (61): verified')
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                         'font.size': 8, 'pdf.fonttype': 42})
    for name, draw in (('mechanisms', mechanisms), ('subsets', subsets)):
        fig = draw(); fig.savefig(OUT / (name + '.pdf')); plt.close(fig)
        print('wrote', OUT / (name + '.pdf'))
