"""Numerical tests of three results of other authors that the paper quotes.  No statement of the paper depends on this program.

1. Ghazi, Nasser, Calmon, Issa, Cor. 3.2(1): for two distributions on k symbols and every f-divergence, randomized response on
   a partition into blocks that are contiguous in the order of the likelihood ratio is optimal among eps-LDP mechanisms.
2. Ravi, Thm. 10 with Prop. 6(c), as used in Section V-C: the largest I(V;Z) over eps-LDP mechanisms is at most 2/(1 - e^-2) times
   the largest value over randomized response on partitions.
3. Ravi, Lem. 9, in the form I(V;Z) <= e^eps (e^eps - 1 - eps) S.

The optimum over all eps-LDP mechanisms is computed by a linear program over staircase mechanisms (Kairouz, Oh, Viswanath).
"""
import itertools
import math
import sys

import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(20261231)
F = {'KL': lambda u, v: u * np.log(u / v), 'chi2': lambda u, v: (u - v)**2 / v, 'Hellinger': lambda u, v: (np.sqrt(u) - np.sqrt(v))**2,
     'hockey-stick 1.5': lambda u, v: np.maximum(u - 1.5 * v, 0)}


def staircase(k):                              # indicator vectors of the nonempty high sets
    return ((np.arange(1, 2**k)[:, None] >> np.arange(k)) & 1).astype(float)


def lp(val, H, a):                             # max sum_y theta_y val_y subject to sum_y theta_y (1 + (a-1) H_y(i)) = 1 for all i
    c = val.max()
    if c <= 0:
        return 0.
    s = linprog(-val / c, A_eq=(1 + (a - 1) * H).T, b_eq=np.ones(H.shape[1]), bounds=(0, None), method='highs'); assert s.status == 0
    return -s.fun * c


def partitions(items):                         # all partitions of a list into nonempty blocks
    if len(items) == 1:
        yield [items]; return
    for p in partitions(items[1:]):
        for i in range(len(p)):
            yield p[:i] + [[items[0]] + p[i]] + p[i + 1:]
        yield [[items[0]]] + p


bad = []
# ---------------------------------------------------------------- 1
worst = 0
for trial in range(600):
    k = int(rng.integers(3, 7)); p = rng.dirichlet(np.ones(k)); q = rng.dirichlet(np.ones(k)); a = math.exp(rng.uniform(.1, 4)); H = staircase(k)
    order = np.argsort(p / q)
    for name, f in F.items():
        opt = lp(f(1 + (a - 1) * H @ p, 1 + (a - 1) * H @ q), H, a)
        spr = 0
        for cuts in itertools.product((0, 1), repeat=k - 1):                 # contiguous partitions of the sorted symbols
            blocks = np.split(order, [i + 1 for i, c in enumerate(cuts) if c]); s = len(blocks)
            spr = max(spr, sum(f(1 + (a - 1) * p[b].sum(), 1 + (a - 1) * q[b].sum()) for b in blocks) / (a - 1 + s))
        worst = max(worst, abs(opt - spr) / max(opt, spr, 1e-300))
print('1. Ghazi et al., Cor. 3.2: 600 pairs, 4 divergences, largest relative difference of the optimum and the best contiguous partition = %.1e' % worst)
if worst > 1e-7:
    bad.append(1)

# ---------------------------------------------------------------- 2 and 3
r2, r3 = 0, 0
unit = [(N, e) for N in (4, 5, 6, 7) for e in (1., 2., 3., 4.)]                # N diluted unit masses, as in the proof of Theorem 2(b)
for trial in range(400 + len(unit)):
    if trial < 400:
        N = int(rng.integers(2, 5)); k = int(rng.integers(3, 6)); P = rng.dirichlet(np.ones(k) * rng.choice([.3, 1, 3]), size=N); pi = rng.dirichlet(2 * np.ones(N))
        if trial % 4 == 0:                     # diluted family
            t = 10**rng.uniform(-3, -1); P = np.hstack([np.full((N, 1), 1 - t), t * P]); k += 1
        e = rng.uniform(.1, 4)
    else:
        N, e = unit[trial - 400]; k = N + 1; P = np.hstack([np.full((N, 1), .99), .01 * np.eye(N)]); pi = np.full(N, 1 / N)
    a = math.exp(e); H = staircase(k); bar = pi @ P
    R = 1 + (a - 1) * H @ P.T; m = R @ pi; val = (R * np.log(R / m[:, None])) @ pi
    opt = lp(val, H, a)
    S = (((H @ (P - bar).T)**2) @ pi).max()
    rr = 0
    for part in partitions(list(range(k))):
        Hb = np.zeros((len(part), k))
        for i, b in enumerate(part):
            Hb[i, b] = 1
        Rb = 1 + (a - 1) * Hb @ P.T; mb = Rb @ pi; rr = max(rr, float(((Rb * np.log(Rb / mb[:, None])) @ pi).sum()) / (a - 1 + len(part)))
    r2 = max(r2, opt / rr); r3 = max(r3, opt / (a * (a - 1 - e) * S))
print('2. Ravi, Thm. 10 and Prop. 6(c): 416 families, largest optimum / best partition = %.4f; bound 2/(1 - e^-2) = %.4f' % (r2, 2 / (1 - math.exp(-2))))
print('3. Ravi, Lem. 9: largest optimum / (e^eps (e^eps - 1 - eps) S) = %.4f; bound 1' % r3)
if r2 > 2 / (1 - math.exp(-2)) or r3 > 1:
    bad.append(2)
print('FAILED' if bad else 'NO COUNTEREXAMPLE FOUND'); sys.exit(1 if bad else 0)
