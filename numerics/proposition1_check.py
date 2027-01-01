"""Check of Proposition 1 of the extended version (information above the range of Theorem 3).

Family (a): X = 0 with probability 1-p, otherwise X = p^(-1/q) U, U in {-1,1}^d with <v,U> = 1.   Bound: (2p/d) log(1+p e^eps), for p <= 1-1/e.
Family (b): X = U in {-1,1}^d with density 1+gamma <v,u>.                                          Bound: 2 gamma^2 eps/d.
For d = 2, 3, 4 a linear program over all staircase channels gives the largest chi-square information over all eps-LDP channels
(one variable for each set of symbols; by symmetry one constraint for the symbol 0 and one for the average of the other symbols).
Also tested: x log(B/x) <= (1-p+x) log(1+B) for 0 < x <= B, p <= 1-1/e, and the level-one inequality on random functions.
Needs numpy and scipy.   python proposition1_check.py
"""
import itertools, math
import numpy as np
from scipy.optimize import linprog

def best(d, a, p, gamma, with_zero):
    U = np.array(list(itertools.product([-1, 1], repeat=d)), float); m = len(U); k = m + with_zero
    A = ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(float)            # all sets of symbols; the last symbol is 0
    col = 1 + (a - 1) * A; f = col[:, :m]
    diff = p * gamma * (f @ U) / m                                                   # difference from the average, for v = e_j
    bar = p * f.mean(1) + ((1 - p) * col[:, m] if with_zero else 0)
    obj = (diff**2).mean(1) / bar
    rows = [f.mean(1)] + ([col[:, m]] if with_zero else [])
    scale = obj.max()
    r = linprog(-obj / scale, A_eq=np.array(rows), b_eq=np.ones(len(rows)), bounds=(0, None), method='highs')
    assert r.status == 0
    return -r.fun * scale

ra = rb = rc = 0
for d in (2, 3, 4):
    for eps in (.1, .5, 1, 2, 4, 6, 9, 12):
        a = math.exp(eps)
        for p in (1e-5, 1e-4, 1e-3, .01, .05, .2, .5, 1 - 1 / math.e):
            I = best(d, a, p, 1., 1)
            ra = max(ra, I / (2 * p / d * math.log1p(p * a)))
        for gamma in (.05, .5, 1.):
            rb = max(rb, best(d, a, 1., gamma, 0) / (2 * gamma**2 * eps / d))
print('largest chi-square information / bound: family (a) %.4f, family (b) %.4f (both must be <= 1)' % (ra, rb))
assert max(ra, rb) <= 1 + 1e-6

w = -1
for B in np.logspace(-6, 8, 600):
    x = B * np.logspace(-8, 0, 4000)
    for p in (1e-6, .1, .3, .5, 1 - 1 / math.e):
        w = max(w, (x * np.log(B / x) / ((1 - p + x) * np.log1p(B))).max())
print('largest ratio of the two sides of x log(B/x) <= (1-p+x) log(1+B): %.6f' % w)
assert w <= 1 + 1e-9
rng = np.random.default_rng(1); w = 0
for d in range(1, 11):
    U = np.array(list(itertools.product([-1, 1], repeat=d)), float)
    for i in range(400):
        f = (rng.random(len(U)) if i % 3 == 0 else (rng.random(len(U)) < rng.random()) * 1. if i % 3 == 1 else (U @ np.abs(rng.standard_normal(d)) > rng.uniform(-1, 3) * math.sqrt(d)) * 1.)
        v = f.mean()
        if 0 < v < 1: w = max(w, ((f @ U / len(U))**2).sum() / (2 * v * v * math.log(1 / v)))
print('largest ratio of the two sides of the level-one inequality: %.4f' % w)
assert w <= 1 + 1e-9
