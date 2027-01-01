"""Tests of the covering lemma (Lemma 1) and of the example with pairs. Needs numpy. Writes covering_check.csv.   python covering_check.py

1. Random finite families (2 to 9 symbols, rank r <= 5) and random functions gamma_z with sum tau_z gamma_z = 1:
   (1/(2e)) sum tau_z F(gamma_z) <= E F(1_B) <= S and sum tau_z F(gamma_z) <= (2/beta_r) S, where E F(1_B) is computed from
   Pr(x,y in B) = exp(-1 + Y(x,y)/2), Y(x,y) = sum tau_z min(gamma_z(x), gamma_z(y)), and S by trying all sets.
2. Pairs from N = 15 labels, exact: the largest F over all graphs is attained by a threshold graph; the ratio is 3549/880.
"""
import csv, itertools, math
from fractions import Fraction as Q
import numpy as np

rng = np.random.default_rng(3)
low, up, top, sph = [], [], [], []
for trial in range(3000):
    m, r, Z = int(rng.integers(2, 10)), int(rng.integers(1, 6)), int(rng.integers(2, 7))
    w = rng.normal(size=(m, r)) * rng.exponential(size=(m, 1))**2
    w -= w.mean(0)
    r = np.linalg.matrix_rank(w)
    g = rng.random((Z, m))**rng.choice([.2, 1, 4]); g /= g.sum(0)                 # tau_z gamma_z
    tau = g.max(1); g = g / tau[:, None]
    F = lambda v: ((v @ w)**2).sum(-1)
    A = np.array(list(itertools.product([0., 1.], repeat=m))); S = F(A).max()
    Y = (tau[:, None, None] * np.minimum(g[:, :, None], g[:, None, :])).sum(0)
    EF = (np.exp(-1 + Y / 2) * (w @ w.T)).sum(); L = (tau * F(g)).sum()
    beta = math.exp(math.lgamma(r / 2) - math.lgamma((r + 1) / 2)) / math.sqrt(math.pi)
    low.append(L / (2 * math.e) / EF); up.append(EF / S); top.append(L / S); sph.append(L / S * beta / 2)
print('1.', len(up), 'families: largest [sum/(2e)] / E F(1_B)', round(max(low), 4), '; largest E F(1_B) / S', round(max(up), 4),
      '; largest sum / S', round(max(top), 4), '; largest sum / ((2/beta_r) S)', round(max(sph), 4))
assert max(low) <= 1 + 1e-9 and max(up) <= 1 + 1e-9 and max(sph) <= 1 + 1e-9

N, best = 15, 0
for flags in itertools.product((0, 1), repeat=N - 1):                               # add isolated or universal vertices one by one
    d = [0]
    for b in flags:
        d = [x + 1 for x in d] + [len(d)] if b else d + [0]
    best = max(best, N * sum(x * x for x in d) - sum(d)**2)
S = Q(best, N**2 * (N - 1)**2)
ratio = Q((N - 2)**2, 2 * N * (N - 1)) / S
print('2. N = 15 pairs: S =', S, ', ratio', ratio, '=', float(ratio), '; limit for large N: 128/27 =', 128 / 27)
assert ratio == Q(3549, 880)
csv.writer(open('covering_check.csv', 'w', newline='')).writerows([('test', 'value'), ('families', len(up)), ('largest sum/(2e)/E F(1_B)', max(low)),
    ('largest E F(1_B)/S', max(up)), ('largest sum/S', max(top)), ('largest sum/((2/beta_r)S)', max(sph)), ('ratio for pairs, N=15', str(ratio))])
