"""Simulation of the mechanism of Theorem 3 (mean of heavy-tailed vectors) on the distributions of the lower bound.

n = 10^9 users, d in {8, 64}, q in {2, 3}, eps in {1/4, 1/2, 1, 2, 3, 4, 6, 8}; t as in the proof of the lower bound; B = max(1, Lambda^(1/(2q))).
Grid: {-B, 0, B} if a-1 <= B, otherwise 0 and +-B/2^i for 0 <= i <= ceil(log2 B).
The messages of the users of one coordinate are counts of the grid values, so one multinomial draw per coordinate is an exact simulation.
20000 repetitions per setting, seed 20261230. Needs numpy.
The results in the paper are in heavy_tail_simulation.csv. A new run writes heavy_tail_simulation_new.csv, or the file given as the
argument, and does not replace them.   python heavy_tail_simulation.py [output file]
"""
import csv, math, sys
import numpy as np

REPS, n = 20000, 10**9
OUT = sys.argv[1] if len(sys.argv) > 1 else 'heavy_tail_simulation_new.csv'
rng = np.random.default_rng(20261230)

def grid(a, B):
    if a - 1 <= B: return np.array([-B, 0., B])
    g = B / 2.**np.arange(math.ceil(math.log2(B)) + 1)
    return np.sort(np.concatenate([-g, [0.], g]))

def rounded(G, x):                                   # law on G of the random rounding of x to a neighbor, mean x
    u = np.zeros(len(G)); i = min(np.searchsorted(G, x, side='right') - 1, len(G) - 2)
    w = (x - G[i]) / (G[i + 1] - G[i]); u[i], u[i + 1] = 1 - w, w
    return u

def main():
    rows = []
    for q in (2, 3):
        for d in (8, 64):
            for eps in (.25, .5, 1., 2., 3., 4., 6., 8.):
                a = math.exp(eps)
                L = n * (a - 1)**2 / (d * math.log(2 * d) * (a + 2))
                B = max(1., L**(1 / (2 * q)))
                phi = 2 * (a - 1)**2 / (a + 1)
                t = min(1., math.sqrt(2 * d * math.log(2 * d) / (n * phi)))
                mean, x = t**(1 - 1 / q), min(t**(-1 / q), B)
                G = grid(a, B); k = len(G); m = n // d; scale = (a + k - 1) / (a - 1)
                zero, up, down = rounded(G, 0.), rounded(G, x), rounded(G, -x)
                def estimate(plus, minus, shape):
                    u = (1 - plus - minus) * zero + plus * up + minus * down
                    out = (1 + (a - 1) * u) / (a + k - 1)
                    c = rng.multinomial(m, out / out.sum(), size=shape)
                    return scale * (c @ G) / m
                e0 = np.abs(estimate(t, 0., REPS) - mean)
                e1 = np.concatenate([np.abs(estimate(t / 2, t / 2, (REPS // 10, d - 1))).max(1) for _ in range(10)])
                err = np.maximum(e0, e1); rate = L**(-(q - 1) / (2 * q))
                rows.append((q, d, eps, L, L / max(1, a - 1)**max(2, q), t, B, k, err.mean(), err.std(ddof=1) / math.sqrt(REPS), mean / 4, rate, err.mean() / rate))
    h = ('q', 'd', 'eps', 'Lambda', 'Lambda/max(1,a-1)^max(2,q) (condition: >= 1)', 't', 'B', 'size of the grid', 'mean error', 'standard error', 'lower bound of Theorem 3', 'Lambda^(-(q-1)/(2q))', 'mean error / rate')
    csv.writer(open(OUT, 'w', newline='')).writerows([h] + rows)
    R = np.array(rows); ok = R[:, 4] >= 1
    print('mean error / rate where the condition holds: from', R[ok, -1].min().round(3), 'to', R[ok, -1].max().round(3), '; largest standard error of this ratio', (R[:, 9] / R[:, 11]).max().round(4))
    print('condition on Lambda fails for (q, d, eps):', [(int(r[0]), int(r[1]), r[2]) for r in rows if r[4] < 1])
    print('grid with more than three values for (q, d, eps):', [(int(r[0]), int(r[1]), r[2]) for r in rows if r[7] > 3])

if __name__ == '__main__':
    main()
