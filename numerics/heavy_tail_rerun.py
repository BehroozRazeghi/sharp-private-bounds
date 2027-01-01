"""Rerun of single settings of heavy_tail_simulation.py with more repetitions and an independent seed.

The mechanism, the family and the exact simulation by multinomial counts are those of heavy_tail_simulation.py; only the number of
repetitions, the seed and the batching differ. For each setting the program writes one row of the output file:
mean error, its standard error, the rate Lambda^(-(q-1)/(2q)), their ratio and the standard error of the ratio.
With --keep FILE the errors of all repetitions are saved as a numpy array (one column per setting).

    python heavy_tail_rerun.py --reps 200000 --seed 20270101 --settings 3,64,8
"""
import argparse, csv, math
import numpy as np

n = 10**9


def grid(a, B):
    if a - 1 <= B: return np.array([-B, 0., B])
    g = B / 2.**np.arange(math.ceil(math.log2(B)) + 1)
    return np.sort(np.concatenate([-g, [0.], g]))


def rounded(G, x):                                   # law on G of the random rounding of x to a neighbor, mean x
    u = np.zeros(len(G)); i = min(np.searchsorted(G, x, side='right') - 1, len(G) - 2)
    w = (x - G[i]) / (G[i + 1] - G[i]); u[i], u[i + 1] = 1 - w, w
    return u


def setting(q, d, eps, reps, rng, batch=20000):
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

    err = []
    for start in range(0, reps, batch):
        b = min(batch, reps - start)
        e0 = np.abs(estimate(t, 0., b) - mean)                          # the coordinate of the hypothesis
        e1 = np.abs(estimate(t / 2, t / 2, (b, d - 1))).max(1)          # the other d - 1 coordinates
        err.append(np.maximum(e0, e1))
    err = np.concatenate(err); rate = L**(-(q - 1) / (2 * q))
    row = (q, d, eps, reps, L, L / max(1, a - 1)**max(2, q), k, err.mean(), err.std(ddof=1) / math.sqrt(reps), rate, err.mean() / rate,
           err.std(ddof=1) / math.sqrt(reps) / rate)
    return row, err


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--reps', type=int, default=200000)
    p.add_argument('--seed', type=int, default=20270101)
    p.add_argument('--settings', nargs='+', default=['3,64,8'], help='q,d,eps')
    p.add_argument('--out', default='heavy_tail_rerun_new.csv')   # heavy_tail_rerun.csv contains the archived results
    p.add_argument('--keep', default=None)
    A = p.parse_args()
    rng = np.random.default_rng(A.seed)
    rows, errs = [], []
    for s in A.settings:
        q, d, eps = s.split(',')
        row, err = setting(int(q), int(d), float(eps), A.reps, rng)
        rows.append(row + (A.seed,)); errs.append(err)
        print('q = %s, d = %s, eps = %s: %d repetitions, mean error / rate = %.6f, standard error %.6f; condition on Lambda %s'
              % (q, d, eps, A.reps, row[10], row[11], 'holds' if row[5] >= 1 else 'is violated'))
    h = ('q', 'd', 'eps', 'repetitions', 'Lambda', 'Lambda/max(1,a-1)^max(2,q) (condition: >= 1)', 'size of the grid', 'mean error', 'standard error',
         'Lambda^(-(q-1)/(2q))', 'mean error / rate', 'standard error of the ratio', 'seed')
    csv.writer(open(A.out, 'w', newline='')).writerows([h] + rows)
    if A.keep:
        try:
            np.save(A.keep, np.stack(errs, 1))
        except OSError as e:
            print('could not save the repetitions:', e)
