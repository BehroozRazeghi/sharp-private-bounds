"""Numerical test of Theorem 1 (largest f-divergence after an eps-LDP channel when TV(P,Q) = t).

1. Three symbols, P = (t,0,1-t), Q = (0,t,1-t): the linear program over all staircase channels must give exactly the formula.
2. Random pairs on 2 to 7 symbols: the optimum of the linear program must not exceed the formula.
The program stops with an error if one of the two conditions is violated by more than 1e-6 (relative).
Needs numpy and scipy. Writes theorem1_check.csv.   python theorem1_check.py
"""
import csv, itertools, math
import numpy as np
from scipy.optimize import linprog

F = {'chi2': lambda x, y: (x - y)**2 / y,
     'KL': lambda x, y: x * np.log(x / y) - x + y,
     'reverse KL': lambda x, y: y * np.log(y / x) - y + x,
     'Hellinger^2': lambda x, y: (np.sqrt(x) - np.sqrt(y))**2,
     'hockey-stick 1.5': lambda x, y: np.maximum(x - 1.5 * y, 0) }


def formula(mu, a, t):
    s = (a - 1) * t
    return max((mu(1 + s, 1.) + mu(a - s, a)) / (a + 1), (mu(a, a - s) + mu(1., 1 + s)) / (a + 1), (mu(1 + s, 1.) + mu(1., 1 + s) + mu(a - s, a - s)) / (a + 2))


def program(mu, a, p, q, unit):
    """optimum over all staircase channels, in multiples of unit (which keeps the solver's tolerance relative)"""
    A = np.array(list(itertools.product([0., 1.], repeat=len(p)))).T
    U = 1 + (a - 1) * A
    r = linprog(-mu(p @ U, q @ U) / unit, A_eq=U, b_eq=np.ones(len(p)), bounds=(0, None), method='highs')
    assert r.status == 0
    return -r.fun


rows = []
for name, mu in F.items():
    exact = random = 0.
    n = 0
    for eps in (.1, .5, math.log(2), 1., 2., 4., 6.):
        a = math.exp(eps)
        for t in (.001, .01, .1, .2, .3, .4, .5, .7, .9, 1.):
            v = formula(mu, a, t)
            if v > 0:                                                    # the hockey-stick divergence is zero for small t
                exact = max(exact, abs(program(mu, a, np.array([t, 0, 1 - t]), np.array([0, t, 1 - t]), v) - 1))
    rng = np.random.default_rng(1)
    for trial in range(400):
        m = int(rng.integers(2, 8)); a = math.exp(rng.uniform(.05, 6))
        p, q = rng.dirichlet(np.full(m, rng.choice([.3, 1., 3.])), 2)
        t = .5 * np.abs(p - q).sum(); v = formula(mu, a, t)
        if v > 0:
            random = max(random, program(mu, a, p, q, v)); n += 1
    rows.append((name, exact, random, n))
    assert exact <= 1e-6 and random <= 1 + 1e-6, name
    print(f'{name:17s} worst pair: largest relative difference {exact:.1e};  {n} random pairs: largest optimum / formula {random:.4f}')
csv.writer(open('theorem1_check.csv', 'w', newline='')).writerows([('divergence', 'max relative difference at the worst pair', 'max optimum/formula over random pairs', 'random pairs')] + rows)
