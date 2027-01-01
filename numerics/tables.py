"""Prints Table I and Table II of the extended version. Standard library only.   python tables.py

Table I : factors c in KL(PK||QK) <= c TV(P,Q)^2 (first three rows) and in I(V;Z) <= c S, from the formulas of the paper.
          The lower bound (30) is evaluated on a grid of values of x and rounded downward; the other entries are rounded.
Table II: mean l_infinity error divided by Lambda^(-(q-1)/(2q)), read from heavy_tail_simulation.csv. An entry in
          parentheses belongs to parameters that do not satisfy condition (24).
"""
import csv, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = (.1, .5, 1., 2., 4.)


def theta(a):                                    # vartheta_eps of Theorem 2
    return max(2 * (m / (m - 1))**(m - 1) / (a - 1 + 2 * m) for m in range(2, 400))


def lower(a):                                    # the maximum in (30)
    xs = [math.exp(math.log(1e-4) + i * math.log(6e4) / 40000) for i in range(40001)]
    poisson = max(2 * math.e * x * math.exp(-2 * x) / (1 - a * math.expm1(-x)) for x in xs)
    return max((2 * a + 1) / (a * (a + 2)), 3 / (a + 3), poisson)


ROWS = (('Duchi-Jordan-Wainwright, two distributions (1)', lambda a, e: min(4, a * a) * (a - 1)**2),
        ('Asoodeh-Zhang (2), with KL <= chi^2', lambda a, e: 4 * (a - 1)**2 / a),
        ('Theorem 1, smallest constant', lambda a, e: (a - 1)**2 / 2 * max(1 / a, 2 / (a + 2))),
        ('Duchi-Jordan-Wainwright, family (3)', lambda a, e: 4 * (a - 1)**2),
        ('Ravi, Lem. 9', lambda a, e: a * (a - 1 - e)),
        ('implied by Ravi, Thm. 10', lambda a, e: 4 / (1 - math.exp(-2)) * (a - 1)**2 / (a + 3)),
        ('total mass only', lambda a, e: (a - 1)**2 / 2),
        ('closed form (4)', lambda a, e: math.e * (math.sqrt(a) - 1)**2),
        ('Theorem 2', lambda a, e: (a - 1)**2 / 2 * theta(a)),
        ('lower bound (30)', lambda a, e: (a - 1)**2 / 2 * lower(a)))


def digits(v, down=False):                       # four significant digits, at least the integer part
    k = max(3 - math.floor(math.log10(v)), 0)
    w = math.floor(v * 10**k) / 10**k if down else round(v, k)
    return '%.*f' % (k, w)


print('Table I')
print('%-48s' % 'eps' + ''.join('%10g' % e for e in EPS))
for name, f in ROWS:
    print('%-48s' % name + ''.join('%10s' % digits(f(math.exp(e), e), name.startswith('lower')) for e in EPS))

rows = list(csv.DictReader(open(os.path.join(HERE, 'heavy_tail_simulation.csv'))))
eps = sorted({float(r['eps']) for r in rows})
print('\nTable II (n = 10^9)')
print('%3s%4s' % ('q', 'd') + ''.join('%10g' % e for e in eps))
for q in (2, 3):
    for d in (8, 64):
        line = '%3d%4d' % (q, d)
        for e in eps:
            r, = [r for r in rows if (int(r['q']), int(r['d']), float(r['eps'])) == (q, d, e)]
            v = '%.3f' % float(r['mean error / rate'])
            line += '%10s' % (v if float(r['Lambda/max(1,a-1)^max(2,q) (condition: >= 1)']) >= 1 else '(' + v + ')')
        print(line)
se = max(float(r['standard error']) / float(r['Lambda^(-(q-1)/(2q))']) for r in rows)
print('largest standard error of an entry: %.4f' % se)
