"""Check of the numerical statements in the proof of Theorem 4.

Part 1 uses exact rational arithmetic (fractions.Fraction) and checks the numerical
inequalities of the proof as printed (29 checks). The formulas are entered by hand.
Part 2 uses floating-point arithmetic (2 checks) and tests the moment identities (Lemma 3,
without the maximizer conditions) and the bound (89) on random infinitely divisible laws. The program checks arithmetic, not the
probabilistic arguments, and the proof does not depend on it.

Python 3.9 or newer, standard library only. Usage: python check_theorem4.py
"""
from fractions import Fraction as F
import math
import random

CHECKS = []


def check(name, ok):
    CHECKS.append(bool(ok))
    print(("ok    " if ok else "FAIL  ") + name)


# ---------- rational enclosures ----------
def exp_bounds(x, terms=30):
    """Rational lower and upper bounds on exp(-x) for 0 <= x <= 1 (alternating series)."""
    s, t, partial = F(0), F(1), []
    for k in range(terms):
        s += t
        partial.append(s)
        t = -t * x / (k + 1)
    return min(partial[-2:]), max(partial[-2:])


# ---------- polynomials: lists of coefficients, constant term first ----------
def add(*ps):
    n = max(map(len, ps))
    return [sum((p[i] for p in ps if i < len(p)), F(0)) for i in range(n)]


def mul(p, q):
    r = [F(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            r[i + j] += a * b
    return r


def sc(c, p):
    return [F(c) * a for a in p]


def compose_affine(p, a, b):
    """p(a + b s) as a polynomial in s."""
    r = [F(0)]
    for c in reversed(p):
        r = add(mul(r, [F(a), F(b)]), [c])
    return r


def negative_on_unit_interval(p, depth=0):
    """True if p < 0 on [0,1], proved with Bernstein coefficients and bisection."""
    n = len(p) - 1
    b = [sum(F(math.comb(i, k), math.comb(n, k)) * p[k] for k in range(i + 1)) for i in range(n + 1)]
    if all(x < 0 for x in b):
        return True
    if depth > 20 or b[0] >= 0 or b[-1] >= 0:
        return False
    half = F(1, 2)
    return (negative_on_unit_interval(compose_affine(p, 0, half), depth + 1)
            and negative_on_unit_interval(compose_affine(p, half, half), depth + 1))


D = F(5, 36)
sqrt_e_up, lam0 = F(164873, 100000), F(16488, 10000)
elo, eup = exp_bounds(F(1))              # 1/e
m2lo, m2up = exp_bounds(F(1, 2))         # exp(-1/2) = 2 m_0
print("Part 1: exact rational arithmetic")
check("sqrt(e) < 1.64873 < 1.6488", sqrt_e_up ** 2 * elo > 1 and sqrt_e_up < lam0)
check("0.30326 < m_0 < 0.30327", F(30326, 10 ** 5) < m2lo / 2 and m2up / 2 < F(30327, 10 ** 5))
check("Gaussian case: pi^(-1/2) < exp(-1/2), that is, e < pi", 1 / elo < F(314159, 10 ** 5))

# ---------- Step 1 ----------
B = [F(0), F(1)]
b, c = [F(135, 100), F(94, 100)], [F(4, 10), F(5, 10)]
bp, cp = [F(287, 100), F(-6, 10)], [F(132, 100), F(-33, 100)]
one_minus = [F(1), F(-1)]
den = [F(6), F(-4)]


def phi_bar(den, sig_num, alpha):
    """den * Phi-bar(sigma, alpha) with sigma = sig_num/den; all arguments are polynomials in beta."""
    xi = add(den, sc(-1, sig_num))                    # den * xi
    ze = add(sc(lam0 - 1, den), sig_num)              # den * zeta
    al = alpha
    rho = mul(den, sc(F(1, 8), al))
    d = den
    t = [sc(lam0 / 4, mul(d, add([F(3)], sc(2, al)))),
         sc(-2, mul(b, add(sc(F(1, 2), d), sc(F(-1, 2), mul(one_minus, xi)), rho))),
         sc(-2, mul(bp, add(sc(F(1, 2), d), sc(F(1, 2), mul(one_minus, ze)), rho))),
         mul(add(mul(b, b), sc(2, c)), add(sc(F(1, 2), xi), sc(F(-1, 4), mul(d, one_minus)))),
         mul(add(mul(bp, bp), sc(2, cp)), add(sc(F(1, 2), ze), sc(F(1, 4), mul(d, one_minus)))),
         sc(-1, mul(d, mul(b, c))), sc(-1, mul(d, mul(bp, cp))),
         mul(mul(c, c), xi), mul(mul(cp, cp), ze)]
    return add(*t)


sq = mul(one_minus, one_minus)
values = [phi_bar([F(1)], [F(0)], sq), phi_bar(den, [F(0), F(0), F(1)], sq), phi_bar(den, B, one_minus)]
printed = [[F(-6, 1000), F(-83, 100), F(46, 100), F(3, 100)],
           [F(-11, 1000), F(-421, 100), F(610, 100), F(-222, 100)],
           [F(-11, 1000), F(-428, 100), F(574, 100), F(-163, 100)]]
for i, (p, q) in enumerate(zip(values, printed), 1):
    ps = compose_affine(p, D, 1 - D)
    print("      value %d in s:" % i, [round(float(x), 5) for x in ps])
    qq = q + [F(0)] * (len(ps) - len(q))
    check("(79), line %d: every coefficient is at most the printed one" % i, all(x <= y for x, y in zip(ps, qq)))
    check("(79), line %d: the unrounded polynomial is negative on [0,1]" % i, negative_on_unit_interval(ps))
    check("(79), line %d: the printed polynomial is negative on [0,1]" % i, negative_on_unit_interval(q))
check("coefficient of alpha is -0.2306 - 0.085 beta",
      add([lam0 / 2], sc(F(-1, 4), add(b, bp)))[:2] == [F(-2306, 10 ** 4), F(-85, 1000)])
check("b, b', c' > 0 on [0,1]", all(p[0] > 0 and sum(p) > 0 for p in (b, bp, cp)))

# ---------- Step 2 ----------
p = add([F(776, 100) * (sqrt_e_up - 1) - F(38, 10) - F(124, 100)],
        [F(0), F(776, 1100) - 1, F(3 * 776, 1100), F(776, 1100)])
check("bound 1.24 on the right-hand side for negative y", negative_on_unit_interval(compose_affine(p, 0, D)))
g = lambda y: y ** 3 - F(48, 10) * y ** 2 + F(576, 100) * y
check("values at y = 0.28 and y = 1 exceed 1.25", g(F(28, 100)) > F(125, 100) and g(F(1)) > F(125, 100))
q = lambda z: z * z * (z + 1) ** 2 - 28 * (z - 1)
z = F(145, 100)
check("(84): q(1.45) > 0.02, |q'(1.45)| < 0.3", q(z) > F(2, 100) and abs(2 * z * (z + 1) * (2 * z + 1) - 28) < F(3, 10))
check("(84): 0.02 - 0.3^2/52 > 0", F(2, 100) - F(9, 100) / 52 > 0)
check("(83): 0.99 (9/46)(11/12) >= 1/6", F(99, 100) * F(9, 46) * F(11, 12) >= F(1, 6))
check("(83): 1 - exp(-x) >= 0.99 x at the largest exponent", F(9, 46) * F(5, 18) ** 2 / 2 <= F(1, 100))
elo5, eup5 = exp_bounds(F(5, 12))
A1, A2, A3 = F(3256, 10 ** 4), F(2020, 10 ** 4), F(13461, 10 ** 4)
f0 = F(8179, 10 ** 4)
check("(1 - exp(-5/12))/(5/12) <= 0.8179", (1 - elo5) * F(12, 5) <= f0)
check("A_1, A_2, A_3", eup5 / (28 * F(5, 12) ** 3) <= A1 and f0 / (56 * F(5, 12) ** 3) <= A2
      and f0 * F(36, 25) / (56 * F(1, 64)) <= A3)
u, w = F(5, 12), F(28, 100)
lo, up = F(30326, 10 ** 5), F(30327, 10 ** 5)
f1 = add([A1 * (u - w) ** 2 / 2], sc(A2 * (w + u) ** 2 / 2, [F(1), F(-6)]), sc(A3 * (w + F(1, 4)) ** 2 / 2, [F(0), F(6)]),
         [-lo / 2, -lo * F(6, 10)])
f2 = add([A1 * (u + F(1, 6)) ** 2 / 2], sc(A2 / 32, [F(1), F(-6)]), sc(A3 * F(9, 800), [F(0), F(6)]), [-lo / 2, -lo * F(6, 10)])
f3 = add([A1 * F(3, 4)], sc(A2 * F(3, 4), [F(1), F(-6)]), sc(A3 * F(3, 4), [F(0), F(6)]), [up * F(435, 1000)])
P1, P2, P3 = [F(-995, 10 ** 4), F(66, 100)], [F(-899, 10 ** 4), F(-128, 1000)], [F(528, 1000), F(515, 100)]
for name, a, bb in (("f_1", f1, P1), ("f_2", f2, P2), ("f_3", f3, P3)):
    check("(89): coefficients of %s" % name, all(x <= y for x, y in zip(a, bb)))
for name, fi, mu, pr, bound in (("eta_2 = 0", P1, F(128, 100), [F(-422, 10 ** 4), F(807, 1000), F(-402, 100)], F(-16, 10 ** 4)),
                                ("eta_1 = 0", P2, F(5, 6), [F(-19, 10 ** 4), F(97, 1000), F(-617, 100)], F(-15, 10 ** 4))):
    v = add(fi, sc(1 / mu, mul([D, F(-1)], P3)))
    check("vertex %s: coefficients" % name, all(x <= y for x, y in zip(v, pr)))
    check("vertex %s: maximum" % name, pr[0] - pr[1] ** 2 / (4 * pr[2]) <= bound)

# ---------- Part 2: floating-point tests ----------
print("Part 2: floating-point tests")


def law(M):
    """Distribution of W for M = sum of masses at the points of the dictionary M (without 0)."""
    pts = {0.0: 1.0}
    for x, mass in M.items():
        lam = mass / (2 * x * x)
        pk, new, k = math.exp(-lam), {}, 0
        while k < lam or pk > 1e-15:
            for v0, p0 in pts.items():
                y = round(v0 + x * (k - lam), 11)
                new[y] = new.get(y, 0.0) + p0 * pk
            k += 1
            pk *= lam / k
        pts = {a: b0 for a, b0 in new.items() if b0 > 1e-16}
    return pts


rng = random.Random(1)
worst = 0.0
for _ in range(25):
    xs = [rng.uniform(0.75, 1), rng.uniform(0.3, 0.6), -rng.uniform(0.3, 0.7)]
    ws = [rng.random() for _ in xs]
    M = {x: a / sum(ws) for x, a in zip(xs, ws)}
    P = law(M)
    E = lambda f: sum(f(v) * pr for v, pr in P.items())
    m, pm = E(lambda v: max(-v, 0)), E(lambda v: v < 0)
    EJ, EJ2 = sum(x * a for x, a in M.items()), sum(x * x * a for x, a in M.items())
    G = lambda x, k: E(lambda v: max(x + v, 0) ** k * (v < 0)) if x > 0 else E(lambda v: max(-x - v, 0) ** k * (v > 0))
    G1 = sum(a * G(x, 1) / x for x, a in M.items())
    H = sum(a * G(x, 2) / abs(x) for x, a in M.items())
    err = [E(lambda v: v * v * (v < 0)) - (pm - G1) / 2, E(lambda v: v ** 3 * (v < 0)) - (-m + pm * EJ / 2 - H / 2),
           E(lambda v: v ** 4) - 0.75 - EJ2 / 2, E(lambda v: v), E(lambda v: v * v) - 0.5]
    worst = max(worst, max(map(abs, err)))
check("moment identities on 25 random laws, largest error %.1e" % worst, worst < 1e-9)

m0, gap = math.exp(-0.5) / 2, 1.0
for _ in range(400):
    budget = rng.uniform(0.02, 5 / 36)
    s1, s2, s3 = [rng.random() ** 2 for _ in range(3)]
    tot = s1 + s2 + s3
    xb, xs1, xs2 = rng.uniform(5 / 6, 1), rng.uniform(0.03, 1 / 6), -rng.uniform(0.03, 0.28)
    a1, a2 = budget * s1 / tot / (1 - xs1), budget * s2 / tot / (1 - xs2)
    big = min(budget * s3 / tot / max(1 - xb, 1e-9), 1 - a1 - a2)
    M = {xb: big, 1.0: 1 - a1 - a2 - big, xs1: a1, xs2: a2}
    if a1 / (2 * xs1 ** 2) + a2 / (2 * xs2 ** 2) > 12:
        continue
    M = {x: a for x, a in M.items() if a > 1e-12}
    P = law(M)
    m = sum(max(-v, 0) * pr for v, pr in P.items())
    r = (1 - xb) * big
    eta = a1 + a2
    e2 = (a1 * xs1 + a2 * xs2 + 0.28 * eta) / (1 / 6 + 0.28)
    e1 = eta - e2
    bound = m0 + e1 * (-0.0995 + 0.66 * r) + e2 * (-0.0899 - 0.128 * r) + eta ** 2 * (0.528 + 5.15 * r)
    gap = min(gap, bound - m)
check("bound (89) on random laws, smallest slack %.1e" % gap, gap > 0)

print()
if all(CHECKS):
    print("ALL %d CHECKS PASSED" % len(CHECKS))
else:
    raise SystemExit("CHECK FAILED")
