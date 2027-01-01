"""Independent tests of the joint bounds of the extended version: Lemma 1, Theorem 2, Theorem 5, Corollary 1, Example 1 and Proposition 1.

The statements are proved in the paper. This program tests them on examples and checks the arithmetic used in the proofs.
Parts marked [exact] use rational arithmetic; the other parts use floating-point arithmetic and are not proofs.
Needs numpy and scipy.   python joint_bounds_check.py      writes joint_bounds_check.csv; exit code 1 if a test fails.
"""
import csv, itertools, math, os, sys
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20270102)
out, bad = [], []


def rec(name, value, ok):
    out.append((name, value, 'pass' if ok else 'FAIL'))
    print(('ok    ' if ok else 'FAIL  ') + name + ': ' + str(value), flush=True)
    if not ok:
        bad.append(name)


def note(name, value):                         # a printed value without a pass/fail criterion; not counted as a test
    out.append((name, value, 'value'))
    print('      ' + name + ': ' + str(value), flush=True)


def node(m):                                   # vartheta(2m), exact
    return 2 * Fr(m, m - 1)**(m - 1)


def vartheta(T):                               # Lemma 1
    n = max(1, int(T // 2))
    return T if n == 1 else math.exp(n * math.log(T) - (n - 1) * math.log(T - 2)) / n


def fac(a):                                    # vartheta_eps of Theorem 2
    m = np.arange(2, int(3 * math.sqrt(a)) + 12)               # for larger m, 2e/(a-1+2m) is smaller than the value at m near sqrt(a)/2
    return float((2 * np.exp((m - 1) * np.log1p(1 / (m - 1))) / (a - 1 + 2 * m)).max())


def fac_chi(a):                                # vartheta^chi_eps of Theorem 2
    m = np.arange(3, int(3 * math.sqrt(a)) + 12)
    return max([(3 + 1 / a) / (a + 3), (2 + 5**.5) / (a + 2 + 5**.5)]
               + [float((2 * np.exp((m - 1) * np.log1p(1 / (m - 1))) / (a - 1 + 2 * m)).max())])


def low(a, x):                                 # Corollary 1, divided by (a-1)^2/2
    return 2 * math.e * x * math.exp(-2 * x) / (1 - a * math.expm1(-x))


X = np.geomspace(1e-6, 6, 20001)


def best_low(a):
    return max((2 * a + 1) / (a * (a + 2)), 3 / (a + 3), float((2 * math.e * X * np.exp(-2 * X) / (1 - a * np.expm1(-X))).max()))        # lower bound (30)


E_LO = sum(Fr(1, math.factorial(k)) for k in range(30))                  # E_LO < e < E_LO + 2/30!
E_HI = E_LO + Fr(2, math.factorial(30))

# ---------------------------------------------------------------- arithmetic in the proofs
rec('[exact] vartheta(2m) <= 2e(1-1/(2m)), 2 <= m <= 400', 'all', all(node(m) <= 2 * E_LO * (1 - Fr(1, 2 * m)) for m in range(2, 401)))
rec('[exact] continuity of vartheta at T = 2n+2, n <= 200', 'all',
    all(Fr(2 * n + 2)**n / (n * Fr(2 * n)**(n - 1)) == node(n + 1) for n in range(1, 201)))
# a <= 13: 4/(b+4) is the largest value; equivalently b (vartheta(2m) - 4) <= 4 (2m - vartheta(2m)) for b <= 12
rec('[exact] m = 2 attains the maximum for a <= 13: m = 3,...,6', 'all', all(12 * (node(m) - 4) <= 4 * (2 * m - node(m)) for m in range(3, 7)))
rec('[exact] the same for m >= 7 with vartheta < 2e', 'all', 12 * (2 * E_HI - 4) <= 4 * (14 - 2 * E_HI))


def exp_hi(q, n=25):                           # rational upper bound of exp(q), 0 < q < 1
    s = sum(q**k / math.factorial(k) for k in range(n + 1))
    return s + q**(n + 1) / math.factorial(n + 1) / (1 - q)


rec('[exact] exp(4/15) < 4/3', float(exp_hi(Fr(4, 15))), exp_hi(Fr(4, 15)) < Fr(4, 3))
rec('[exact] exp(10/27) * 65/72 < 4/3', float(exp_hi(Fr(10, 27)) * Fr(65, 72)), exp_hi(Fr(10, 27)) * Fr(65, 72) < Fr(4, 3))
rec('[exact] 3.6^2 < 13', '12.96', Fr(36, 10)**2 < 13)

grid = np.arange(.01, 16, .01)
r = [(fac(math.exp(e)) / best_low(math.exp(e)), e) for e in grid]
rec('largest (Theorem 2)/(lower bound (30)) for eps in 0.01,...,15.99', '%.10f at eps = %.2f' % max(r), max(r)[0] <= 4 / 3 + 1e-12)
rec('Theorem 2 <= closed form e(exp(eps/2)-1)^2 on the same grid', 'all',
    all((math.exp(e) - 1)**2 / 2 * fac(math.exp(e)) <= math.e * math.expm1(e / 2)**2 * (1 + 1e-12) for e in grid))
rec('vartheta_eps < 2e/(a-1+2e) on the same grid', 'all', all(fac(math.exp(e)) < 2 * math.e / (math.exp(e) - 1 + 2 * math.e) for e in grid))
r = [8 / ((math.exp(e) + 7) * fac(math.exp(e))) for e in grid]
rec('Section V-C: ratio of the factor in (54) to the factor of Theorem 2 lies in [1, 27/16] on the same grid', '%.6f to %.6f' % (min(r), max(r)), min(r) >= 1 and max(r) <= 27 / 16 + 1e-12)
a = math.exp(20.)
note('second-order coefficients at eps = 20 (limits 2 and sqrt 6)',
    '%.5f, %.5f' % ((1 - (1 - 1 / a)**2 * a * fac(a) / (2 * math.e)) * a**.5, (1 - (1 - 1 / a)**2 * a * max(low(a, x) for x in np.geomspace(1e-6, 1e-3, 4001)) / (2 * math.e)) * a**.5))

# chi^2: supremum over T of the two-constraint program against the closed form
worst = 0
for e in np.arange(.02, 12, .05):
    a = math.exp(e); T = np.unique(np.r_[np.linspace(1, 60, 5901), 3 + 5**.5]); H = np.array([vartheta(t) for t in T])
    num = np.where(H <= T - 1, H, T - 1 + (H - T + 1) / a)
    worst = max(worst, float((num / (a - 1 + T)).max() / fac_chi(a)))
rec('chi^2: grid supremum over T <= 60 divided by the closed form', '%.12f' % worst, worst <= 1 + 1e-9)

# ---------------------------------------------------------------- Lemma 1 on random families
cnt, w, first = 0, {}, 0
for trial in range(1500):
    nx, N = int(rng.integers(3, 9)), int(rng.integers(2, 8))
    P = rng.dirichlet(np.ones(nx) * rng.choice([.1, .3, 1]), size=N); pi = rng.dirichlet(np.ones(N) * rng.choice([.5, 3])); D = P - pi @ P
    sub = ((np.arange(2**nx)[:, None] >> np.arange(nx)) & 1).astype(float); F = ((sub @ D.T)**2) @ pi; S = F.max()
    if S < 1e-9:
        continue
    for T in (1.5, 2, 3, 4, 5, 6, 8):
        q = linprog(-F[1:] / S, A_eq=np.vstack([sub[1:].T, np.ones(2**nx - 1)]), b_eq=np.r_[np.ones(nx), T], bounds=(0, None), method='highs')
        if q.status == 0:
            cnt += 1; w[T] = max(w.get(T, 0), -q.fun / vartheta(T)); first = max(first, -q.fun / (4 * (2 - 1 / T)))
note('Lemma 1: linear programs over fractional partitions of total weight T', cnt)
rec('Remark 5: largest sum/(4 (2 - 1/T) S)', round(first, 4), first <= 1 + 1e-7)
rec('Lemma 1: largest sum/(vartheta(T) S)', {k: round(v, 4) for k, v in w.items()}, max(w.values()) <= 1 + 1e-7)


# ---------------------------------------------------------------- Theorem 2: largest information over all mechanisms (staircase linear program)
def largest(P, pi, a, f):
    """max over eps-LDP mechanisms of sum_v pi_v D_f(P_v K || barP K); f acts on the pair (p, q)"""
    nx = P.shape[1]; sub = ((np.arange(2**nx)[:, None] >> np.arange(nx)) & 1).astype(float); L = 1 + (a - 1) * sub
    p = L @ P.T; q = p @ pi; val = (f(p, q[:, None]) @ pi); c = val.max()
    if c <= 0:
        return 0.
    s = linprog(-val / c, A_eq=L.T, b_eq=np.ones(nx), bounds=(0, None), method='highs')    # the objective is scaled: for diluted families it is of the order t^2, below the tolerance of the solver
    return -s.fun * c if s.status == 0 else float('nan')


KL = lambda p, q: p * np.log(p / q)
CHI = lambda p, q: (p - q)**2 / q
RKL = lambda p, q: q * np.log(q / p)                                    # f(w) = -log w, f''(1) = 1
HEL = lambda p, q: (np.sqrt(p) - np.sqrt(q))**2                         # f''(1) = 1/2
fams = []
for _ in range(250):
    nx, N = int(rng.integers(3, 8)), int(rng.integers(2, 7))
    P = rng.dirichlet(np.ones(nx) * rng.choice([.1, .3, 1]), size=N); pi = rng.dirichlet(np.ones(N) * rng.choice([.7, 3]))
    if rng.random() < .5:
        t = 10**rng.uniform(-4, -.3); P = np.hstack([np.full((N, 1), 1 - t), t * P])
    fams.append((P, pi))
for N, j in ((3, 1), (5, 1), (7, 1), (4, 2), (5, 2)):                      # diluted unit masses and subset families
    sets = list(itertools.combinations(range(N), j)); P = np.array([[1. if v in s else 0. for s in sets] for v in range(N)]); P /= P.sum(1, keepdims=True)
    if len(sets) <= 10:
        t = 1e-4; fams.append((np.hstack([np.full((N, 1), 1 - t), t * P]), np.full(N, 1 / N)))
mx = dict(KL=0, chi2=0, reverse=0, Hellinger=0); runs = 0
for P, pi in fams:
    nx = P.shape[1]; D = P - pi @ P; sub = ((np.arange(2**nx)[:, None] >> np.arange(nx)) & 1).astype(float); S = (((sub @ D.T)**2) @ pi).max()
    if S < 1e-13:
        continue
    for e in (.3, 1, 2, 4):
        a = math.exp(e); b = a - 1; k = b * b / 2 * fac(a) * S; runs += 1
        for key, f, bd in (('KL', KL, k), ('chi2', CHI, b * b * fac_chi(a) * S), ('reverse', RKL, k), ('Hellinger', HEL, k / 2)):
            v = largest(P, pi, a, f) / bd
            if v == v:
                mx[key] = max(mx[key], v)
note('Theorem 2 and Remark 4 on operator convex f: optimal mechanisms computed', 4 * runs)
rec('largest information divided by the bound', {k: round(v, 4) for k, v in mx.items()}, max(mx.values()) <= 1 + 1e-6)

# ---------------------------------------------------------------- Theorem 2(b): the two values of c for N diluted unit masses
def conv(N, a):                                # the two values in the maximum in (22), with the factor 4N'/(N'+1)
    Np = N if N % 2 else N - 1; k = Fr(4 * Np, Np + 1) if isinstance(a, Fr) else 4 * Np / (Np + 1)
    return k / (a + N), k * (N - 1 + 1 / a) / (N * (a + N - 1))


ok = True
for N in range(2, 12):
    for a in (Fr(p, 16) for p in range(17, 200)):
        c1, c2 = conv(N, a); ok &= (c2 > c1) == (a * a - a < N) and (c2 == c1) == (a * a - a == N)
        if N == 2:
            ok &= max(c1, c2) == max(2 / (a + 2), 1 / a)
        if N == 3:
            ok &= c2 == (2 * a + 1) / (a * (a + 2)) and c1 == 3 / (a + 3) and c2 >= max(1 / a, 2 / (a + 2))
    Np = N if N % 2 else N - 1; ok &= (Fr(4 * Np, (Np + 1) * N) < 1) == (N >= 4)          # at a = 1 the first expression in (22) is below kappa/(a-1)^2 = 1 iff N >= 4
rec('[exact] Theorem 2(b): second value larger iff a^2 - a < N; N = 2 gives kappa/(a-1)^2; N = 3 gives the first two values of (30); at a = 1 the first expression in (22) is below 1 iff N >= 4', 'N <= 11, 183 values of a', ok)
err, best = 0, 0
for N in range(2, 8):
    t = 1e-5; P = np.hstack([np.full((N, 1), 1 - t), t * np.eye(N)]); pi = np.full(N, 1 / N); S = t * t * ((N * N - 1) / (4 * N * N) if N % 2 else .25)
    for e in (.2, .5, 1, 2, 4):
        a = math.exp(e); b = a - 1
        for K, c in (((1 + b * np.eye(N + 1)) / (a + N), conv(N, a)[0]),
                     ((1 + b * np.vstack([np.eye(N)[0], np.eye(N)])) / (a + N - 1), conv(N, a)[1])):            # randomized response on N+1 symbols; on {0,1},{2},...,{N}
            assert abs(K.sum(1) - 1).max() < 1e-12 and (K.max(0) <= a * K.min(0) * (1 + 1e-12)).all()
            R = P @ K; m = pi @ R; d = (R - m) / m; chi = float((pi @ (m * d * d)).sum()); kl = float((pi @ (m * ((1 + d) * np.log1p(d) - d))).sum())        # KL without cancellation
            err = max(err, abs(chi / (b * b * c * S) - 1) / (b * t), abs(2 * kl / (b * b * c * S) - 1) / (b * t))
        if N <= 5 and e <= 2:                    # optimal mechanism; the deviation from the limit t -> 0 is of the order (a-1) t
            t4 = 1e-4; v = largest(np.hstack([np.full((N, 1), 1 - t4), t4 * np.eye(N)]), pi, a, KL) / (b * b / 2 * max(conv(N, a)) * S * (t4 / t)**2); best = max(best, abs(v - 1)) if N == 3 else best
            assert v >= 1 - 2e-3, (N, e, v)                                   # the larger value of c is attained up to this deviation
rec('Theorem 2(b): both mechanisms on N diluted unit masses, t = 1e-5: relative deviation from (a-1)^2 c S, divided by (a-1) t', '%.3g' % err, err < 2)
rec('Theorem 2(b), N = 3, eps <= 2: optimal mechanism (linear program) against the larger value of c, relative deviation at dilution 1e-4', '%.2g' % best, best < 2e-3)
r = [(abs(best_low(a) - (1 - 2 * e / 3)) / e**2, abs(fac(a) - (1 - e / 4)) / e**2) for e in (1e-2, 3e-3, 1e-3) for a in [math.exp(e)]]
rec('Remark 2: (lower - (1 - 2 eps/3))/eps^2 and (upper - (1 - eps/4))/eps^2 at eps = 0.01, 0.003, 0.001', [(round(x, 3), round(y, 3)) for x, y in r], max(max(x, y) for x, y in r) < 1)

# ---------------------------------------------------------------- Corollary 1: hit probabilities and F for g-element sets [exact]
ok, n = True, 0
for N, j, g in itertools.product(range(3, 9), range(1, 5), range(1, 5)):
    if j < N and g < N:
        XX = list(itertools.combinations(range(N), j)); A = [any(v < g for v in s) for s in XX]; p = Fr(sum(A), len(XX))
        F = sum((Fr(sum(1 for s, h in zip(XX, A) if h and v in s), sum(1 for s in XX if v in s)) - p)**2 for v in range(N)) / N
        ok &= F == Fr(g, N - g) * (1 - p)**2 and 1 - p == Fr(math.comb(N - g, j), math.comb(N, j)); n += 1
rec('[exact] F(1_A) = g/(N-g) P(A^c)^2 and P(A^c) = C(N-g,j)/C(N,j)', '%d triples (N,j,g)' % n, ok)

# ---------------------------------------------------------------- Example 1: partition constant 2 [exact integer enumeration]
for d in (2, 3, 4):
    U = np.array(list(itertools.product([-1, 1], repeat=d))); n = len(U); ids = np.arange(2**n, dtype=np.int64)
    s, c = np.zeros((2**n, d), dtype=np.int64), np.zeros(2**n, dtype=np.int64)
    for i in range(n):
        bit = (ids >> i) & 1; c += bit; s += bit[:, None] * U[i][None, :]
    ss = (s**2).sum(1)                                                      # F/S = 4 ss/n^2, claim F/S <= 2 c/n
    rec('[exact] Example 1, d = %d: 2 ss <= n c for all %d sets, with equality for some' % (d, 2**n), 'all', bool((2 * ss <= n * c).all() and (2 * ss[1:] == n * c[1:]).any()))

# ---------------------------------------------------------------- Theorem 5: chi^2 characterization
err = 0
for _ in range(300):
    P = rng.dirichlet(np.ones(4), size=4); pi = rng.dirichlet(2 * np.ones(4)); D = P - pi @ P
    sub = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float); S = (((sub @ D.T)**2) @ pi).max()
    nz = int(rng.integers(2, 6)); G = rng.random((nz, 4)); G /= G.sum(0); tau = G.max(1) * (1 + rng.random(nz) * .5); g = G / tau[:, None]; T = tau.sum()
    u = rng.random(nz)
    for _ in range(300):
        u = np.clip(u + (1 - tau @ u) / T, 0, 1)
    a = math.exp(rng.uniform(.1, 4)); b = a - 1
    K = np.vstack([tau * (1 + b * u) / (T + b), (tau[:, None] * (1 + b * g) / (T + b)).T])
    assert abs(K.sum(1) - 1).max() < 1e-9 and (K.max(0) <= a * K.min(0) * (1 + 1e-12)).all()
    q = b * b / ((T + b) * S) * float((tau * (((g @ D.T)**2) @ pi) / (1 + b * u)).sum()); t = 1e-5
    R = np.hstack([np.full((4, 1), 1 - t), t * P]) @ K; m = pi @ R
    err = max(err, abs(float((pi @ ((R - m)**2 / m)).sum()) / (t * t * S) / q - 1), abs(2 * float((pi @ (R * np.log(R / m))).sum()) / (t * t * S) / q - 1) if q * t * t * S > 1e-13 else 0)
rec('Theorem 5: largest relative deviation from the limit at dilution 1e-5', '%.2g' % err, err < 5e-3)
# second value in (33): split the pairs so that a set of them has total weight one, and let u = 1 on this set
gap, cnt = 0, 0
for _ in range(400):
    P = rng.dirichlet(np.ones(4), size=4); pi = rng.dirichlet(2 * np.ones(4)); D = P - pi @ P
    sub = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float); S = (((sub @ D.T)**2) @ pi).max()
    nz = int(rng.integers(2, 6)); G = rng.random((nz, 4)); G /= G.sum(0); tau = G.max(1) * (1 + rng.random(nz) * .5); g = G / tau[:, None]; T = tau.sum()
    cum = np.cumsum(tau); i = int(np.searchsorted(cum, 1 - 1e-12)); first = 1 - (cum[i - 1] if i else 0)                         # pair i is split into (first, tau_i - first)
    tau2 = np.r_[tau[:i], first, tau[i] - first, tau[i + 1:]]; g2 = np.vstack([g[:i], g[i], g[i], g[i + 1:]]); u = np.r_[np.ones(i + 1), np.zeros(nz - i)]
    keep = tau2 > 1e-12; tau2, g2, u = tau2[keep], g2[keep], u[keep]; assert abs(tau2 @ u - 1) < 1e-9 and abs(tau2.sum() - T) < 1e-9
    a = math.exp(rng.uniform(.1, 4)); b = a - 1; F = ((g2 @ D.T)**2) @ pi
    K = np.vstack([tau2 * (1 + b * u) / (T + b), (tau2[:, None] * (1 + b * g2) / (T + b)).T])
    assert abs(K.sum(1) - 1).max() < 1e-9 and (K.max(0) <= a * K.min(0) * (1 + 1e-12)).all()
    t = 1e-5; R = np.hstack([np.full((4, 1), 1 - t), t * P]) @ K; m = pi @ R; chi = float((pi @ ((R - m)**2 / m)).sum()) / (t * t * S)
    claim = b * b * (float(tau2 @ F) - (1 - 1 / a) * F.max()) / (S * (T + b)); cnt += 1; gap = max(gap, claim / chi - 1 if chi > 1e-9 else 0)
rec('Theorem 5: second value in (33) against the mechanism (56), largest relative excess at dilution 1e-5', '%.2g on %d instances' % (gap, cnt), gap < 1e-3)

# ---------------------------------------------------------------- Proposition 1: information in the unprotected sample
for d in (2, 3, 4, 5):
    U = np.array(list(itertools.product([-1, 1], repeat=d))); t, h = .3, .4
    i1 = t * np.mean([(1 + x) * math.log(1 + x) if x > -1 else 0 for x in U[:, 0]]); i2 = np.mean([(1 + h * x) * math.log(1 + h * x) for x in U[:, 0]])
    rec('Proposition 1, d = %d: I(V;X) = t log 2 and I(V;X) <= h^2' % d, '%.6f, %.6f' % (i1, i2), abs(i1 - t * math.log(2)) < 1e-12 and i2 <= h * h)

# ---------------------------------------------------------------- Remark 6: a smooth convex f that is not operator convex [exact]
ok = True
for a in (Fr(p, 8) for p in range(9, 400, 7)):
    pi = (1 / (a + 1), a / (a + 1)); K = ((a / (a + 1), 1 / (a + 1)), (1 / (a + 1), a / (a + 1)))       # two unit masses, binary randomized response
    m = [pi[0] * K[0][z] + pi[1] * K[1][z] for z in (0, 1)]; S = pi[0] * pi[1]
    f = lambda w: (w - 1)**2 + (w - 1)**4
    If = sum(pi[v] * m[z] * f(K[v][z] / m[z]) for v in (0, 1) for z in (0, 1))
    ok &= S == a / (a + 1)**2 and m[0] == 2 * a / (a + 1)**2 and K[0][0] / m[0] == (a + 1) / 2 and If >= (a - 1)**4 / (8 * (a + 1)) * S
rec('[exact] Remark 6: S, output probability, likelihood ratio, and I_f >= (a-1)^4/(8(a+1)) S for f = (w-1)^2 + (w-1)^4', '56 values of a', ok)

# ---------------------------------------------------------------- Section VIII: posterior distribution in Example 1 [exact]
ok = True
for d, t, a, k in ((2, Fr(1, 3), Fr(5, 2), 1), (3, Fr(1, 3), Fr(5, 2), 2), (3, Fr(1, 1), Fr(9, 1), 3), (4, Fr(2, 5), Fr(3, 2), 2)):
    cube = list(itertools.product([-1, 1], repeat=d)); labels = [(j, sg) for j in range(d) for sg in (1, -1)]
    Pv = lambda v, x: 1 - t if x is None else (t / 2**(d - 1) if x[v[0]] == v[1] else 0)       # x = None is the sample 0; b = 1
    plus = lambda v, j: sum(Pv(v, x) * (Fr(1, 2) if x is None else (a if x[j] == 1 else 1) / (a + 1)) for x in [None] + cube)   # binary randomized response to the sign of x_j
    like = {v: 1 for v in labels}
    for v in labels:
        for j in range(1, d):
            like[v] *= (2 * plus(v, j) * (1 - plus(v, j)))**k                                   # the two outputs differ, k rounds
    tot = sum(like.values()); post = {v: like[v] / tot for v in labels}
    delta = t * (a - 1) / (a + 1); w = 1 / (1 + (d - 1) * (1 - delta**2)**k)
    A = lambda v: sum(Pv(v, x) for x in cube if x[0] == 1); bar = sum(post[v] * A(v) for v in labels)
    F = sum(post[v] * (A(v) - bar)**2 for v in labels)
    ok &= post[(0, 1)] == post[(0, -1)] == w / 2 and F == w * t * t / 4 and (w > Fr(1, d)) == (F > t * t / (4 * d))
rec('[exact] Section VIII: posterior mass w of {e_1, -e_1} and F = w t^2/4 for the test {x_1 = b}', '4 settings', ok)

# ---------------------------------------------------------------- Proposition 1, lower bound for q <= 2: the arithmetic of the proof
ok, cnt = True, 0
for d in (8, 64, 1000):
    for a in np.exp(np.linspace(math.log(2.0001), 40, 60)):
        for nb in np.exp(np.linspace(math.log(4), math.log(max(4.0001, a + 1.9999)), 25)):
            if not 4 <= nb < a + 2:
                continue
            e1 = min(d, math.log1p(a / nb)); t = 1 / (8 * nb * e1); cnt += 1
            info = min(2 * t / d * math.log1p(t * a), t * math.log(2))                   # bound on I(V;Z) from the first family and from I(V;X)
            ok &= e1 >= math.log(1.5) > 1 / 8 and t <= 1 / (32 * math.log(1.5)) < 1 - 1 / math.e and t * a <= a / nb and info <= 2 * t * e1 / d * (1 + 1e-12)
            ok &= abs(nb * d * math.log(2 * d) * 2 * t * e1 / d - math.log(2 * d) / 4) < 1e-9 * math.log(2 * d)
            ok &= all(.25 * (8 * nb * e1)**(-w) >= (nb * e1)**(-w) / 16 for w in (.1, .25, .5))
rec('Proposition 1, q <= 2: eps\' >= log(3/2), t <= 1 - 1/e, ta <= a/nbar, I(V;Z) <= 2 t eps\'/d, n I = log(2d)/4, constant 1/16', '%d triples (d, a, nbar)' % cnt, ok)

csv.writer(open(os.path.join(HERE, 'joint_bounds_check.csv'), 'w', newline='')).writerows([('test', 'value', 'result')] + out)
print('ALL %d TESTS PASSED' % sum(r != 'value' for _, _, r in out) if not bad else 'FAILED: ' + '; '.join(bad))
sys.exit(1 if bad else 0)
