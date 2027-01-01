# Sharp Constants in Private Le Cam and Fano Bounds

Programs for the paper

> B. Razeghi, "Sharp constants in private Le Cam and Fano bounds," arXiv:XXXX.XXXXX, 2027.

Every result of the paper is proved by hand, and no proof depends on a computer. The programs in this repository
check the arithmetic of the proofs in exact rational arithmetic, test the theorems numerically, and reproduce the
figures and the tables.

## The paper in brief

Le Cam's and Fano's methods turn an upper bound on the information that a locally differentially private (LDP)
mechanism reveals about the input distribution into a lower bound on the minimax risk. Let $P_1,\dots,P_N$ be
distributions of the input $X$, let $V$ be the random index of the distribution, and let $Z$ be the output of an
$\varepsilon$-LDP mechanism with input $X$. Let

```math
S=\sup_{\gamma:\,\mathcal X\to[0,1]}\mathrm{Var}\bigl(\mathbb E[\gamma(X)\mid V]\bigr).
```

For uniformly distributed $V$, Duchi, Jordan, and Wainwright proved that $I(V;Z)\le 4(e^\varepsilon-1)^2S$. For
large $\varepsilon$, this factor is of order $e^{2\varepsilon}$.

**A bound of order $e^\varepsilon$.** For every $\varepsilon>0$, every finite family, and every distribution of $V$,

```math
I(V;Z)\le e\,\bigl(e^{\varepsilon/2}-1\bigr)^2\,S .
```

The smallest factor $C(\varepsilon)$ that is valid in all these cases satisfies $C(\varepsilon)/e^{\varepsilon+1}\to1$
as $\varepsilon\to\infty$, so the constant $e$ cannot be improved. A second explicit factor is at most
$\frac43 C(\varepsilon)$ for every $\varepsilon>0$.

**A sharp moment inequality.** The constant $e$ comes from the inequality

```math
\mathbb E|W|\le\sqrt{2/e}\,\bigl(\mathbb E W^2\bigr)^{1/2}
```

for centered infinitely divisible random variables $W$ with finite variance. Equality holds if and only if $W$ has
the distribution of $c(\Pi-\frac12)$, where $\Pi$ is a Poisson random variable with mean $\frac12$.

**Two distributions.** For every $f$-divergence, the paper gives in closed form the supremum of
$D_f(P\mathsf K\Vert Q\mathsf K)$ over all $\varepsilon$-LDP mechanisms $\mathsf K$ and all pairs with
$\mathrm{TV}(P,Q)=t$. It is attained by randomized response on two or three symbols. In particular,

```math
\chi^2(P\mathsf K\Vert Q\mathsf K)\le\kappa_\varepsilon\,\mathrm{TV}^2(P,Q),\qquad
D_{\mathrm{KL}}(P\mathsf K\Vert Q\mathsf K)\le\tfrac12\,\kappa_\varepsilon\,\mathrm{TV}^2(P,Q),\qquad
\kappa_\varepsilon=(e^\varepsilon-1)^2\max\Bigl\lbrace e^{-\varepsilon},\ \frac{2}{e^\varepsilon+2}\Bigr\rbrace,
```

and neither constant can be replaced by a smaller one.

**Application.** For the mean of $X\in\mathbb R^d$, $d\ge8$, with $\mathbb E\lVert X\rVert_\infty^q\le1$, $q>1$, the
noninteractive minimax $\ell_\infty$ risk is determined up to a universal constant for all sample sizes above an
explicit threshold.

<p align="center"><img src="figures/factors.png" width="720"></p>

Factors $c$ in bounds of the form $D_{\mathrm{KL}}(P\mathsf K\Vert Q\mathsf K)\le c \mathrm{TV}^2(P,Q)$ (left) and
$I(V;Z)\le c S$ (right), divided by $\frac12(e^\varepsilon-1)^2$. Gray: earlier bounds. Blue: this paper. The
smallest factor in the bound on the right lies in the shaded band.

<p align="center"><img src="figures/mechanisms.png" width="720"></p>

Randomized response on the partitions (a) $\lbrace1\rbrace|\lbrace2,3\rbrace$, (b) $\lbrace1,3\rbrace|\lbrace2\rbrace$,
and (c) $\lbrace1\rbrace|\lbrace3\rbrace|\lbrace2\rbrace$ of a ternary input alphabet, with $a=e^\varepsilon$. For every
$f$-divergence, one of these three mechanisms attains the supremum for two distributions with
$\mathrm{TV}(P,Q)=t$.

## Programs

Equation, theorem, and figure numbers refer to the arXiv version.

`theorem4/check_theorem4.py` needs only the Python standard library. It checks the numerical inequalities in the
proof of the moment inequality (Theorem 4) as printed, with fractions and rational bounds on $e$ (29 checks), and then
tests the moment identities and the final bound of the proof in floating-point arithmetic on random infinitely divisible
distributions (2 checks). The formulas are entered by hand; the probabilistic arguments of the proof are not checked.

The programs in `numerics/` need numpy, scipy, and matplotlib.

| Program | What it does |
|---|---|
| `joint_bounds_check.py` | Exact checks of the arithmetic in the proofs of Lemma 1, Theorem 2, Theorem 5, Corollary 1, and Proposition 1; numerical tests of these results on examples, with linear programs over all mechanisms |
| `theorem1_check.py` | The formula of Theorem 1 against linear programs over all staircase mechanisms, for five divergences |
| `covering_check.py` | Lemma 1 on 3000 random families; the value $L_{15}=3549/880$ (exact) |
| `proposition1_check.py` | The two information bounds in the proof of Proposition 1 against linear programs, for $d=2,3,4$ |
| `cited_results_check.py` | Numerical tests of three quoted results of Ghazi et al. and of Ravi |
| `heavy_tail_simulation.py` | The simulation behind Table II: 32 settings, 20000 repetitions each |
| `heavy_tail_rerun.py` | Single settings of the simulation with more repetitions and another seed |
| `tables.py` | Prints Table I from the formulas and Table II from the output of the simulation |
| `make_figure.py`, `make_figures_theorems.py`, `make_schematics.py` | Figs. 1 to 5 |

## Running

    pip install -r requirements.txt

    python theorem4/check_theorem4.py

    cd numerics
    python joint_bounds_check.py
    python theorem1_check.py
    python covering_check.py
    python proposition1_check.py
    python cited_results_check.py
    python heavy_tail_simulation.py
    python heavy_tail_rerun.py --reps 200000 --seed 20270101 --settings 3,64,8 3,64,4 2,8,0.25
    python tables.py
    python make_figure.py
    python make_figures_theorems.py
    python make_schematics.py

All programs together take about two minutes. `check_theorem4.py` ends with `ALL 31 CHECKS PASSED`,
`joint_bounds_check.py` with `ALL 32 TESTS PASSED`, and `cited_results_check.py` with `NO COUNTEREXAMPLE FOUND`; each
of them exits with code 1 if a check fails. The results of the simulation in the paper are in `heavy_tail_simulation.csv`, which
`tables.py` reads. A new run writes `heavy_tail_simulation_new.csv` and does not replace them.

The random streams of numpy depend on its version. Table II was generated with the versions in `requirements.txt`;
with another version of numpy, entries can differ by a fraction of their standard error. Standard errors use the sample
standard deviation.

## Citation

    @article{razeghi2027sharp,
      author  = {Behrooz Razeghi},
      title   = {Sharp Constants in Private {Le Cam} and {Fano} Bounds},
      journal = {arXiv preprint arXiv:XXXX.XXXXX},
      year    = {2027}
    }

The use of AI tools in this work, including these programs, is described in the Acknowledgment of the paper.

Contact: behrooz.razeghi@gmail.com
