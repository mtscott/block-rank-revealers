# Block rank revealers

Code for

> J. Haddock, R. Murray and M. T. Scott, *Block Column Subset Selection: Understanding
> Greedy Volume Pivoting* (preprint, 2026).

The columns of **A** = [**A**<sub>1</sub>, …, **A**<sub>n</sub>] come in atomic blocks of
width *b*: choosing a block means taking all *b* of its columns, as when an experiment, a
sensor or a weather tower is bought as a whole. The paper studies *block greedy*, its
Algorithm 1: block QR that pivots at each step on the residual block of largest volume.

`blockrr` implements block greedy and the four pivot rules that the paper compares it with.
The repository also holds the scripts and the results behind the paper's Figure 1 and its
demonstrations (Section 5) on synthetic matrices, on meteorological tower data, and on
circuit selection for gate set tomography.

Section, figure and table numbers below refer to the manuscript of 30 November 2026.
Earlier drafts of the paper also had a tensor form of block greedy, column-pivoted QR
baselines and sketching experiments. Their code is still here, under
[Code from earlier drafts](#code-from-earlier-drafts).

## Install

```bash
git clone https://github.com/mtscott/block-rank-revealers.git
cd block-rank-revealers/block-rank-revealers     # the package is one directory down
pip install -e ".[experiments,dev]"              # numpy, scipy; matplotlib for the figures; pytest
python -m pytest -q                              # 78 tests, a few seconds
```

Python 3.10 or later. Our runs used Python 3.13, NumPy 2.5 and SciPy 1.18.
`environment.yml` sets up a conda environment for everything except the gate set
tomography experiment, whose requirements are in
[its own README](experiments/gst/README.md).

## The pivot rules

Every rule returns an order of the blocks, and its selection at budget *k* is the first *k*
blocks of that order. The example is the block Kahan matrix of Section 5.1, with 16 blocks
of width 4.

```python
import numpy as np
import blockrr
from blockrr import block_pivot, problems, starm_qr

b, k = 4, 15
K = problems.block_kahan(16, b, c=0.25)                    # 64 x 64

orders = {
    "block greedy":         blockrr.algorithm1(K, b, k)["pi"],
    "block-Frobenius QRCP": block_pivot.block_fro_qrcp(K, b)["order"],
    "vectorized QRCP":      block_pivot.vec_geqp3(K, b)["order"],
    "first-slice":          starm_qr.starm_qr(K, b, transform_name="DCT", rule="first_slice")["order"],
    "tube-norm":            starm_qr.starm_qr(K, b, transform_name="DCT", rule="tube_norm")["order"],
}

best = blockrr.exhaustive(K, b, k)                         # largest and smallest volume of k blocks
for name, order in orders.items():
    loss = (best["opt"] - blockrr.log_vol_S(K, order[:k], b)) / np.log(10)
    print(f"{name:22s}{loss:5.2f}")                        # 0.00, 3.11, 3.11, 3.04, 3.11
```

The losses are the "Kahan" column of Table 2, in orders of magnitude. Block greedy selects
blocks 2, …, 16, which is the optimum, while block-Frobenius QRCP, vectorized QRCP and the
tube-norm rule select blocks 1, …, 15. (The paper counts blocks from 1 and the code from 0.)

| in the paper | in `blockrr` |
|---|---|
| block greedy, Algorithm 1 | `blockrr.algorithm1(A, b, k)` |
| block-Frobenius QRCP (Section 2.2) | `block_pivot.block_fro_qrcp(A, b, k)` |
| vectorized QRCP (Section 5), `dgeqp3` on [vec(**A**<sub>1</sub>), …, vec(**A**<sub>n</sub>)] | `block_pivot.vec_geqp3(A, b)` |
| first-slice and tube-norm pivoting for ⋆<sub>M</sub>-QR (Remarks 4.1 and 4.2) | `starm_qr.starm_qr(A, b, transform_name=…, rule=…)` with **M** = I, DFT, DCT or Haar; the paper uses the DCT |
| block volume, and the largest and smallest volume of *k* blocks | `blockrr.log_vol_S(A, S, b)`, `blockrr.exhaustive(A, b, k)` |
| the matrix [α**X**; **I**] of selection with a prior (Section 2.3) | `blockrr.augment(X, alpha)` |
| Example 3.5 and the trap family of Figure 1 | `problems.example_2_1` (the code's name for the example), `problems.trap_family` |
| block Kahan and the block devil's stairs (Section 5.1) | `problems.block_kahan`, `problems.block_devil_stairs` |
| the Perdigão tower data (Section 5.2) | `blockrr.perdigao`: extraction and loading |
| folding and the ⋆<sub>M</sub>-product (Section 4.1) | `blockrr.tensor` |

## Reproducing the paper

`results/`, `figures/` and `tables/` hold the output of our runs.

| in the paper | file here | written by |
|---|---|---|
| Figure 1, loss of block greedy on the trap constructions | `figures/fig_sharp_limits.png` | `experiments/make_figures.py` |
| Figure 3, block Kahan and the block devil's stairs | `figures/fig_block_toy_gaps.png` | `experiments/make_block_figures.py` |
| Figure 4, the tower problems | `figures/fig_block_perdigao_gaps.png` | `experiments/make_block_figures.py` |
| Table 2, largest loss of each rule | `tables/block_losses.tex` | `experiments/make_block_figures.py` |
| Figure 5, lower bounds on the Bayesian tower problem | `figures/fig_bayes_bounds.png`, or `figures/fig_block_bayes_bounds.png` from the block runs | `experiments/make_figures.py`, or `experiments/block_bayes_bounds.py` |
| Figure 6 and Table 3, circuit selection for gate set tomography | `experiments/gst/results/analysis/` | the scripts in `experiments/gst` |

Figure 2 is a diagram and Table 1 lists guarantees, so no script writes them.

The paper's source calls Figures 3 and 4 `fig_toy_gaps.png` and `fig_perdigao_gaps.png`.
The files with those names in `figures/` are the figures of an earlier draft, which
compared block greedy with column-pivoted QR.

### Synthetic problems and tower data (Sections 5.1 and 5.2)

```bash
pip install -e ".[experiments,data]"
python -m blockrr.perdigao data/nc data/perdigao_iop.npz --heights 2m 10m   # once
python experiments/run_block_baselines.py --npz data/perdigao_iop.npz       # results/block_baselines.json
python experiments/make_block_figures.py                                    # Figures 3 and 4, Table 2
python experiments/block_bayes_bounds.py --npz data/perdigao_iop.npz        # Figure 5 from these runs
```

The tower problems need the NCAR/EOL ISFS data, which are not redistributed here.
[`data/README.md`](data/README.md) says where to get them and how the second command
extracts the `.npz`.

Without `--npz`, `run_block_baselines.py` runs the synthetic problems alone. On an
eight-core laptop they take about 2 minutes and the three tower problems about 15, most of
that on the one with eight channels per tower. `results/block_baselines.json` is in the
repository, so `make_block_figures.py` works without the data.

`run_block_baselines.py` runs block greedy, block-Frobenius QRCP, vectorized QRCP, and
first-slice and tube-norm pivoting with the DCT. At every budget it records the volume of
each rule's selection, the largest and smallest volume where enumeration is affordable, and
the median volume of random selections. Random seeds are fixed in the scripts.

With `--with-column` it also records `dgeqp3` with the selection rule of
[the earlier benchmark](#column-pivoted-qr-and-sketching), for reference. The stored
results include that record. The figures and the table leave it out, and at no budget does
it set the best volume found.

The tower data are standardized, so every tower's block has the same Frobenius norm, and
the first step of block-Frobenius QRCP, vectorized QRCP and the tube-norm rule is an exact
tie. `run_block_baselines.py` runs such a rule once from every tied first pick. The paper
reports the median over first picks at each budget, and every run counts toward the best
volume found.

Figure 5 exists in two versions. `make_figures.py` writes `figures/fig_bayes_bounds.png`
with the best volume found in [the earlier benchmark](#the-earlier-benchmark), and
`block_bayes_bounds.py` writes `figures/fig_block_bayes_bounds.png` with the best volume
found in `results/block_baselines.json`. The two differ only at 13 and 14 towers, by at most
0.03 orders of magnitude. The paper's copy has the curves of the first. Its legend cites the
paper's theorem and equation numbers, where both files here cite those of an earlier draft.

`tables/block_losses.tex` is a LaTeX fragment that uses the paper's labels, except in its
row for block greedy. That row cites `alg:tensorqr`, the label of the earlier Algorithm 2,
where the paper's copy cites `alg:blockqr`. The figures are written as 600 dpi PNGs, which
the paper includes, and as vector PDFs. They use Latin Modern when a TeX installation
provides it.

### Figure 1

```bash
python experiments/make_figures.py      # figures/fig_sharp_limits.png, among others
```

`make_figures.py` redraws the figures of the earlier benchmark from `results/analysis.json`,
and the paper still uses one of them. `fig_sharp_limits.png` shows the loss of block greedy
on the trap family and on Example 3.5, with and without a prior. `analysis.py` computes the
sweeps behind it.

### Gate set tomography (Section 5.3)

This demonstration has its own directory, [`experiments/gst`](experiments/gst), because it
needs pyGSTi at a specific commit and PyTorch, and its 52 fits took 6.6 hours on an NVIDIA
GH200. The README there gives the pyGSTi commit, the commands and the artifacts.
`experiments/gst/results` holds the output of our run, including Figure 6
(`analysis/fig_gst_heldout.png`) and the rows of Table 3 (`analysis/table_rows.tex`).

## Code from earlier drafts

The code in this section was written for earlier drafts of the paper. Its docstrings and
outputs cite the section, theorem and example numbers of those drafts.

### A tensor form of block greedy

Earlier drafts stated block greedy on the folded tensor as their Algorithm 2. It folds
**A** into an *m* × *n* × *b* tensor whose tubal columns are the blocks, and at step *t*
pivots the block whose residual has the largest volume. Its two subroutines give three
instantiations:

| variant | `ORTHOFACTORS(C_p)` | `SCOPE(t, n)` | diagonal blocks of **R** | identity |
|:-:|---|---|---|---|
| `"a"` | [**Q̂**, **I**<sub>b</sub>] (QR) | [n] | upper triangular | facewise, **M** = **I** |
| `"b"` | [**U**, **V**] (SVD) | {t, …, n} | diagonal | one **M** = **W**<sub>j</sub><sup>⊤</sup> per tubal column |
| `"c"` | [**U**, **V**] (SVD) | [n] | no structure | a single **M** = **W**<sup>⊤</sup> |

All three pick the same blocks as Algorithm 1. The drafts lettered them differently:
`"c"` was their variant (a), one adaptive **M**; `"a"` was (b), facewise; and `"b"` was (c),
adaptive **M**<sub>j</sub> per tubal column.

```python
import numpy as np
import blockrr

A = np.random.default_rng(0).standard_normal((500, 40))   # n = 10 blocks of width b = 4

for v in ("a", "b", "c"):
    res = blockrr.algorithm2(A, b=4, k=5, variant=v)
    print(v, res.selected, res.log_volumes[-1])            # the same 5 blocks every time

res = blockrr.algorithm2(A, b=4, variant="b")                 # all n steps
res.order, res.Q, res.R, res.W, res.V                         # pivots and factors (R is 40 x 10 x 4)
blockrr.check_algorithm2(blockrr.compress(A), 4, variant="b") # residuals of the drafts' identities
```

A tall **A** is first replaced by **R**<sub>0</sub> from **A** = **Q**<sub>0</sub>**R**<sub>0</sub>:
the volumes, the pivots and **R** are unchanged, and `res.Q` is the factor of
**R**<sub>0</sub> (`compress=False` keeps the full *m* × *m* **Q**). The algorithm is
written as those drafts stated it, one tensor operation per line, rather than for speed;
`blockrr.algorithm1` gives the same pivots in matrix form.

Section 4.3 of the paper now makes the connection without an algorithm: once block greedy
has chosen its pivots, its factorization can be written in any ⋆<sub>M</sub> algebra.

### Column-pivoted QR and sketching

`blockrr.column.get(name)` gives column-pivoted QR methods: `businger_golub`, `geqp3`,
`hqrrp`, `cqrrpt`, `srrqr` and `rand_srrqr`. In the earlier benchmark such a method selected
a block the first time one of the block's columns was pivoted (`core.induced_block_order`).
Section 3.3 of the paper calls this *inflating* a column method and uses it in its analysis.
The demonstrations of Section 5 now compare block greedy only with rules that pick whole
blocks. `blockrr.sketching` has Gaussian, sparse sign and SRTT sketches.

### The earlier benchmark

```bash
python experiments/run_benchmarks.py --npz data/perdigao_iop.npz   # results/benchmarks.json
python experiments/tiebreaks.py      --npz data/perdigao_iop.npz   # results/tiebreaks.json
python experiments/analysis.py       --npz data/perdigao_iop.npz   # results/analysis.json
python experiments/extras.py         --npz data/perdigao_iop.npz   # results/extras.json
python experiments/tensor_sketch.py                                # results/tensor_sketch.json
python experiments/make_figures.py                                 # figures/*.png and *.pdf
python experiments/make_tables.py                                  # tables/*.tex
python experiments/fig_starm_checks.py                             # figures/fig_starm_checks.png and .pdf
```

On a virtual machine with two 2.1 GHz Xeon cores the sequence takes about 45 minutes:
30 for `run_benchmarks.py` (mostly the column methods on the 8-channel problem), 2 for
`tiebreaks.py`, 10 for `analysis.py` and 2 for `tensor_sketch.py`.

`results/` holds the output of our runs, so the last three commands work without the data.
Block greedy is run as Algorithm 2: the benchmark runs all three variants on every problem,
checks that they select blocks of the same volume at every budget, and checks them against
Algorithm 1. The first step of every method that ranks columns or blocks by a norm
(`dgeqp3`, Businger–Golub, sRRQR, first-slice ⋆_M-QR with M = I, tube-norm ⋆_M-QR) is an
exact tie on the Perdigão problems, and `tiebreaks.py` runs these methods from every
possible first pick.

| output | in the earlier drafts |
|---|---|
| `figures/fig_sharp_limits.png` | loss of block greedy on the trap family and on the 6 × 6 example, which the code calls Example 2.1 and the paper Example 3.5, with and without the prior; now Figure 1 of the paper |
| `figures/fig_toy_gaps.png`, `tables/losses.tex` | block greedy, the column methods and the pivoted ⋆<sub>M</sub>-QR factorizations (**M** = I, DFT, DCT) on block Kahan, with the loss of the natural order (blocks 1, …, k) dashed, and the devil's stairs (and the Perdigão columns of the table) |
| `figures/fig_perdigao_gaps.png`, `figures/fig_perdigao_map.png` | the same methods on the Perdigão tower problems |
| `figures/fig_bayes_bounds.png`, `tables/bounds.tex` | the lower bounds against the worst case, Bayesian problem; see Figure 5 above |
| `figures/fig_starm_checks.png` | the three instantiations of Algorithm 2 on the 18 × 6 × 3 example of `experiments/tensorqr_notebook.ipynb`: residual of the factorization identity and loss of orthogonality for every tubal column, and the structure of R̃ in (a) and (c) |
| `tables/sketch.tex` | block greedy on a sketch of the Perdigão problems |
| `tables/sketch_trap.tex` | Example 2.1 on Gaussian sketches with 12 to 768 rows |
| `tables/tensor.tex` | Algorithm 2 (a)–(c) and the ⋆<sub>M</sub>-QR methods on the trap family and the devil's stairs, with and without sketching |
| `tables/problems.tex`, `tables/verify.tex`, `tables/rr.tex`, `tables/alg2.tex` | appendix: problems, random verification, rank-revealing factors, Algorithm 2 in floating point |

These tables are LaTeX fragments that use the drafts' cross-reference macros
(`\exAlgGreedy`, `\exEqViaVq`, …).

## Layout

```
blockrr/
  core.py            volumes, Algorithm 1, enumeration, the matrix with a prior
  block_pivot.py     block-Frobenius QRCP, dgeqp3 on vec(A_j)
  starm_qr.py        pivoted ⋆_M-QR factorizations: first-slice and tube-norm pivoting
  problems.py        synthetic test problems
  perdigao.py        Perdigão data: extraction and loading
  tensor.py          the ⋆_M product; the earlier Algorithm 2 on the folded tensor
  algorithm2.py      earlier drafts: Algorithm 2, variants (a), (b), (c), identity checks
  column/            earlier drafts: Businger–Golub, dgeqp3, HQRRP, CQRRPT, sRRQR, randomized sRRQR
  sketching.py       earlier drafts: sketching operators
experiments/         scripts that produce results/, figures/ and tables/
experiments/gst/     the gate set tomography experiment: scripts, README, results of our run
results/ figures/ tables/   outputs of our runs
tests/               pytest suite
data/                where the Perdigão data go (not included)
```

## Citation

```bibtex
@misc{HaddockMurrayScott2026,
  author = {Haddock, Jamie and Murray, Riley and Scott, Mitchell T.},
  title  = {Block Column Subset Selection: Understanding Greedy Volume Pivoting},
  year   = {2026},
  note   = {Preprint}
}
```
