#!/usr/bin/env python3
"""Numerical check of the three instantiations of Algorithm 2 of the paper's earlier drafts.

    python experiments/fig_starm_checks.py      # writes figures/fig_starm_checks.{png,pdf}

Uses the example of experiments/tensorqr_notebook.ipynb: a random 18 x 6 x 3 tensor
(seed 1), b = 3, and k = 5 of the n = 6 tubal columns processed.

The figure's letters and blockrr's variant codes (which keep the earliest lettering):

    figure  variant                              Rotations / Scope       blockrr
    (a)     one adaptive M                       SVD, Scope = [n]        variant="c"
    (b)     facewise, M = I                      QR,  Scope = [n]        variant="a"
    (c)     adaptive M_j per tubal column        SVD, Scope = {t..n}     variant="b"

For every variant and every tubal column j, with M_j = W^T in (a), I in (b) and
W_j^T in (c), the figure shows
  (i)   the relative residual of the per-tubal-column identity
            (A x3 M_j) facewise stack(I_n(:, pi_j)) = stack(Q) facewise Rtilde(:, j, :);
  (ii)  the loss of orthogonality ||Q^T *_{M_j} Q - I||_F of Q = stack(Q) x3 M_j^{-1},
        where Q^T transposes every frontal slice and I is the identity tensor of *_{M_j}.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import make_figures as mf                       # noqa: E402  (paper style, colours, save())
from blockrr.algorithm2 import algorithm2      # noqa: E402
from blockrr.tensor import facewise, mode3, mprod, stack3, unfold1   # noqa: E402

plt = mf.plt
from matplotlib.lines import Line2D             # noqa: E402

M_, N_, B_, K_, SEED = 18, 6, 3, 5, 1           # as in tensorqr_notebook.ipynb
DARK_VIOLET = "#3d2f9c"                         # with BLUE and ORANGE: all pairs pass the dataviz validator

# paper letter: blockrr variant, colour, marker, line style, x offset, legend label.
# Colour, marker and line style follow the method: facewise is Algorithm 1, blue as in every figure.
VARIANTS = {
    "a": ("c", DARK_VIOLET, "^", (0, (1, 1.3)), -0.14, r"(a) one adaptive $\mathbf{M}$"),
    "b": ("a", mf.BLUE, "o", "-", 0.0, r"(b) facewise, $\mathbf{M}=\mathbf{I}$"),
    "c": ("b", mf.ORANGE, "s", (0, (4, 1.6)), 0.14, r"(c) adaptive $\mathbf{M}_j$ per tubal column"),
}


def checks(seed=SEED):
    """Residual of (16) and loss of orthogonality per tubal column, for each variant."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M_, N_, B_))       # the notebook's A0
    Au = unfold1(A)
    T12 = lambda X: np.transpose(X, (1, 0, 2))  # noqa: E731  frontal-slice transpose
    out = {}
    for v, (code, *_rest) in VARIANTS.items():
        r = algorithm2(Au, B_, K_, variant=code, compress=False)
        Qs, Rt = stack3(r.Q, B_), r.R
        resid, orth = [], []
        for j in range(N_):
            W = {"a": r.W[:, 0, :], "b": np.eye(B_), "c": r.W[:, j, :]}[v]
            Mj = W.T
            e = np.eye(N_)[:, [r.order[j]]]                          # I_n(:, pi_j)
            lhs = facewise(mode3(A, Mj), stack3(e, B_))              # (A x3 M_j) facewise stack(...)
            rhs = facewise(Qs, Rt[:, j:j + 1, :])                    # stack(Q) facewise Rtilde(:, j, :)
            resid.append(np.linalg.norm(lhs - rhs) / np.linalg.norm(lhs))
            Qj = mode3(Qs, W)                                        # stack(Q) x3 M_j^{-1}, M_j^{-1} = W
            Id = mode3(stack3(np.eye(M_), B_), W)                    # identity tensor of *_{M_j}
            orth.append(np.linalg.norm(mprod(T12(Qj), Qj, Mj) - Id))
        out[v] = {"order": r.order, "resid": np.array(resid), "orth": np.array(orth)}
    return out


def main():
    D = checks()
    for v, d in D.items():
        print(f"variant ({v}) pivots {[p + 1 for p in d['order']]}  residual {d['resid'].min():.1e}"
              f"-{d['resid'].max():.1e}  orthogonality {d['orth'].min():.1e}-{d['orth'].max():.1e}")
    eps = np.finfo(float).eps
    fig, axs = plt.subplots(1, 2, figsize=(mf.TEXTWIDTH, 2.3), constrained_layout=True)
    j = np.arange(1, N_ + 1)
    for ax, key, title, ylabel in (
            (axs[0], "resid", "(i) factorization residual", "relative residual"),
            (axs[1], "orth", r"(ii) loss of orthogonality of $\mathcal{Q}$",
             r"$\|\mathcal{Q}^{\top}\!\star_{\mathbf{M}_j}\mathcal{Q}-\mathcal{I}\|_F$")):
        for v, (_code, c, mk, ls, dx, _lab) in VARIANTS.items():
            ax.plot(j + dx, D[v][key], color=c, ls=ls, lw=1.0, marker=mk, ms=4.2, mew=0.85,
                    mfc=c, mec=c, zorder=4)
        ax.axhline(eps, color=mf.GRAY, lw=0.8, ls=(0, (3, 2)), zorder=2)
        ax.annotate(r"machine $\varepsilon$", xy=(N_ + 0.45, eps), xytext=(0, -2.5),
                    textcoords="offset points", ha="right", va="top", fontsize=6.5, color=mf.MUTED)
        ax.set_yscale("log")
        ax.set_ylim(1e-17, 1e-13)
        ax.set_xlim(0.5, N_ + 0.5)
        ax.set_xticks(j)
        ax.set_xlabel("tubal column $j$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    hs = [Line2D([], [], color=c, ls=ls, lw=1.0, marker=mk, ms=4.2, mfc=c, mec=c, label=lab)
          for _code, c, mk, ls, _dx, lab in VARIANTS.values()]
    fig.legend(handles=hs, loc="outside upper center", ncol=3, frameon=False,
               handlelength=2.6, columnspacing=1.4)
    mf.save(fig, "fig_starm_checks")
    print("written", mf.FIG / "fig_starm_checks.png")


if __name__ == "__main__":
    main()
