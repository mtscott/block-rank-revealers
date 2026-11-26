#!/usr/bin/env python3
"""Figures and the loss table for the block-respecting baselines (run_block_baselines.py).

    python experiments/make_block_figures.py

Reads results/block_baselines.json and writes
    figures/fig_block_toy_gaps.{pdf,png}       block Kahan and block devil's stairs
    figures/fig_block_perdigao_gaps.{pdf,png}  Perdigão (i)-(iii), if they were run
    tables/block_losses.tex                    largest loss over k, every method and problem

Style, colours and fonts are those of make_figures.py.  Every method here picks whole
blocks.  The two norm-based block rules take the orange that the column-pivoted methods had
in the older figures: block-Frobenius QRCP solid, vec-dgeqp3 dashed.  A method whose first
step is an exact tie is drawn as the median over first picks, with the range shaded on the
synthetic problems; on Perdigão, where five methods tie, the ranges are left out (as in
make_figures.py) and the table gives the worst first pick.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import make_figures as MF  # noqa: E402  (sets rcParams)

plt = MF.plt
LN10 = math.log(10.0)

MF.STYLE.update({
    "block greedy": MF.STYLE["Block greedy (Alg. 2)"],
    "block-Frobenius QRCP": (MF.ORANGE, "s", "-", True, 7),
    "vec-dgeqp3": (MF.ORANGE, "D", (0, (4, 2)), False, 7),
    "dgeqp3 (first column of a block)": (MF.GRAY, "x", (0, (1, 1.2)), True, 2),
    # the DCT takes the solid styles that the DFT had in make_figures.py (the DFT is not run)
    "first_slice|DCT": MF.STYLE["first_slice|DFT"],
    "tube_norm|DCT": MF.STYLE["tube_norm|DFT"],
})
MF.PLAIN.update({
    "block greedy": "block greedy (Alg. 1)",
    "block-Frobenius QRCP": r"block-Frobenius QRCP",
    "vec-dgeqp3": r"dgeqp3 on $[\mathrm{vec}(A_1),\dots,\mathrm{vec}(A_n)]$",
    "dgeqp3 (first column of a block)": "dgeqp3, first column of a block",
    "first_slice|DCT": r"first-slice $\star_M$-QR, $M$ = DCT",
    "tube_norm|DCT": r"tube-norm $\star_M$-QR, $M$ = DCT",
})
ORDER = ["block greedy", "block-Frobenius QRCP", "vec-dgeqp3", "first_slice|I", "first_slice|DCT",
         "tube_norm|I", "tube_norm|DCT"]
TABLE_ROWS = [  # (method key, LaTeX label)
    ("block greedy", r"block greedy (Alg.~\ref{alg:tensorqr})"),
    ("block-Frobenius QRCP", r"block-Frobenius QRCP"),
    ("vec-dgeqp3", r"\texttt{dgeqp3} on $\operatorname{vec}(\mathbf A_j)$"),
    (None, r"\multicolumn{%d}{@{}l}{pivoted $\star_{\mathbf M}$-QR factorizations:}"),
    ("first_slice|I", r"\quad first-slice, $\mathbf M=\mathbf I$"),
    ("first_slice|DCT", r"\quad first-slice, $\mathbf M=$ DCT"),
    ("tube_norm|I", r"\quad tube-norm, $\mathbf M=\mathbf I$"),
    ("tube_norm|DCT", r"\quad tube-norm, $\mathbf M=$ DCT"),
]


def load(path=ROOT / "results/block_baselines.json"):
    with open(path) as f:
        return {p["key"]: p for p in json.load(f)["problems"]}


def gaps(S, field="logvol"):
    """log10 of (method volume / best known volume), per k (<= 0)."""
    bk = np.array(S["ref"]["best_known"])
    return {nm: (np.array(m[field]) - bk) / LN10 for nm, m in S["methods"].items() if field in m}


def panel(ax, S, title, *, ylim=None, shade_enumerated=False, methods=ORDER, ranges=True):
    ks = np.array(S["ks"])
    med, lo, hi = gaps(S), gaps(S, "lo"), gaps(S, "hi")
    if shade_enumerated:
        for k, o in zip(ks, S["ref"]["optimum"]):
            if o is not None:
                ax.axvspan(k - 0.5, k + 0.5, color="#f3f2ee", lw=0, zorder=-2)
    names = [nm for nm in methods if nm in med]
    for nm in names:
        if ranges and nm in lo:
            ax.fill_between(ks, lo[nm], hi[nm], color=MF.STYLE[nm][0], alpha=0.13, lw=0, zorder=1)
    for i, nm in enumerate(names):
        MF.line(ax, ks, med[nm], nm, offset=i)
    ax.axhline(0, color=MF.INK, lw=0.6, zorder=3)
    ax.set_title(title)
    ax.set_xlim(ks[0] - 0.5, ks[-1] + 0.5)
    ax.set_xticks(ks if len(ks) <= 9 else ks[::2] if len(ks) <= 19 else ks[::4])
    ax.set_xlabel(r"number of selected blocks $k$")
    if ylim is not None:
        ax.set_ylim(*ylim)
    return names


def fig_toy(D):
    fig, axs = plt.subplots(1, 2, figsize=(MF.TEXTWIDTH, 3.35), constrained_layout=True)
    used = []
    for ax, (key, title, yl) in zip(axs, [("kahan", r"(a) block Kahan, $c=1/4$, $b=4$", (-3.45, 0.15)),
                                          ("stairs", r"(b) block devil's stairs, $b=4$", (-2.85, 0.15))]):
        used += panel(ax, D[key], title, ylim=yl)
        if key == "kahan":
            MF._kahan_natural_order(ax, {"b": 4, "ks": D[key]["ks"]})
    axs[0].set_ylabel(r"$\log_{10}\,\mathbb{V}\mathrm{ol}(\mathbf{A}_S)\,/\,\overline{V}_k$")
    names = [n for n in ORDER if n in set(used)]
    fig.legend(handles=MF.handles(names, random=False), loc="outside lower center", ncol=3,
               handlelength=2.4, columnspacing=1.0, fontsize=7)
    MF.save(fig, "fig_block_toy_gaps")


def fig_perdigao(D):
    keys = [k for k in ("pmeans", "pturb", "pbayes") if k in D]
    if not keys:
        return
    titles = {"pmeans": "(i) $u,v,w,T_s$, $b=4$", "pturb": "(ii) + second moments, $b=8$",
              "pbayes": r"(iii) Bayesian, $\alpha=3$"}
    fig, axs = plt.subplots(1, len(keys), figsize=(MF.TEXTWIDTH, 2.9), constrained_layout=True, squeeze=False)
    used = []
    for ax, key in zip(axs[0], keys):
        used += panel(ax, D[key], titles[key], shade_enumerated=True, ranges=False)
    axs[0][0].set_ylabel(r"$\log_{10}\,\mathbb{V}\mathrm{ol}(\mathbf{A}_S)\,/\,\widehat{V}_k$")
    names = [n for n in ORDER if n in set(used)]
    fig.legend(handles=MF.handles(names, random=False, exact_shade=True), loc="outside lower center", ncol=3,
               handlelength=2.4, columnspacing=1.0, fontsize=7)
    MF.save(fig, "fig_block_perdigao_gaps")


def table(D):
    """tables/block_losses.tex in the layout of the paper's Table tab:exp-losses (the lines
    between its %%BEGIN/%%END table:losses markers)."""
    syn = [c for c in (("kahan", "Kahan"), ("stairs", "stairs")) if c[0] in D]
    per = [c for c in (("pmeans", "(i)"), ("pturb", "(ii)"), ("pbayes", "(iii)")) if c[0] in D]
    cols = syn + per
    nc = len(cols) + 1
    vals = {key: {nm: float(np.max(-g)) for nm, g in gaps(D[key]).items()} for key, _ in cols}
    worst_pick = {key: {nm: float(np.max(-g)) for nm, g in gaps(D[key], "lo").items()} for key, _ in cols}
    best = {key: min(v for nm, v in vals[key].items() if nm in dict(TABLE_ROWS)) for key, _ in cols}
    gap = r"@{\hspace{1.6em}}" if syn and per else ""
    lines = [r"\begin{tabular}{@{}l" + "r" * len(syn) + gap + "r" * len(per) + "@{}}", r"\toprule"]
    if syn and per:
        lines += [r" & \multicolumn{%d}{c}{synthetic (\S\ref{sec:exp-synthetic})} & "
                  r"\multicolumn{%d}{c@{}}{Perdig\~ao (\S\ref{sec:exp-perdigao})}\\" % (len(syn), len(per)),
                  r"\cmidrule(r{1.6em}){2-%d}\cmidrule(l){%d-%d}" % (len(syn) + 1, len(syn) + 2, nc)]
    lines += ["method & " + " & ".join(lab for _, lab in cols) + r"\\", r"\midrule"]
    for nm, lab in TABLE_ROWS:
        if nm is None:
            lines.append(r"\addlinespace[2pt]")
            lines.append((lab % nc) + r"\\")
            continue
        cells = []
        for key, _ in cols:
            v = vals[key][nm]
            s = f"{v:.2f}"
            if abs(v - best[key]) < 5e-3:
                s = r"\textbf{" + s + "}"
            if nm in worst_pick[key]:
                s += f" ({worst_pick[key][nm]:.2f})"
            cells.append(s)
        lines.append(lab + " & " + " & ".join(cells) + r"\\")
    lines.append(r"\midrule")

    def l10max(S, ref, mark_partial=False):
        """max_k log10 Vhat_k / ref_k over the budgets where ref is known (dagger if not all)."""
        bk = np.array(S["ref"]["best_known"])
        r = S["ref"][ref]
        idx = [i for i, x in enumerate(r) if x is not None]
        v = max((bk[i] - r[i]) / LN10 for i in idx)
        return f"{v:.1f}" + (r"$^{\dagger}$" if mark_partial and len(idx) < len(r) else "")
    lines.append(r"random $k$-set (median) & " + " & ".join(l10max(D[k], "random_median") for k, _ in cols) + r"\\")
    lines.append(r"worst $k$-set, $\underline V_k$ & "
                 + " & ".join(l10max(D[k], "worst", True) for k, _ in cols) + r"\\")
    lines.append(r"\midrule")

    def attained(S):
        opt = S["ref"]["optimum"]
        lv = S["methods"]["block greedy"]["logvol"]
        en = [i for i, o in enumerate(opt) if o is not None]
        return f"{sum(abs(lv[i] - opt[i]) <= 1e-8 * max(1, abs(opt[i])) for i in en)}/{len(en)}"
    lines.append(r"greedy attains $\overline V_k$ & " + " & ".join(attained(D[k]) for k, _ in cols) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "tables/block_losses.tex"
    out.parent.mkdir(exist_ok=True)
    out.write_text("% largest loss over k, max_k log10 Vhat_k / Vol(A_S); written by make_block_figures.py\n"
                   "% (x): worst first pick, for methods whose first step is an exact tie\n"
                   + "\n".join(lines) + "\n")
    print("wrote", out)


def main():
    D = load()
    fig_toy(D)
    fig_perdigao(D)
    table(D)


if __name__ == "__main__":
    main()
