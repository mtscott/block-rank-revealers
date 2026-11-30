"""Analysis of a run: tables, the numbers quoted in the paper, and the figure.

    python analyze.py RUN_DIR [--out DIR]

Reads the artifacts of the other stages in RUN_DIR, also of a run that is still going or was
stopped early, and needs only NumPy and Matplotlib. It writes, in DIR (default: RUN_DIR/analysis),

    numbers.json            every number the tables and the figure use
    tables.md               the same as markdown tables
    table_rows.tex          the rows of the paper's table, for the first data-generating model
    quoted_in_paper.md      every number the paper's text states about the experiment, recomputed
    fig_gst_heldout.pdf     the figure: Fisher log-volume and held-out TVD against the budget
    fig_gst_heldout.png     (600 dpi, the format the paper includes)

A fit is treated as failed, and left out of every table, if its deviance 2*Delta(log L) on the
fitted circuits exceeds twice their number of independent outcomes (7 per circuit). A fit that
found a maximum of the likelihood has a deviance below that number. The failed fits are listed
in numbers.json and tables.md.

The figure uses the style of the paper's other experiment figures (../make_figures.py): Latin
Modern, the same colour for the same method (block greedy blue, block-Frobenius QRCP orange,
random gray dotted), and a black dashed line for the "natural order" baseline, here the
shortest circuits.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

RULES = ("volume", "frobenius", "shortest", "random0", "random1")
SHOWN = ("volume", "frobenius", "random", "shortest")          # "random" is the mean of the random orders
LENGTHS = (1, 2, 4, 8, 16, 32)
FAMILIES = ((0, "simultaneous"), (1, "mixed_edge"))


def tv(diff: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(diff).sum(axis=1)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def load(run: Path) -> dict:
    cfg = json.loads((run / "config.json").read_text())
    spam, = cfg["spam_cases"]
    with np.load(run / "design" / "pool.npz") as z:
        pool = {k: z[k] for k in z.files if k != "circuits"}
    held = pool["heldout"].astype(bool)
    design = json.loads((run / "design" / "summary.json").read_text())
    with np.load(run / "design" / spam / "orders.npz") as z:
        orders = {k[len("order_"):]: z[k] for k in z.files if k.startswith("order_")}
        curves = {k[len("log10_volume_"):]: z[k] for k in z.files if k.startswith("log10_volume_")}
        grid = z["grid"]
    with np.load(run / "design" / spam / "spectra.npz") as z:
        spectra = {k: z[k] for k in z.files}
    with np.load(run / "design" / spam / "design_point.npz") as z:
        p_design, p_ideal = z["probabilities"], z["ideal_probabilities"]

    fits, failed = {}, []
    for path in sorted(glob.glob(str(run / "fits" / spam / "r*" / "k*" / "*" / "result.json"))):
        r = json.loads(Path(path).read_text())
        if r.get("state", "done") != "done" or "heldout_tvd_mean" not in r:
            continue
        key = (r["replicate"], r["budget"], r["rule"])
        if r["two_delta_logl"] > 2 * 7 * r["budget"]:
            failed.append({"replicate": r["replicate"], "budget": r["budget"], "rule": r["rule"],
                           "two_delta_logl": r["two_delta_logl"], "independent_outcomes": 7 * r["budget"],
                           "heldout_tvd_mean": r["heldout_tvd_mean"],
                           "optimizer_messages": r.get("optimizer_messages")})
            continue
        with np.load(Path(path).parent / "tvd.npz") as z:
            t, in_design = z["tvd"], z["in_design"]
        assert in_design.sum() == r["budget"] and not (in_design & held).any()
        assert abs(t[held].mean() - r["heldout_tvd_mean"]) < 1e-12
        fits[key] = {"result": r, "tvd": t, "in_design": in_design}

    data = {}
    for rep in range(cfg["truth"]["replicates"]):
        d = run / "data" / spam / f"r{rep}"
        if (d / "DONE.json").exists():
            data[rep] = {"truth": np.load(d / "probabilities.npy"), "counts": np.load(d / "counts.npy")}
    return {"cfg": cfg, "pool": pool, "held": held, "design": design, "orders": orders, "curves": curves,
            "grid": grid, "spectra": spectra, "p_design": p_design, "p_ideal": p_ideal, "fits": fits,
            "failed": failed, "data": data, "spam": spam}


# --------------------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------------------

def heldout_mean(R: dict, rep: int, k: int, rule: str, mask=None):
    """Mean TVD over held-out circuits (optionally a subset); 'random' averages the random orders."""
    held = R["held"] if mask is None else (R["held"] & mask)
    if not held.any():
        return None
    names = [r for r in RULES if r.startswith("random")] if rule == "random" else [rule]
    vals = [R["fits"][(rep, k, n)]["tvd"][held].mean() for n in names if (rep, k, n) in R["fits"]]
    return float(np.mean(vals)) if len(vals) == len(names) else None


def numbers(R: dict) -> dict:
    cfg, pool, held = R["cfg"], R["pool"], R["held"]
    budgets = cfg["budgets"]
    reps = sorted({rep for rep, _, _ in R["fits"]})
    fam, L, depth = pool["family"], pool["length"], pool["depth"]
    out = {"spam": R["spam"], "budgets": budgets, "replicates_with_fits": reps,
           "fits_used": len(R["fits"]), "fits_failed": R["failed"],
           "pool": {"size": int(len(fam)), "heldout": int(held.sum()), "candidates": int((~held).sum()),
                    "by_family": {name: int((fam == f).sum()) for f, name in FAMILIES},
                    "heldout_by_family": {name: int((held & (fam == f)).sum()) for f, name in FAMILIES},
                    "heldout_by_length": {int(l): int((held & (L == l)).sum()) for l in LENGTHS},
                    "max_depth": int(depth.max())},
           "num_params": R["design"]["spam"][R["spam"]]["num_params"], "shots": cfg["shots"]}

    complete = [rep for rep in reps if all((rep, k, r) in R["fits"] for k in budgets for r in RULES)]
    out["complete_replicates"] = complete

    table = {}
    for rep in reps:
        table[rep] = {}
        for k in budgets:
            row = {rule: heldout_mean(R, rep, k, rule) for rule in SHOWN + RULES}
            if any(v is not None for v in row.values()):
                table[rep][k] = row
    out["heldout_tvd"] = table

    out["ratio_to_greedy"] = {
        rep: {k: {rule: (row[rule] / row["volume"] if row[rule] and row["volume"] else None)
                  for rule in ("frobenius", "random", "shortest")} for k, row in rows.items()}
        for rep, rows in table.items()}

    out["heldout_tvd_by_length"] = {
        rep: {k: {rule: {int(l): heldout_mean(R, rep, k, rule, L == l) for l in LENGTHS} for rule in SHOWN}
              for k in rows} for rep, rows in table.items()}
    out["heldout_tvd_by_family"] = {
        rep: {k: {rule: {name: heldout_mean(R, rep, k, rule, fam == f) for f, name in FAMILIES} for rule in SHOWN}
              for k in rows} for rep, rows in table.items()}

    # relative difference of the later replicates from the first, where both have a fit
    if len(reps) > 1:
        base = reps[0]
        diffs = {}
        for rep in reps[1:]:
            for k, row in table[rep].items():
                for rule in SHOWN:
                    a, b = table[base].get(k, {}).get(rule), row.get(rule)
                    if a and b:
                        diffs[f"r{rep} k{k} {rule}"] = b / a - 1
        out["replicate_relative_difference"] = diffs
        out["replicate_max_abs_relative_difference"] = max((abs(v) for v in diffs.values()), default=None)

    # fraction of held-out circuits on which block greedy has the smaller TVD
    wins = {}
    for rep in reps:
        for k in budgets:
            for other in ("shortest", "random0", "random1", "frobenius"):
                a, b = R["fits"].get((rep, k, "volume")), R["fits"].get((rep, k, other))
                if a and b:
                    wins[f"r{rep} k{k} vs {other}"] = float(np.mean(a["tvd"][held] < b["tvd"][held]))
    out["fraction_of_heldout_circuits_where_greedy_is_better"] = wins

    # sampling error of the held-out mean, and budgets at which another rule matches block greedy
    rel_se = {}
    for (rep, k, rule), f in R["fits"].items():
        t = f["tvd"][held]
        rel_se[f"r{rep} k{k} {rule}"] = float(t.std(ddof=1) / math.sqrt(len(t)) / t.mean())
    out["relative_standard_error_of_heldout_mean"] = {"min": min(rel_se.values()), "max": max(rel_se.values())}
    match = {}
    for rep in complete:
        ks = np.array(budgets, dtype=float)
        for rule in ("random", "shortest"):
            y = np.array([table[rep][k][rule] for k in budgets])
            for k in budgets:
                target = table[rep][k]["volume"]
                if y[-1] <= target <= y[0]:
                    kk = math.exp(np.interp(-math.log(target), -np.log(y), np.log(ks)))
                    match[f"r{rep} {rule} matches greedy at {k}"] = {"circuits": kk, "factor": kk / k}
                else:
                    match[f"r{rep} {rule} matches greedy at {k}"] = None
        out.setdefault("loglog_slope", {})[rep] = {
            rule: float(np.polyfit(np.log(ks), np.log([table[rep][k][rule] for k in budgets]), 1)[0])
            for rule in SHOWN}
    out["budget_to_match_greedy_loglog_interpolation"] = match

    # baselines that need no fit
    base = {}
    for rep, d in R["data"].items():
        freq = d["counts"] / d["counts"].sum(axis=1, keepdims=True)
        base[rep] = {"ideal_model": float(tv(R["p_ideal"] - d["truth"])[held].mean()),
                     "design_point_model": float(tv(R["p_design"] - d["truth"])[held].mean()),
                     "sampled_frequencies": float(tv(freq - d["truth"])[held].mean())}
    out["baselines_heldout_tvd"] = base

    # the designs themselves
    vol = R["design"]["spam"][R["spam"]]["log10_volume_at_budgets"]
    out["log10_volume"] = {k: {rule: vol[rule][str(k)] for rule in RULES} for k in budgets}
    for k in budgets:
        out["log10_volume"][k]["random"] = float(np.mean([vol[r][str(k)] for r in RULES if r.startswith("random")]))
    grid = [int(g) for g in R["grid"]]
    reach = {}
    for k in budgets:
        target = R["curves"]["volume"][grid.index(k)]
        reach[k] = {rule: next((g for g, v in zip(grid, R["curves"][rule]) if v >= target), None)
                    for rule in ("frobenius", "random0", "random1", "shortest")}
    out["first_grid_budget_reaching_greedy_volume"] = {"grid_step": grid[1] - grid[0], "by_greedy_budget": reach}
    ridge = cfg["ridge"]
    sb = [int(b) for b in R["spectra"]["budgets"]]
    out["eigenvalues_above_ridge"] = {k: {rule: int((R["spectra"][rule][sb.index(k)] > ridge).sum()) for rule in RULES}
                                      for k in budgets}
    comp = {}
    for rule in RULES:
        comp[rule] = {}
        for k in budgets:
            sel = R["orders"][rule][:k]
            comp[rule][k] = {"simultaneous_count": int((fam[sel] == 0).sum()),
                             "mixed_edge_fraction": float(np.mean(fam[sel] == 1)),
                             "length_32_fraction": float(np.mean(L[sel] == 32)),
                             "max_length": int(L[sel].max()), "max_depth": int(depth[sel].max()),
                             "mean_depth": float(depth[sel].mean())}
    out["design_composition"] = comp
    out["greedy_frobenius_overlap"] = {k: int(len(set(R["orders"]["volume"][:k]) & set(R["orders"]["frobenius"][:k])))
                                       for k in budgets}
    out["fit_minutes"] = {"min": min(f["result"]["seconds_fit"] for f in R["fits"].values()) / 60,
                          "max": max(f["result"]["seconds_fit"] for f in R["fits"].values()) / 60}
    opt = [(f["result"]["optimizations_at_iteration_cap"], len(f["result"]["optimizer_messages"]))
           for f in R["fits"].values()]
    out["optimizations_at_iteration_cap"] = {"capped": int(sum(a for a, _ in opt)), "of": int(sum(b for _, b in opt))}
    return out


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------

LABEL = {"volume": "block greedy", "frobenius": "block-Frobenius QRCP", "random": "random order (mean of two)",
         "shortest": "shortest circuits", "random0": "random order 0", "random1": "random order 1"}


def _md(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(header))) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def tables(N: dict) -> str:
    f = lambda x, d=2: "" if x is None else f"{1e3 * x:.{d}f}"
    parts = [f"# Tables for the `{N['spam']}` SPAM case\n",
             f"{N['fits_used']} fits used; {len(N['fits_failed'])} left out as failed "
             f"({', '.join('replicate {replicate}, {budget} circuits, {rule}'.format(**x) for x in N['fits_failed']) or 'none'}).\n"]
    for rep, rows in N["heldout_tvd"].items():
        parts.append(f"\n## Mean held-out TVD (×10⁻³), replicate {rep}\n")
        parts.append(_md(["Circuits"] + [LABEL[r] for r in SHOWN],
                         [[k] + [f(row[r]) for r in SHOWN] for k, row in rows.items()]))
        parts.append(f"\nRatio to block greedy, replicate {rep}\n")
        parts.append(_md(["Circuits"] + [LABEL[r] for r in ("frobenius", "random", "shortest")],
                         [[k] + ["" if v is None else f"{v:.2f}" for v in N["ratio_to_greedy"][rep][k].values()]
                          for k in rows]))
    parts.append("\n## Fisher log₁₀-volume at the design point\n")
    parts.append(_md(["Circuits"] + [LABEL[r] for r in SHOWN],
                     [[k] + [f"{row[r]:.1f}" for r in SHOWN] for k, row in N["log10_volume"].items()]))
    parts.append("\n## Eigenvalues of the unregularized information matrix above the ridge\n")
    parts.append(_md(["Circuits"] + [LABEL[r] for r in RULES],
                     [[k] + [row[r] for r in RULES] for k, row in N["eigenvalues_above_ridge"].items()]))
    rep = N["replicates_with_fits"][0]
    for rule in SHOWN:
        parts.append(f"\n## Mean held-out TVD (×10⁻³) by germ-power depth, replicate {rep}, {LABEL[rule]}\n")
        parts.append(_md(["Circuits"] + [f"L={l}" for l in LENGTHS],
                         [[k] + [f(by[rule][l]) for l in LENGTHS] for k, by in N["heldout_tvd_by_length"][rep].items()]))
    parts.append("\n## Held-out TVD of baselines that need no fit\n")
    parts.append(_md(["Replicate", "ideal model", "design-point model", "sampled frequencies"],
                     [[r] + [f"{v:.4f}" for v in b.values()] for r, b in N["baselines_heldout_tvd"].items()]))
    return "".join(parts)


def quoted(N: dict, pool_info: dict | None) -> str:
    """The numbers and claims that the text and captions of the paper's GST section state, recomputed."""
    reps = N["replicates_with_fits"]
    first = reps[0]
    T, B = N["heldout_tvd"][first], N["budgets"]
    full = [k for k in B if k in T and all(T[k][r] is not None for r in SHOWN)]
    title = "# What the paper's section on gate set tomography states, recomputed\n"
    if not full:
        return title + f"\nNo budget has fits of all four orders for replicate {first} yet.\n"
    kmin, kmax = full[0], full[-1]
    V = N["log10_volume"]
    lines = [title,
             f"From {N['fits_used']} fits; first data-generating model = replicate {first}, with all four orders at "
             f"budgets {full}. TVDs are in units of 10⁻³, as in the table.\n"]
    add = lines.append
    P = N["pool"]
    add(f"- Pool: {P['size']:,} candidates, {P['by_family']['simultaneous']:,} single-edge and "
        f"{P['by_family']['mixed_edge']:,} multi-edge; {P['heldout']:,} held out, {P['candidates']:,} selectable; "
        f"{N['num_params']:,} parameters; {N['shots']:,} shots.")
    same = all(max(V[k]["volume"], V[k]["frobenius"]) > V[k]["random"] > V[k]["shortest"]
               and min(V[k]["volume"], V[k]["frobenius"]) > V[k]["random"]
               and max(T[k]["volume"], T[k]["frobenius"]) < T[k]["random"] < T[k]["shortest"] for k in full)
    add(f"- \"At every budget the two quantities rank the rules alike: the two pivot rules, then a random order, "
        f"then the shortest circuits\": {same}.")
    for kg, rule in ((500, "shortest"), (1000, "random")):
        if kg not in full:
            continue
        better = [k for k in full if T[k][rule] >= T[kg]["volume"]]
        add(f"- Block greedy at {kg}: {1e3 * T[kg]['volume']:.2f}. The {rule} order: "
            + ", ".join(f"{k}: {1e3 * T[k][rule]:.2f}" for k in full) + f". Largest {rule} budget it beats or ties: "
            f"{max(better) if better else None}.")
    comp = N["design_composition"]
    add(f"- The {kmax} shortest candidates have at most {comp['shortest'][kmax]['max_depth']} layers. "
        f"(Not in the paper: the deepest candidate has {P['max_depth']}.)")
    add(f"- Single-edge circuits among the first {kmin}: block-Frobenius {comp['frobenius'][kmin]['simultaneous_count']}, "
        f"block greedy {comp['volume'][kmin]['simultaneous_count']}.")
    eig = N["eigenvalues_above_ridge"]
    add(f"- Eigenvalues above α⁻² at {kmin}: block-Frobenius {eig[kmin]['frobenius']:,}, block greedy {eig[kmin]['volume']:,}.")
    if pool_info:
        add(f"- Block ranks: single-edge {sorted(int(r) for r in pool_info['block_ranks']['simultaneous'])}, "
            f"multi-edge {sorted(int(r) for r in pool_info['block_ranks']['mixed_edge'])}. (Not in the paper: "
            f"the information matrix of all {pool_info['groups']['candidates']['circuits']:,} candidates has "
            f"rank {pool_info['groups']['candidates']['rank']:,}.)")
    else:
        add("- Block ranks: run pool_information.py.")
    se = N["relative_standard_error_of_heldout_mean"]
    add(f"- Table caption, standard error of a held-out mean: {100 * se['min']:.1f}% to {100 * se['max']:.1f}% of its value.")
    base = N["baselines_heldout_tvd"][first]
    add(f"- Horizontal line of the figure, sampled frequencies from {N['shots']:,} shots: "
        f"{1e3 * base['sampled_frequencies']:.1f}.")
    for rep in reps[1:]:
        rows = N["heldout_tvd"][rep]
        have = {rule: [k for k in B if rows.get(k, {}).get(rule) is not None] for rule in SHOWN}
        add(f"- Replicate {rep} has fits at: " + "; ".join(f"{LABEL[r]} {have[r]}" for r in SHOWN) + ".")
        diffs = [v for key, v in N.get("replicate_relative_difference", {}).items() if key.startswith(f"r{rep} ")]
        if diffs:
            add(f"- Replicate {rep} against replicate {first}: largest relative difference {100 * max(abs(v) for v in diffs):.1f}%.")
    for x in N["fits_failed"]:
        add(f"- Fit left out as failed: replicate {x['replicate']}, {x['budget']} circuits, {x['rule']}; "
            f"held-out TVD {1e3 * x['heldout_tvd_mean']:.0f}.")
    if not N["fits_failed"]:
        add("- Fits left out as failed: none.")
    return "\n".join(lines) + "\n"


def latex_rows(N: dict, rep) -> str:
    """Rows of the paper's table: log10 volume of each design, then held-out TVD in units of 1e-3."""
    lines = []
    for k in N["budgets"]:
        t = N["heldout_tvd"].get(rep, {}).get(k)
        if t is None or any(t[r] is None for r in SHOWN):
            continue
        v = N["log10_volume"][k]
        lines.append(f"    {k:<4d} & " + " & ".join(f"{v[r]:4.0f}" for r in SHOWN) + " & "
                     + " & ".join(f"{1e3 * t[r]:5.2f}" for r in SHOWN) + r" \\")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------------------

def figure(R: dict, N: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullFormatter
    from PIL import Image

    lm = sorted({f for g in ("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf",
                             "/usr/share/texlive/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf",
                             "/usr/local/texlive/*/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf",
                             "/Library/TeX/Root/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf")
                 for f in glob.glob(g)})
    for f in lm:
        fm.fontManager.addfont(f)
    fm.fontManager.ttflist = [e for e in fm.fontManager.ttflist
                              if not (e.name == "Latin Modern Roman" and "lmroman10-" not in e.fname)]
    fm.fontManager._findfont_cached.cache_clear()
    INK, INK2, GRAY = "#0b0b0b", "#52514e", "#7a7974"
    BLUE, ORANGE = "#2a78d6", "#eb6834"
    plt.rcParams.update({
        "font.family": "Latin Modern Roman" if lm else "serif", "mathtext.fontset": "cm",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.labelcolor": INK, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e8e7e3", "grid.linewidth": 0.5,
        "legend.frameon": False, "pdf.fonttype": 3, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "lines.solid_capstyle": "round",
        "axes.titlelocation": "left", "axes.titlepad": 4,
    })
    textwidth = 390 / 72.27                                    # elsarticle preprint, 12pt
    # colour, marker, line style, filled marker, z-order; the palette was checked with the dataviz
    # validator (blue/orange pass every check; the two neutrals differ from both and from each other)
    style = {"volume": (BLUE, "o", "-", True, 9), "frobenius": (ORANGE, "s", "-", True, 6),
             "random": (GRAY, "D", (0, (1, 1.4)), True, 4), "shortest": (INK, "v", (0, (3, 2)), True, 5)}
    label = {"volume": "block greedy (Alg. 1)", "frobenius": "block-Frobenius QRCP",
             "random": "random order (mean of two)", "shortest": "shortest circuits"}

    budgets = N["budgets"]
    reps = N["replicates_with_fits"]
    grid = np.array(R["grid"])
    curves = dict(R["curves"])
    curves["random"] = np.mean([v for k, v in curves.items() if k.startswith("random")], axis=0)

    fig, axs = plt.subplots(1, 2, figsize=(textwidth, 2.55), constrained_layout=True)

    ax = axs[0]
    for rule in ("shortest", "random", "frobenius", "volume"):
        c, mk, ls, _, z = style[rule]
        shown = grid >= budgets[0]
        ax.plot(grid[shown], curves[rule][shown], color=c, ls=ls, lw=1.25, zorder=z)
        at = [list(grid).index(k) for k in budgets]
        ax.plot(grid[at], curves[rule][at], ls="none", marker=mk, ms=3.6, mew=0.85, mfc=c, mec=c, zorder=z)
    ax.set_xscale("log")
    ax.set_ylabel(r"$\log_{10}$ volume")
    ax.set_title("(a) Fisher log-volume of the design")
    ax.set_ylim(0, None)

    ax = axs[1]
    for rule in ("shortest", "random", "frobenius", "volume"):
        c, mk, ls, _, z = style[rule]
        for i, rep in enumerate(reps):
            ks = [k for k in budgets if N["heldout_tvd"][rep].get(k, {}).get(rule) is not None]
            y = [1e3 * N["heldout_tvd"][rep][k][rule] for k in ks]      # units of 1e-3, as in the paper's table
            if i == 0:
                ax.plot(ks, y, color=c, ls=ls, lw=1.25, marker=mk, ms=3.6, mew=0.85, mfc=c, mec=c, zorder=z)
            else:
                ax.plot(ks, y, ls="none", marker=mk, ms=5.4, mew=0.7, mfc="none", mec=c, zorder=z + 10)
    freq = 1e3 * N["baselines_heldout_tvd"][reps[0]]["sampled_frequencies"]
    ax.axhline(freq, color=INK2, lw=0.6, zorder=2)
    ax.annotate(f"sampled frequencies, {N['shots']:,} shots", xy=(budgets[-1] * 1.1, freq), xytext=(0, 2),
                textcoords="offset points", fontsize=6.8, color=INK2, va="bottom", ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    yt = [m * 10.0 ** e for e in range(-3, 4) for m in (1, 2, 5) if lo <= m * 10.0 ** e <= hi]
    if yt:                                                      # plain labels at 1, 2, 5, 10, 20, ...
        ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.set_yticklabels([f"{v:g}" for v in yt])
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(r"mean TVD ($\times 10^{-3}$)")
    ax.set_title("(b) fitted models on held-out circuits")

    # a tick at every budget; one that would crowd the next (3,000 beside 4,000) gets no label
    crowded = [k for k, following in zip(budgets, budgets[1:]) if following < 1.5 * k]
    labelled = [k for k in budgets if k not in crowded]
    for ax in axs:
        ax.xaxis.set_major_locator(FixedLocator(labelled))
        ax.xaxis.set_minor_locator(FixedLocator(crowded))
        ax.set_xticklabels([str(k) for k in labelled])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(budgets[0] * 0.88, budgets[-1] * 1.12)
        ax.set_xlabel("circuits in the design $k$")

    hs = [Line2D([], [], color=style[r][0], ls=style[r][2], lw=1.25, marker=style[r][1], ms=4, mew=0.85,
                 mfc=style[r][0], mec=style[r][0], label=label[r]) for r in SHOWN]
    if len(reps) > 1:
        hs.append(Line2D([], [], ls="none", marker="o", ms=5.4, mew=0.7, mfc="none", mec=INK2,
                         label="second data-generating model"))
    fig.legend(handles=hs, loc="outside lower center", ncol=3, handlelength=2.4, columnspacing=1.2, fontsize=7.2)

    fig.savefig(out / "fig_gst_heldout.pdf", metadata={"CreationDate": None})
    png = out / "fig_gst_heldout.png"
    fig.savefig(png, dpi=600)
    plt.close(fig)
    with Image.open(png) as im:                                 # opaque background: drop the alpha channel
        rgb = im.convert("RGB")
    rgb.save(png, dpi=(600, 600), optimize=True)


# --------------------------------------------------------------------------------------

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="where to write (default: RUN_DIR/analysis)")
    args = parser.parse_args(argv)
    run = args.run_dir.resolve()
    out = args.out or run / "analysis"
    R = load(run)
    if not R["fits"]:
        raise SystemExit(f"{run} has no finished fits")
    out.mkdir(parents=True, exist_ok=True)
    N = numbers(R)
    (out / "numbers.json").write_text(json.dumps(N, indent=1, default=float) + "\n")
    (out / "tables.md").write_text(tables(N), encoding="utf-8")
    (out / "table_rows.tex").write_text(latex_rows(N, N["replicates_with_fits"][0]))
    pool_info = out / "pool_information.json"
    (out / "quoted_in_paper.md").write_text(
        quoted(N, json.loads(pool_info.read_text()) if pool_info.exists() else None), encoding="utf-8")
    figure(R, N, out)
    print(f"{N['fits_used']} fits used, {len(N['fits_failed'])} failed; wrote {out}")


if __name__ == "__main__":
    main()
