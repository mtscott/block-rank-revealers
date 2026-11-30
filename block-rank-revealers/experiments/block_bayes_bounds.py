#!/usr/bin/env python3
"""The bounds of Theorem 2.3 on Perdigão problem (iii), with the best known volume taken
from the block-respecting runs (run_block_baselines.py) instead of results/benchmarks.json.

    python experiments/block_bayes_bounds.py --npz data/perdigao_iop.npz

Where the optimum is not enumerated, the bounds and the greedy guarantee use the best known
volume Vhat_k in its place.  Here Vhat_k is the largest volume found by block greedy, the two
norm-based block rules and the pivoted *_M-QR rules (every first pick of the tied ones), the
methods that the experiments section compares.  The computation is analysis.bayes_bounds and
the figure make_figures.fig_bounds, unchanged.

Writes results/block_bayes_bounds.json and figures/fig_block_bayes_bounds.{pdf,png}.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import analysis as AN  # noqa: E402
import make_figures as MF  # noqa: E402
from blockrr.perdigao import MEANS, TURB, load  # noqa: E402

LN10 = AN.LN10


def results_from_block_runs(path):
    """results["pbayes"] in the layout analysis.bayes_bounds expects."""
    S = {p["key"]: p for p in json.load(open(path))["problems"]}["pbayes"]
    best = np.array(S["ref"]["best_known"])
    nan = lambda v: np.array([np.nan if x is None else x for x in v], float)
    g = np.array(S["methods"]["block greedy"]["logvol"])
    return {"pbayes": {"ks": S["ks"], "best": best, "opt": nan(S["ref"]["optimum"]),
                       "worst": nan(S["ref"]["worst"]),
                       "methods": {AN.GREEDY: {"gap": (best - g) / LN10}},
                       "random": {"median": (best - np.array(S["ref"]["random_median"])) / LN10}}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", required=True)
    ap.add_argument("--results", default=str(ROOT / "results/block_baselines.json"))
    ap.add_argument("--out", default=str(ROOT / "results/block_bayes_bounds.json"))
    args = ap.parse_args()
    P1, P2 = load(args.npz, MEANS), load(args.npz, TURB)
    probs = AN.build_problems(P1, P2)
    B = AN.bayes_bounds(probs, results_from_block_runs(args.results))
    with open(args.out, "w") as f:
        json.dump(AN.jsonable({"bayes_bounds": B}), f)
    print("wrote", args.out)
    real_save = MF.save
    MF.save = lambda fig, name: real_save(fig, "fig_block_bayes_bounds")
    MF.fig_bounds({"bayes_bounds": json.load(open(args.out))["bayes_bounds"]})
    print("wrote figures/fig_block_bayes_bounds.{pdf,png}")


if __name__ == "__main__":
    main()
