#!/usr/bin/env python3
"""Block greedy against block-respecting baselines: every method picks whole blocks.

    python experiments/run_block_baselines.py                               # synthetic, ~3 min
    python experiments/run_block_baselines.py --npz data/perdigao_iop.npz   # + Perdigão

Methods (each returns a block order; the volume of its first k blocks is recorded):

    block greedy            Algorithm 1 = Algorithm 2: argmax_j log det(C_j^T C_j)
    block-Frobenius QRCP    block QR, argmax_j ||C_j||_F^2 (block_pivot.block_fro_qrcp)
    vec-dgeqp3              dgeqp3 on [vec(A_1), ..., vec(A_n)] (block_pivot.vec_geqp3)
    pivoted *_M-QR          first-slice and tube-norm pivoting, M = I and the DCT (starm_qr)

C_j is the residual of block j after projecting out the blocks already chosen.  The
column-pivoted methods of the older benchmark (which select a block when the first of its
columns is pivoted) are left out; ``--with-column`` adds dgeqp3 in that sense for reference.

Ties.  When the first step of a method is an exact tie (relative spread of the tied scores
below 1e-10), the method is run once from every tied first pick and then continues by its
own rule; the record holds the median, smallest and largest volume over first picks and the
run that the library's own tie-break gives.  This happens on the standardized Perdigão
problems (every block has the same Frobenius norm) and on the unperturbed Kahan matrix.
The perturbed Kahan matrix is not replayed: its perturbation (relative size ~1e-14, below
the tie tolerance) is there to break the ties in favour of the natural order.

Writes results/block_baselines.json (log Vol in natural log, k = 1..K).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import blockrr  # noqa: E402
from blockrr import block_pivot as BP, core, problems as P, starm_qr as SM  # noqa: E402
from blockrr.column import get  # noqa: E402

TIE_RTOL = 1e-10


# ------------------------------------------------------------------ methods
# each entry: label -> (order(R0, b, K, first), step-1 scores(R0, b), family)

def _fro2(R0, b):
    n = R0.shape[1] // b
    return np.array([np.linalg.norm(R0[:, core.block_cols(j, b)]) ** 2 for j in range(n)])


def _greedy(R0, b, K, first):
    if first is not None:
        raise ValueError("block greedy is never tied in these problems")
    return core.block_greedy_qr(R0, b, K, mode="householder")["pi"][:K]


def _greedy_scores(R0, b):
    n = R0.shape[1] // b
    return np.array([core.log_vol(R0[:, core.block_cols(j, b)]) for j in range(n)])


def _starm(rule, tn):
    def order(R0, b, K, first):
        return SM.starm_qr(R0, b, transform_name=tn, rule=rule, k=K, first=first)["order"][:K]

    def scores(R0, b):
        M = SM.transform(tn, b)
        T = SM.mode3(SM.fold1(R0, b).astype(complex if np.iscomplexobj(M) else float), M)
        sq = np.abs(T) ** 2
        return sq[:, :, 0].sum(0) if rule == "first_slice" else sq.sum(axis=(0, 2))
    return order, scores


def _geqp3_cols(R0, b, K, first):
    if first is not None:
        raise ValueError("not replayed")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = get("geqp3")(R0, want_q=False).p
    return core.induced_block_order(p, b)[:K]


METHODS = {
    "block greedy": (_greedy, _greedy_scores, "paper"),
    "block-Frobenius QRCP": (lambda R0, b, K, f: BP.block_fro_qrcp(R0, b, K, first=f, compress=False)["order"][:K],
                             _fro2, "block-norm"),
    "vec-dgeqp3": (lambda R0, b, K, f: BP.vec_geqp3(R0, b, first=f, compress=False)["order"][:K],
                   _fro2, "block-norm"),
}
for _rule in ("first_slice", "tube_norm"):
    for _tn in ("I", "DCT"):   # the DCT is the real analogue of the DFT; the DFT is not run
        METHODS[f"{_rule}|{_tn}"] = (*_starm(_rule, _tn), "starM")


def tied_first_picks(scores):
    s = np.asarray(scores, float)
    top = np.max(s)
    tied = np.flatnonzero(s >= top - TIE_RTOL * max(abs(top), 1e-300))
    return [int(j) for j in tied]


def prefix_logvols(R0, order, b, K):
    """log Vol of the first t blocks of order, t = 1..K, from one QR of their columns."""
    cols = core.cols_of(order[:K], b)
    d = np.log(np.abs(np.diag(np.linalg.qr(R0[:, cols], mode="r"))))
    return np.add.reduceat(d, np.arange(0, K * b, b)).cumsum()


# ------------------------------------------------------------------ one problem

def run_problem(key, name, A, b, *, K=None, desc="", with_column=False, replay_ties=True,
                exhaustive_limit=200_000):
    t0 = time.time()
    A = np.asarray(A, dtype=float)
    R0 = core.compress(A)
    n = A.shape[1] // b
    K = min(K or n - 1, n - 1, R0.shape[0] // b)
    ks = list(range(1, K + 1))
    out = {"key": key, "name": name, "desc": desc, "m": A.shape[0], "n": n, "b": b, "ks": ks,
           "methods": {}, "ref": {}}
    methods = dict(METHODS)
    if with_column:
        methods["dgeqp3 (first column of a block)"] = (_geqp3_cols, None, "column")

    # Algorithm 2 (all variants) must agree with Algorithm 1
    alg1 = prefix_logvols(R0, _greedy(R0, b, K, None), b, K)
    for v in blockrr.VARIANTS:
        lv2 = np.array(blockrr.algorithm2(R0, b, K, variant=v).log_volumes)
        if np.max(np.abs(lv2 - alg1)) > 1e-8 * max(1.0, np.max(np.abs(alg1))):
            raise RuntimeError(f"[{key}] Algorithm 2 ({v}) disagrees with Algorithm 1")

    for label, (order_fn, score_fn, family) in methods.items():
        default = order_fn(R0, b, K, None)
        rec = {"family": family, "order": [int(j) for j in default],
               "default": prefix_logvols(R0, default, b, K).tolist()}
        tied = tied_first_picks(score_fn(R0, b)) if (score_fn is not None and replay_ties) else [default[0]]
        if len(tied) > 1:
            runs = np.array([prefix_logvols(R0, order_fn(R0, b, K, j), b, K) for j in tied])
            # with ties at later steps too (unperturbed Kahan) rounding can steer the replay elsewhere
            rec["replay_matches_default"] = bool(np.allclose(runs[tied.index(default[0])], rec["default"], atol=1e-8))
            if not rec["replay_matches_default"]:
                print(f"  [{key}] {label}: replay from the default first pick differs (later ties)", flush=True)
            rec.update(logvol=np.median(runs, 0).tolist(), lo=runs.min(0).tolist(), hi=runs.max(0).tolist(),
                       n_first_picks=len(tied))
        else:
            rec["logvol"] = rec["default"]
        out["methods"][label] = rec

    rng = np.random.default_rng(123)
    rnd = np.array([[core.random_selection(R0, b, k, rng) for k in ks] for _ in range(200)])
    out["ref"]["random_median"] = np.median(rnd, 0).tolist()
    opt, worst = [], []
    for k in ks:
        e = core.exhaustive(R0, b, k, limit=exhaustive_limit)
        opt.append(None if e is None else float(e["opt"]))
        worst.append(None if e is None else float(e["worst"]))
    out["ref"]["optimum"], out["ref"]["worst"] = opt, worst
    allruns = [m.get("hi", m["logvol"]) for m in out["methods"].values()]
    best = np.max(np.array(allruns), 0)
    out["ref"]["best_known"] = [max(bk, o) if o is not None else bk for bk, o in zip(best.tolist(), opt)]
    out["seconds"] = round(time.time() - t0, 1)
    print(f"[{key}] m={A.shape[0]} n={n} b={b} K={K}: {out['seconds']}s", flush=True)
    return out


def perdigao_problems(npz, with_column):
    from blockrr.perdigao import MEANS, TURB, load
    P1, P2 = load(npz, MEANS), load(npz, TURB)
    n = len(P1["names"])
    return [
        run_problem("pmeans", "Perdigão (i): u, v, w, T_s", P1["A"], P1["b"], K=n - 1,
                    with_column=with_column),
        run_problem("pturb", "Perdigão (ii): (i) + second moments", P2["A"], P2["b"], K=len(P2["names"]) - 1,
                    with_column=with_column),
        run_problem("pbayes", "Perdigão (iii): Bayesian, alpha = 3",
                    core.augment(P1["A"] / math.sqrt(P1["m"]), 3.0), P1["b"], K=n - 1, with_column=with_column),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", default=None, help="Perdigão .npz from blockrr.perdigao (omit to skip)")
    ap.add_argument("--with-column", action="store_true",
                    help="also record dgeqp3 with the first-column-of-a-block selection, for reference")
    ap.add_argument("--out", default=str(ROOT / "results/block_baselines.json"))
    args = ap.parse_args(argv)
    wc = args.with_column
    probs = [
        run_problem("kahan", "Block Kahan, N = 64, b = 4, c = 1/4", P.block_kahan(16, 4, c=0.25), 4,
                    desc="gallery('kahan') with pert = 25", with_column=wc, replay_ties=False),
        run_problem("kahan20", "Block Kahan, N = 80, b = 4, c = 1/4", P.block_kahan(20, 4, c=0.25), 4,
                    desc="gallery('kahan') with pert = 25", with_column=wc, replay_ties=False),
        run_problem("kahan_nopert", "Block Kahan, N = 64, b = 4, c = 1/4, unperturbed",
                    P.block_kahan(16, 4, c=0.25, pert=0.0), 4,
                    desc="exact ties at every step of every norm rule", with_column=wc),
        run_problem("stairs", "Block devil's stairs, 3000 x 64, b = 4", P.block_devil_stairs(3000, 16, 4, rng=7), 4,
                    desc="five-step spectrum dropping 1e-2 per step (seed 7, as in run_benchmarks.py)",
                    with_column=wc),
    ]
    if args.npz:
        probs += perdigao_problems(args.npz, wc)
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "tie_rtol": TIE_RTOL, "problems": probs}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
