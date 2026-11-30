"""Stage 1: build the circuit pool, hold some circuits out, and order the rest by each rule.

    python design.py RUN_DIR [--preset main|smoke] [--device auto|cpu|cuda:0] [--force]

Creates RUN_DIR and its config.json if they do not exist, then writes under RUN_DIR/design:

    pool.npz              circuit strings, family, germ-power depth, depth, held-out mask
    germs.json            the germs of the multi-edge family
    ideal/orders.npz      for each selection rule, the order of the candidate circuits (indices
                          into the pool), with Fisher log-volumes of its prefixes
    ideal/spectra.npz     eigenvalues of the unregularized Fisher information at each budget
    ideal/design_point.npz   the design-point parameter vector, and the outcome probabilities
                          of every pool circuit at the design point and at the ideal model
    summary.json          sizes, checks, timings, package versions

A budget-k design is the first k circuits of an order. The files call the single-edge circuits
of the paper family 0 or "simultaneous", and the multi-edge circuits family 1 or "mixed_edge".
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

import common as C
import config as K
import status


def build_pool(cfg: dict) -> dict:
    """The candidate pool: the single-edge circuits (the simultaneous design) and the multi-edge ones."""
    sim, sim_len = C.simultaneous_design(cfg["max_length"], cfg["stitch_seed"])
    m = cfg["mixed"]
    germs = C.mixed_edge_germs(m["random_germs_per_length"], tuple(m["random_germ_lengths"]), m["germ_seed"])
    mix, mix_len, mix_germ = C.mixed_edge_circuits(germs, cfg["max_length"], m["pairs_per_germ_power"],
                                                   m["pair_seed"])
    in_sim = set(sim)
    keep = [i for i, c in enumerate(mix) if c not in in_sim]
    mix, mix_len, mix_germ = [mix[i] for i in keep], [mix_len[i] for i in keep], [mix_germ[i] for i in keep]

    circuits = sim + mix
    family = np.r_[np.zeros(len(sim), dtype=np.int8), np.ones(len(mix), dtype=np.int8)]
    length = np.array(sim_len + mix_len, dtype=np.int16)
    germ = np.r_[np.full(len(sim), -1, dtype=np.int32), np.array(mix_germ, dtype=np.int32)]

    if cfg["pool_subsample"]:
        rng = np.random.default_rng(cfg["pool_subsample_seed"])
        pick = np.sort(rng.choice(len(circuits), min(int(cfg["pool_subsample"]), len(circuits)), replace=False))
        circuits = [circuits[i] for i in pick]
        family, length, germ = family[pick], length[pick], germ[pick]

    rng = np.random.default_rng(cfg["holdout"]["seed"])
    n = len(circuits)
    heldout = np.zeros(n, dtype=bool)
    heldout[rng.choice(n, int(round(cfg["holdout"]["fraction"] * n)), replace=False)] = True
    depth = np.array([len(c) for c in circuits], dtype=np.int16)
    assert len(set(circuits)) == n
    return {"circuits": circuits, "family": family, "length": length, "depth": depth, "germ": germ,
            "heldout": heldout, "germs": germs}


def fisher_blocks(model, circuits, chunk: int, log=print):
    """Probabilities (n, 8) and Fisher blocks (n, 8, P): rows are grad p_o / sqrt(p_o)."""
    n = len(circuits)
    probs = np.empty((n, 8))
    blocks = np.empty((n, 8, model.num_params))
    t0 = time.time()

    def keep(start, p, j):
        probs[start:start + len(p)] = p
        blocks[start:start + len(p)] = j / np.sqrt(p)[:, :, None]
        log(f"    Fisher blocks {start + len(p)}/{n}  ({time.time() - t0:.0f}s)")

    C.probabilities_and_jacobian(model, circuits, chunk, on_chunk=keep)
    if not (np.isfinite(blocks).all() and probs.min() > 0):
        raise FloatingPointError("non-finite Fisher blocks or a non-positive probability")
    return probs, blocks


def greedy_order(G0: torch.Tensor, k_max: int, rule: str, refresh: int, log=print):
    """Greedy block selection on Fisher blocks already divided by sqrt(ridge).

    `G0` has shape (n, 8, P). With M_S = I + sum_{i in S} G0_i^T G0_i, block greedy ("volume")
    takes the candidate that most increases 0.5 logdet(M_S), and block-Frobenius ("frobenius")
    the candidate with the largest trace of G0_i M_S^{-1} G0_i^T. Both are computed from
    whitened candidates G_i with G_i G_i^T = G0_i M_S^{-1} G0_i^T, which a selection updates in
    the directions of the winner only. Every `refresh` steps the whitening is recomputed from
    M_S itself, and the running log-volume is compared with logdet(M_S).

    Returns the order, the natural-log volume 0.5 logdet(M_S) after each pick, and the largest
    discrepancy seen at a refresh.
    """
    n, b, p = G0.shape
    device, dtype = G0.device, G0.dtype
    G = G0.clone()
    available = torch.ones(n, dtype=torch.bool, device=device)
    eye_b = torch.eye(b, dtype=dtype, device=device)
    order, curve = [], []
    total, worst = 0.0, 0.0
    t0 = time.time()
    for step in range(k_max):
        if rule == "volume":
            gram = G @ G.transpose(1, 2) + eye_b
            scores = torch.linalg.cholesky(gram).diagonal(dim1=1, dim2=2).log().sum(dim=1)
        elif rule == "frobenius":
            scores = (G * G).sum(dim=(1, 2))
        else:
            raise ValueError(rule)
        scores[~available] = -math.inf
        i = int(torch.argmax(scores))
        order.append(i)
        available[i] = False

        # winner: G_i = U diag(s) V^T; then M <- M^{1/2} (I + V s^2 V^T) M^{1/2}
        evals, U = torch.linalg.eigh(G[i] @ G[i].T)
        s2 = evals.clamp(min=0.0)
        total += 0.5 * float(torch.log1p(s2).sum())
        curve.append(total)
        use = s2 > 1e-24 * float(s2.max())
        V = (G[i].T @ U[:, use]) / s2[use].sqrt()                 # (P, r), orthonormal columns
        shrink = 1.0 - 1.0 / torch.sqrt(1.0 + s2[use])
        W = G.reshape(n * b, p) @ V                               # (n*b, r)
        G.reshape(n * b, p).addmm_(W * shrink, V.T, alpha=-1.0)

        if (step + 1) % refresh == 0 or step + 1 == k_max:
            sel = torch.as_tensor(order, device=device)
            A = G0[sel].reshape(-1, p)
            M = torch.eye(p, dtype=dtype, device=device) + A.T @ A
            R = torch.linalg.cholesky(M, upper=True)
            exact = float(R.diagonal().log().sum())
            worst = max(worst, abs(exact - total))
            total = exact
            curve[-1] = exact
            if step + 1 < k_max:
                G = torch.linalg.solve_triangular(R, G0.reshape(n * b, p), upper=True, left=False).reshape(n, b, p)
            log(f"    {rule}: {step + 1}/{k_max} picks, log10 volume {exact / math.log(10):.2f}, "
                f"drift {worst:.1e}  ({time.time() - t0:.0f}s)")
    return np.array(order, dtype=np.int64), np.array(curve), worst


def prefix_log_volumes(G0: torch.Tensor, order: np.ndarray, sizes) -> np.ndarray:
    """0.5 logdet(I + sum_{i in order[:k]} G0_i^T G0_i) for each k in `sizes` (ascending)."""
    n, b, p = G0.shape
    M = torch.eye(p, dtype=G0.dtype, device=G0.device)
    out, done = [], 0
    for k in sizes:
        idx = torch.as_tensor(order[done:k], device=G0.device)
        if len(idx):
            A = G0[idx].reshape(-1, p)
            M = M + A.T @ A
        done = k
        out.append(float(torch.linalg.cholesky(M).diagonal().log().sum()))
    return np.array(out)


def information_spectra(X: torch.Tensor, order: np.ndarray, budgets) -> np.ndarray:
    """Eigenvalues (descending) of the unregularized Fisher information of each budget's design."""
    p = X.shape[-1]
    out = []
    for k in budgets:
        A = X[torch.as_tensor(order[:k], device=X.device)].reshape(-1, p)
        out.append(torch.linalg.eigvalsh(A.T @ A).flip(0).cpu().numpy())
    return np.array(out)


def check_against_pygsti(blocks: np.ndarray, ridge: float, device) -> dict:
    """Compare the first greedy-volume pivots on a small subset with pyGSTi's own kernel."""
    from pygsti.tools.edesigntools import block_linear_dopt
    n, b, p = blocks.shape
    idx = np.linspace(0, n - 1, min(64, n), dtype=int)
    sub = blocks[idx]
    k = min(8, len(idx))
    A = np.asfortranarray(sub.reshape(-1, p).T / math.sqrt(ridge))
    native, native_scores = block_linear_dopt(A, b, k)
    G0 = torch.as_tensor(sub / math.sqrt(ridge), device=device)
    mine, curve, _ = greedy_order(G0, k, "volume", refresh=10**9, log=lambda *_: None)
    return {"subset": len(idx), "pivots": k, "same_pivots": bool(np.array_equal(native, mine)),
            "max_score_difference": float(np.abs(native_scores - curve).max())}


def run(run_dir: Path, cfg: dict, device: str) -> None:
    log = status.logger(run_dir, "design")
    out = run_dir / "design"
    t_start = time.time()
    dev = torch.device(C.resolve_device(device))
    log(f"design stage on {dev}; {C.versions()}")

    pool = build_pool(cfg)
    circuits = pool["circuits"]
    n = len(circuits)
    cand = np.flatnonzero(~pool["heldout"])
    log(f"pool: {n} circuits ({int((pool['family'] == 0).sum())} single-edge, "
        f"{int((pool['family'] == 1).sum())} multi-edge); {len(cand)} candidates, {n - len(cand)} held out")
    C.save_npz(out / "pool.npz", circuits=np.array([c.str for c in circuits]), family=pool["family"],
               length=pool["length"], depth=pool["depth"], germ=pool["germ"], heldout=pool["heldout"])
    C.write_json(out / "germs.json", [[str(layer) for layer in g] for g in pool["germs"]])

    k_max = min(max(cfg["budgets"]), len(cand))
    budgets = [b for b in cfg["budgets"] if b <= len(cand)]
    if len(budgets) < len(cfg["budgets"]):
        log(f"WARNING: budgets above the {len(cand)} candidates are dropped: "
            f"{[b for b in cfg['budgets'] if b > len(cand)]}")
    grid = sorted(set(range(50, k_max + 1, 50)) | set(budgets) | {k_max})

    # Orders that do not depend on the model: shortest circuits first, and random.
    rng = np.random.default_rng(cfg["order_seed"])
    tiebreak = rng.random(len(cand))
    fixed = {"shortest": cand[np.lexsort((tiebreak, pool["depth"][cand]))]}
    for r in cfg["rules"]:
        if r.startswith("random"):
            fixed[r] = cand[np.random.default_rng(C.child_seed(cfg["order_seed"], r)).permutation(len(cand))]

    summary = {"created": C.now(), "versions": C.versions(), "device": str(dev), "pool_size": n,
               "candidates": int(len(cand)), "heldout": int(n - len(cand)), "budgets": budgets,
               "by_family_and_length": {
                   name: {int(L): int(((pool["family"] == f) & (pool["length"] == L)).sum()) for L in C.LENGTHS}
                   for f, name in ((0, "simultaneous"), (1, "mixed_edge"))},
               "num_germs_mixed": len(pool["germs"]), "spam": {}}

    for spam in cfg["spam_cases"]:
        t0 = time.time()
        log(f"[{spam}] design-point model and Fisher blocks")
        model = C.design_point(spam, cfg["design_point"]["scale"], cfg["design_point"]["seed"])
        C.attach_torch(model, str(dev))
        probs, blocks = fisher_blocks(model, circuits, cfg["jacobian_chunk"], log)
        ideal = C.attach_torch(C.build_model(spam), str(dev))
        C.save_npz(out / spam / "design_point.npz", parameters=model.to_vector(), probabilities=probs,
                   ideal_probabilities=C.probabilities(ideal, circuits),
                   parameter_labels=np.array([str(x) for x in model.parameter_labels]))
        ranks = np.array([int((np.linalg.svd(b, compute_uv=False) > 1e-8 * np.abs(b).max()).sum())
                          for b in blocks[:: max(1, n // 400)]])
        check = check_against_pygsti(blocks[cand], cfg["ridge"], dev)
        log(f"[{spam}] check against pyGSTi's block_linear_dopt: {check}")

        X = torch.as_tensor(blocks[cand], device=dev)                 # (candidates, 8, P)
        G0 = X / math.sqrt(cfg["ridge"])
        del blocks
        orders, curves, drift = {}, {}, {}
        for rule in cfg["rules"]:
            if rule in ("volume", "frobenius"):
                local, _, worst = greedy_order(G0, k_max, rule, cfg["greedy_refresh"], log)
                orders[rule], drift[rule] = cand[local], worst
            elif rule in fixed:
                orders[rule] = fixed[rule][:k_max]
            else:
                raise ValueError(f"unknown rule {rule!r}")
        position = np.full(n, -1)
        position[cand] = np.arange(len(cand))
        arrays = {"grid": np.array(grid), "budgets": np.array(budgets), "ridge": cfg["ridge"]}
        spectra = {"budgets": np.array(budgets)}
        for rule, order in orders.items():
            local = position[order]
            curves[rule] = prefix_log_volumes(G0, local, grid) / math.log(10)
            arrays[f"order_{rule}"] = order
            arrays[f"log10_volume_{rule}"] = curves[rule]
            spectra[rule] = information_spectra(X, local, budgets)
        C.save_npz(out / spam / "orders.npz", **arrays)
        C.save_npz(out / spam / "spectra.npz", **spectra)
        at = {rule: {int(b): float(curves[rule][grid.index(b)]) for b in budgets} for rule in orders}
        summary["spam"][spam] = {
            "num_params": int(model.num_params), "min_probability": float(probs.min()),
            "fisher_rank_counts_sampled": {int(r): int((ranks == r).sum()) for r in np.unique(ranks)},
            "check_against_pygsti": check, "greedy_drift": drift, "log10_volume_at_budgets": at,
            "seconds": round(time.time() - t0, 1)}
        log(f"[{spam}] log10 volume at budgets: " + "; ".join(
            f"{rule} " + "/".join(f"{at[rule][b]:.1f}" for b in budgets) for rule in orders))
        del X, G0
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    summary["seconds"] = round(time.time() - t_start, 1)
    C.write_json(out / "summary.json", summary)
    C.write_json(out / "DONE.json", {"finished": C.now(), "seconds": summary["seconds"]})
    status.refresh(run_dir)
    log(f"design stage finished in {summary['seconds']:.0f}s")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--preset", choices=sorted(K.PRESETS), default="main",
                        help="the configuration of a new run: the paper's experiment or a small test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force", action="store_true", help="redo the stage even if it is marked done")
    args = parser.parse_args(argv)

    C.require_shared_parameter_support()
    cfg = status.load_or_create_config(args.run_dir, args.preset)
    if (args.run_dir / "design" / "DONE.json").exists() and not args.force:
        print(f"design stage already done for {args.run_dir} (use --force to redo it)")
        return
    run(args.run_dir, cfg, args.device)


if __name__ == "__main__":
    main()
