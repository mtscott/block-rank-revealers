"""Fisher information of a run's whole candidate pool at its design point.

    python pool_information.py RUN_DIR [--out DIR] [--device auto|cpu|cuda:0]

The design stage keeps each rule's order but not the Fisher blocks, so this recomputes them
(a few minutes on a CPU) to answer two questions the orders cannot:

  - What is the rank of each circuit's block? The paper states the ranks of the single-edge and
    of the multi-edge blocks.
  - What is the rank of the information matrix of all candidates? No selection can make more
    eigenvalues nonzero than that. The parameter directions outside its range change no outcome
    probability of any candidate to first order.

It reads RUN_DIR/design and writes DIR/pool_information.json (default DIR: RUN_DIR/analysis),
which analyze.py uses if it is there.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import common as C
from datagen import load_pool

FAMILIES = ((0, "simultaneous"), (1, "mixed_edge"))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="where to write (default: RUN_DIR/analysis)")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    C.require_shared_parameter_support()
    run = args.run_dir.resolve()
    out_dir = args.out or run / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = C.read_json(run / "config.json")
    spam, = cfg["spam_cases"]
    pool = load_pool(run)
    circuits = pool["circuit_objects"]
    held = pool["heldout"].astype(bool)
    family = pool["family"]
    model = C.design_point(spam, cfg["design_point"]["scale"], cfg["design_point"]["seed"])
    with np.load(run / "design" / spam / "design_point.npz") as z:
        if np.abs(model.to_vector() - z["parameters"]).max() != 0:
            raise SystemExit("the design point rebuilt here differs from the one stored in the run")
        stored = z["probabilities"]
    C.attach_torch(model, args.device)

    P = model.num_params
    groups = {"all": np.ones(len(circuits), dtype=bool), "candidates": ~held}
    groups.update({name: family == f for f, name in FAMILIES})
    info = {name: np.zeros((P, P)) for name in groups}
    ranks = np.zeros(len(circuits), dtype=int)
    worst = [0.0]
    t0 = time.time()

    def keep(start, p, j):
        idx = np.arange(start, start + len(p))
        worst[0] = max(worst[0], float(np.abs(p - stored[idx]).max()))
        blocks = j / np.sqrt(p)[:, :, None]                       # (chunk, 8, P): rows grad p_o / sqrt(p_o)
        sv = np.linalg.svd(blocks, compute_uv=False)
        ranks[idx] = (sv > 1e-8 * sv[:, :1]).sum(axis=1)
        for name, mask in groups.items():
            B = blocks[mask[idx]].reshape(-1, P)
            info[name] += B.T @ B
        print(f"  {start + len(p)}/{len(circuits)} circuits ({time.time() - t0:.0f}s)", flush=True)

    C.probabilities_and_jacobian(model, circuits, cfg["jacobian_chunk"], on_chunk=keep)

    ridge = cfg["ridge"]
    out = {"run": run.name, "spam": spam, "num_params": P, "ridge": ridge, "versions": C.versions(),
           "max_probability_difference_from_run": worst[0], "groups": {}, "block_ranks": {}}
    for name, M in info.items():
        e = np.linalg.eigvalsh(M)[::-1]
        rank = int((e > 1e-8 * e[0]).sum())
        out["groups"][name] = {
            "circuits": int(groups[name].sum()),
            "rank": rank,                                         # eigenvalues above 1e-8 of the largest
            "eigenvalues_above_ridge": int((e > ridge).sum()),
            "smallest_eigenvalue_in_range": float(e[rank - 1]),
            "largest_eigenvalue_outside_range": float(abs(e[rank])) if rank < P else None,
            "largest_eigenvalue": float(e[0]),
            "log10_volume": float(0.5 * np.log1p(np.clip(e, 0, None) / ridge).sum() / math.log(10))}
    for f, name in FAMILIES:
        values, counts = np.unique(ranks[family == f], return_counts=True)
        out["block_ranks"][name] = {int(v): int(c) for v, c in zip(values, counts)}
    C.write_json(out_dir / "pool_information.json", out)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
