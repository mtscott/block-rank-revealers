"""Stage 4: total variation distance of each fitted model from the truth.

    python evaluate.py RUN_DIR [--device auto|cpu|cuda:0] [--recompute]

fit.py evaluates each fit as it finishes, so this script is only needed to recompute the
metrics (`--recompute`), to evaluate fits made with `fit.py --no-evaluate`, or to rebuild the
summary tables. For each finished fit it writes, in the fit's directory,

    tvd.npz     tvd            per pool circuit, 0.5 * sum_o |p_fit(o) - p_true(o)|
                probabilities  the fitted model's outcome probabilities, shape (pool, 8)
                in_design      whether the circuit was among those fitted

and in RUN_DIR

    summary.csv      one row per fit: mean TVD on held-out circuits (overall, by family and by
                     germ-power depth), on the fitted circuits, deviance, Fisher log-volume, time
    baselines.json   for each data-generating model: held-out TVD of the ideal model, of the
                     design-point model, and of the sampled frequencies themselves

"Held-out" circuits were set aside before any selection rule saw the pool. The truth is the
data-generating model's exact distribution, not sampled frequencies.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import common as C
import config as K
import status

FAMILIES = ((0, "simultaneous"), (1, "mixed_edge"))


def _group_means(tv: np.ndarray, mask: np.ndarray, pool: dict) -> dict:
    out = {"mean": float(tv[mask].mean()) if mask.any() else None,
           "median": float(np.median(tv[mask])) if mask.any() else None,
           "max": float(tv[mask].max()) if mask.any() else None,
           "count": int(mask.sum())}
    for f, name in FAMILIES:
        m = mask & (pool["family"] == f)
        out[f"mean_{name}"] = float(tv[m].mean()) if m.any() else None
    for L in C.LENGTHS:
        m = mask & (pool["length"] == L)
        out[f"mean_L{L}"] = float(tv[m].mean()) if m.any() else None
    return out


def evaluate_fit(out_dir: Path, fitted, circuits, pool: dict, selected: np.ndarray, data: dict, cfg: dict) -> dict:
    """Score a fitted model (with a simulator attached) and write tvd.npz. Returns headline numbers."""
    probs = C.probabilities(fitted, circuits)
    tv = C.tvd(probs, data["probabilities"])
    in_design = np.zeros(len(circuits), dtype=bool)
    in_design[selected] = True
    heldout = pool["heldout"].astype(bool)
    C.save_npz(Path(out_dir) / "tvd.npz", tvd=tv, probabilities=probs, in_design=in_design)
    held = _group_means(tv, heldout, pool)
    two_dlogl = C.deviance(data["counts"][selected], probs[selected])
    result = {"heldout_tvd_mean": held["mean"], "heldout_tvd_median": held["median"], "heldout_tvd_max": held["max"],
              "design_tvd_mean": float(tv[in_design].mean()),
              "unselected_tvd_mean": float(tv[~in_design & ~heldout].mean()) if (~in_design & ~heldout).any() else None,
              "two_delta_logl": two_dlogl, "dof": int(7 * len(selected) - fitted.num_params),
              "min_fitted_probability": float(probs.min())}
    result.update({f"heldout_tvd_{k}": v for k, v in held.items() if k.startswith("mean_")})
    return result


def write_summary(run_dir: Path, cfg: dict) -> None:
    """Rebuild summary.csv and baselines.json from the fits on disk."""
    run_dir = Path(run_dir)
    design = C.read_json(run_dir / "design" / "summary.json")
    with np.load(run_dir / "design" / "pool.npz") as z:
        pool = {k: z[k] for k in z.files}
    heldout = pool["heldout"].astype(bool)

    baselines = {}
    for spam in cfg["spam_cases"]:
        with np.load(run_dir / "design" / spam / "design_point.npz") as z:
            p_design, p_ideal = z["probabilities"], z["ideal_probabilities"]
        for rep in range(cfg["truth"]["replicates"]):
            d = run_dir / "data" / spam / f"r{rep}"
            if not (d / "DONE.json").exists():
                continue
            truth, counts = np.load(d / "probabilities.npy"), np.load(d / "counts.npy")
            baselines[f"{spam}/r{rep}"] = {
                "ideal_model": _group_means(C.tvd(p_ideal, truth), heldout, pool),
                "design_point_model": _group_means(C.tvd(p_design, truth), heldout, pool),
                "sampled_frequencies": _group_means(
                    C.tvd(counts / counts.sum(axis=1, keepdims=True), truth), heldout, pool)}
    C.write_json(run_dir / "baselines.json", baselines)

    rows = []
    for cell in K.cells(cfg):
        state, info = status.cell_state(run_dir, cell)
        row = dict(cell, state=state)
        if state == "done":
            for key, value in info.items():
                if key not in row and not isinstance(value, (list, dict)):
                    row[key] = value
            row["stage_sizes"] = "/".join(str(x) for x in info.get("stage_sizes", []))
            volumes = design["spam"][cell["spam"]]["log10_volume_at_budgets"].get(cell["rule"], {})
            row["log10_fisher_volume"] = volumes.get(str(cell["budget"]))
        rows.append(row)
    columns = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    with open(run_dir / "summary.csv.tmp", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "summary.csv.tmp").replace(run_dir / "summary.csv")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--recompute", action="store_true", help="evaluate every finished fit again")
    args = parser.parse_args(argv)
    C.require_shared_parameter_support()
    cfg = status.load_config(args.run_dir)
    log = status.logger(args.run_dir, "evaluate")

    from fit import RunContext
    ctx = None
    for cell in K.cells(cfg):
        state, info = status.cell_state(args.run_dir, cell)
        out = K.cell_dir(args.run_dir, cell)
        if state != "done" or ((out / "tvd.npz").exists() and "heldout_tvd_mean" in info and not args.recompute):
            continue
        ctx = ctx or RunContext(args.run_dir, cfg, args.device)
        with np.load(out / "fit.npz") as z:
            vector, selected = z["final"], z["selected"]
        model = C.build_model(cell["spam"])
        model.from_vector(vector)
        C.attach_torch(model, ctx.device)
        info.update(evaluate_fit(out, model, ctx.circuits, ctx.pool, selected,
                                 ctx.data(cell["spam"], cell["replicate"]), cfg))
        C.write_json(out / "result.json", info)
        log(f"{cell}: held-out TVD {info['heldout_tvd_mean']:.4f}")
    write_summary(args.run_dir, cfg)
    status.refresh(args.run_dir)
    log("summary.csv and baselines.json written")


if __name__ == "__main__":
    main()
