"""Stage 2: draw the data-generating models and simulate counts for every pool circuit.

    python datagen.py RUN_DIR [--device auto|cpu|cuda:0] [--force]

For each data-generating model (replicate), writes under RUN_DIR/data/ideal/r<replicate>:

    truth.npz           the true model's parameter vector and parameter labels
    truth_model.json    the true model in pyGSTi's own format
    probabilities.npy   exact outcome probabilities of every pool circuit, shape (pool, 8)
    counts.npy          multinomial counts at the configured number of shots, shape (pool, 8)

Counts are simulated once, for the whole pool. A reduced design reads the rows of its own
circuits, so every selection rule and budget sees the same data for a circuit they share.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import common as C
import status


def load_pool(run_dir: Path) -> dict:
    with np.load(Path(run_dir) / "design" / "pool.npz") as z:
        pool = {k: z[k] for k in z.files}
    pool["circuit_objects"] = C.circuits_from_strings(pool["circuits"])
    return pool


def run(run_dir: Path, cfg: dict, device: str, force: bool) -> None:
    log = status.logger(run_dir, "datagen")
    if not (run_dir / "design" / "DONE.json").exists():
        raise SystemExit("run design.py first")
    pool = load_pool(run_dir)
    circuits = pool["circuit_objects"]
    device = C.resolve_device(device)
    log(f"data stage on {device}: {len(circuits)} pool circuits, {cfg['shots']} shots per circuit")
    for spam in cfg["spam_cases"]:
        for rep in range(cfg["truth"]["replicates"]):
            out = run_dir / "data" / spam / f"r{rep}"
            if (out / "DONE.json").exists() and not force:
                log(f"[{spam} r{rep}] already done")
                continue
            t0 = time.time()
            model = C.truth_model(spam, rep, cfg)
            C.attach_torch(model, device)
            probs = C.probabilities(model, circuits)
            if probs.min() < 0 or abs(probs.sum(axis=1) - 1).max() > 1e-9:
                raise FloatingPointError(f"[{spam} r{rep}] invalid probabilities from the true model")
            rng = np.random.default_rng(C.child_seed(cfg["data_seed"], spam, rep))
            counts = rng.multinomial(cfg["shots"], probs / probs.sum(axis=1, keepdims=True)).astype(np.int32)
            out.mkdir(parents=True, exist_ok=True)
            C.save_npz(out / "truth.npz", parameters=model.to_vector(),
                       parameter_labels=np.array([str(x) for x in model.parameter_labels]))
            C.write_model(model, out / "truth_model.json")
            np.save(out / "probabilities.npy", probs)
            np.save(out / "counts.npy", counts)
            C.write_json(out / "DONE.json", {
                "finished": C.now(), "seconds": round(time.time() - t0, 1), "num_params": int(model.num_params),
                "min_probability": float(probs.min()), "parameter_norm": float(np.linalg.norm(model.to_vector())),
                "empirical_tvd_mean": float(C.tvd(counts / cfg["shots"], probs).mean())})
            status.event(run_dir, "data generated", spam=spam, replicate=rep)
            log(f"[{spam} r{rep}] true model with {model.num_params} parameters; min probability "
                f"{probs.min():.2e}; mean TVD of the sampled frequencies from the truth "
                f"{C.tvd(counts / cfg['shots'], probs).mean():.4f}  ({time.time() - t0:.0f}s)")
    status.refresh(run_dir)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force", action="store_true", help="regenerate data that already exists")
    args = parser.parse_args(argv)
    C.require_shared_parameter_support()
    run(args.run_dir, status.load_config(args.run_dir), args.device, args.force)


if __name__ == "__main__":
    main()
