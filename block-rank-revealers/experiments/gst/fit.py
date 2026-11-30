"""Stage 3: fit a model to the data of each reduced design, and score it on held-out circuits.

    python fit.py RUN_DIR [--device auto|cpu|cuda:0] [--only key=value,...] [--max-fits N]
                          [--retry-failed] [--dry-run] [--no-evaluate]

Runs every fit of the run's configuration that has not finished, in the order listed there
(config.py): replicate, budget (smallest first), selection rule. It is safe to stop and restart:
finished fits are skipped, and a fit that was interrupted starts again from the beginning.

`--only` restricts the run, for example `--only replicate=0` or `--only budget=250,rule=volume`.

Each fit writes a directory RUN_DIR/fits/ideal/r<replicate>/k<budget>/<rule>/ containing

    result.json     state, stage sizes, timings, deviance, mean TVDs
    fit.npz         the fitted parameter vector, and the vector after every stage
    model.json      the fitted model in pyGSTi's own format
    tvd.npz         per-circuit TVD from the truth for every pool circuit (see evaluate.py)
    fit.log         pyGSTi's optimizer output

and the run log (STATUS.md, status.json, history.jsonl) is updated after every fit.
"""

from __future__ import annotations

import argparse
import contextlib
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

import pygsti
from pygsti.protocols import gst
from pygsti.protocols.protocol import ProtocolData

import common as C
import config as K
import evaluate
import status
from datagen import load_pool


def stage_lists(selected: np.ndarray, length: np.ndarray, num_params: int, min_ratio: float) -> list:
    """Cumulative circuit lists for staged GST on a reduced design.

    Stage L holds the selected circuits with germ-power depth at most L. A stage is fitted on its
    own only if it has at least `min_ratio * num_params / 7` circuits, a circuit supplying at most
    7 independent outcomes; otherwise it is merged into the next. The last stage is everything.
    """
    need = min_ratio * num_params / 7.0
    stages = []
    for L in C.LENGTHS:
        members = selected[length[selected] <= L]
        if len(members) >= need and len(members) < len(selected):
            if not stages or len(members) > len(stages[-1]):
                stages.append(members)
    stages.append(selected)
    return stages


def make_dataset(circuits, counts: np.ndarray):
    ds = pygsti.data.DataSet(outcome_labels=[(o,) for o in C.OUTCOMES])
    for c, row in zip(circuits, counts):
        ds.add_count_dict(c, OrderedDict(((o,), int(n)) for o, n in zip(C.OUTCOMES, row)),
                          record_zero_counts=True)
    ds.done_adding_data()
    return ds


class RunContext:
    """What every fit of a run shares: the pool, the orders, and the data, loaded on demand."""

    def __init__(self, run_dir: Path, cfg: dict, device: str):
        self.run_dir, self.cfg = Path(run_dir), cfg
        self.device = C.resolve_device(device)
        self.pool = load_pool(run_dir)
        self.circuits = self.pool["circuit_objects"]
        self._orders, self._data = {}, {}

    def order(self, spam: str, rule: str) -> np.ndarray:
        if spam not in self._orders:
            with np.load(self.run_dir / "design" / spam / "orders.npz") as z:
                self._orders[spam] = {k[len("order_"):]: z[k] for k in z.files if k.startswith("order_")}
        return self._orders[spam][rule]

    def data(self, spam: str, replicate: int) -> dict:
        key = (spam, replicate)
        if key not in self._data:
            d = self.run_dir / "data" / spam / f"r{replicate}"
            if not (d / "DONE.json").exists():
                raise FileNotFoundError(f"no data for {spam} r{replicate}; run datagen.py")
            self._data = {key: {"counts": np.load(d / "counts.npy"),
                                "probabilities": np.load(d / "probabilities.npy")}}
        return self._data[key]


def run_fit(ctx: RunContext, cell: dict, do_evaluate: bool, log) -> dict:
    cfg, fitcfg = ctx.cfg, ctx.cfg["fit"]
    out = K.cell_dir(ctx.run_dir, cell)
    out.mkdir(parents=True, exist_ok=True)
    selected = ctx.order(cell["spam"], cell["rule"])[:cell["budget"]]
    if len(selected) < cell["budget"]:
        raise ValueError(f"the {cell['rule']} order has only {len(selected)} circuits")
    data = ctx.data(cell["spam"], cell["replicate"])

    model = C.build_model(cell["spam"])                      # the ideal model: every error is zero
    stages = stage_lists(selected, ctx.pool["length"], model.num_params, fitcfg["min_outcomes_per_parameter"])
    circuits = [ctx.circuits[i] for i in selected]
    dataset = make_dataset(circuits, data["counts"][selected])
    design = gst.GateSetTomographyDesign(C.make_spec(), [[ctx.circuits[i] for i in s] for s in stages],
                                         qubit_labels=C.QUBITS, nested=True)
    C.attach_torch(model, ctx.device)        # the protocol's copies of the model keep this simulator
    protocol = gst.GateSetTomography(
        model, gaugeopt_suite=None, badfit_options=None, name="gst", verbosity=4,
        optimizer={"maxiter": fitcfg["maxiter"], "maxfev": fitcfg["maxfev"], "tol": fitcfg["tol"]})

    t0 = time.time()
    with open(out / "fit.log", "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        print(f"# {C.now()} fit {cell}; stages {[len(s) for s in stages]}; device {ctx.device}", flush=True)
        results = protocol.run(ProtocolData(design, dataset), disable_checkpointing=True)
    seconds_fit = time.time() - t0

    estimate = results.estimates["gst"]
    fitted = estimate.models["final iteration estimate"]
    if type(fitted.sim).__name__ != "TorchForwardSimulator":
        raise RuntimeError(f"the fit ran with {type(fitted.sim).__name__}, not the torch simulator")
    vectors = {"final": fitted.to_vector()}
    for i in range(len(stages)):
        key = f"iteration {i} estimate"
        if key in estimate.models:
            vectors[f"stage{i}"] = estimate.models[key].to_vector()
    C.save_npz(out / "fit.npz", stage_sizes=np.array([len(s) for s in stages]), selected=selected,
               parameter_labels=np.array([str(x) for x in fitted.parameter_labels]), **vectors)
    C.write_model(fitted, out / "model.json")

    messages = [line.split("=", 1)[1].strip() for line in (out / "fit.log").read_text().splitlines()
                if "Least squares message" in line]
    result = {"state": "done", **cell, "num_params": int(fitted.num_params),
              "stage_sizes": [int(len(s)) for s in stages], "seconds_fit": round(seconds_fit, 1),
              "device": str(fitted.sim.device), "parameter_norm": float(np.linalg.norm(fitted.to_vector())),
              # one message per optimization: a chi2 fit for each stage, then the final logl fit
              "optimizer_messages": messages,
              "optimizations_at_iteration_cap": sum("Maximum iterations" in m for m in messages)}
    if do_evaluate:
        t1 = time.time()
        C.attach_torch(fitted, ctx.device)
        result.update(evaluate.evaluate_fit(out, fitted, ctx.circuits, ctx.pool, selected, data, cfg))
        result["seconds_evaluate"] = round(time.time() - t1, 1)
    result["finished"] = C.now()
    C.write_json(out / "result.json", result)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--only", default="", help="comma-separated key=value filters on spam, replicate, budget, rule")
    parser.add_argument("--max-fits", type=int, default=None, help="stop after this many fits")
    parser.add_argument("--retry-failed", action="store_true", help="run fits that failed before again")
    parser.add_argument("--dry-run", action="store_true", help="list what would run and stop")
    parser.add_argument("--no-evaluate", action="store_true", help="skip the TVD evaluation after each fit")
    args = parser.parse_args(argv)

    C.require_shared_parameter_support()
    cfg = status.load_config(args.run_dir)
    only = dict(item.split("=", 1) for item in args.only.split(",") if item)
    unknown = set(only) - {"spam", "replicate", "budget", "rule"}
    if unknown:
        raise SystemExit(f"unknown --only keys: {sorted(unknown)}")

    todo = []
    for cell in K.cells(cfg):
        if any(str(cell[k]) != v for k, v in only.items()):
            continue
        state, _ = status.cell_state(args.run_dir, cell)
        if state == "done" or state == "running" or (state == "failed" and not args.retry_failed):
            continue
        todo.append(cell)
    if args.max_fits is not None:
        todo = todo[:args.max_fits]
    log = status.logger(args.run_dir, "fit")
    log(f"{len(todo)} fits to run" + (" (dry run)" if args.dry_run else ""))
    if args.dry_run:
        for cell in todo:
            print(cell)
        return
    if not todo:
        status.refresh(args.run_dir)
        return

    ctx = RunContext(args.run_dir, cfg, args.device)
    torch.empty(0, device=ctx.device)            # stop now, not fit by fit, if PyTorch cannot use the device
    log(f"device {ctx.device}; {C.versions()}")
    for n, cell in enumerate(todo, 1):
        tag = f"{cell['spam']} r{cell['replicate']} k={cell['budget']} {cell['rule']}"
        out = K.cell_dir(args.run_dir, cell)
        if (out / "result.json").exists():
            (out / "result.json").unlink()                   # a failed fit being retried
        status.claim(args.run_dir, cell)
        status.event(args.run_dir, "fit started", **cell)
        log(f"[{n}/{len(todo)}] {tag}: started")
        t0 = time.time()
        try:
            result = run_fit(ctx, cell, not args.no_evaluate, log)
            status.event(args.run_dir, "fit finished", **cell, seconds=round(time.time() - t0, 1))
            extra = ""
            if "heldout_tvd_mean" in result:
                extra = f", held-out TVD {result['heldout_tvd_mean']:.4f}, design TVD {result['design_tvd_mean']:.4f}"
            log(f"[{n}/{len(todo)}] {tag}: done in {time.time() - t0:.0f}s, stages {result['stage_sizes']}{extra}")
        except KeyboardInterrupt:
            status.release(args.run_dir, cell)
            status.event(args.run_dir, "fit interrupted", **cell)
            status.refresh(args.run_dir)
            raise
        except Exception as e:                                # keep going with the other fits
            tb = traceback.format_exc()
            (out / "error.txt").write_text(tb)
            C.write_json(out / "result.json", {"state": "failed", **cell, "error": f"{type(e).__name__}: {e}",
                                               "finished": C.now()})
            status.event(args.run_dir, "fit failed", **cell, error=f"{type(e).__name__}: {e}")
            log(f"[{n}/{len(todo)}] {tag}: FAILED after {time.time() - t0:.0f}s: {type(e).__name__}: {e}")
        finally:
            status.release(args.run_dir, cell)
            if ctx.device.startswith("cuda"):
                torch.cuda.empty_cache()
        status.refresh(args.run_dir)
    evaluate.write_summary(args.run_dir, cfg)
    log("fit stage finished")


if __name__ == "__main__":
    main()
