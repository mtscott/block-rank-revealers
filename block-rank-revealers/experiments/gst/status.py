"""The run directory's configuration and its log of what has and has not been run.

    python status.py RUN_DIR                 refresh and print the log
    python status.py RUN_DIR --pending       list the fits that still have to run
    python status.py RUN_DIR --note "text"   add a dated note to the log

Three files in RUN_DIR make up the log:

    STATUS.md       a table of every stage and every fit with its state and headline numbers.
                    It is rebuilt from the artifacts on disk, so it cannot disagree with them;
                    any stage refreshes it, and so does this script.
    status.json     the same content for programs
    history.jsonl   an append-only record of events: run created, stage finished, fit started,
                    finished or failed, notes
"""

from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path

import common as C
import config as K

STATES = ("done", "failed", "running", "pending")


# --------------------------------------------------------------------------------------
# Configuration, history and logging
# --------------------------------------------------------------------------------------

def load_or_create_config(run_dir: Path, preset: str = "main") -> dict:
    """The run's config.json, created from `preset` if the run is new."""
    run_dir = Path(run_dir)
    path = run_dir / "config.json"
    if path.exists():
        cfg = C.read_json(path)
        if preset != cfg.get("preset"):
            raise SystemExit(
                f"{run_dir} was created with the preset {cfg.get('preset')!r}, not {preset!r}. "
                "A run keeps the configuration it was created with; use a new run directory.")
        return cfg
    cfg = K.make_config(preset)
    run_dir.mkdir(parents=True, exist_ok=True)
    C.write_json(path, cfg)
    event(run_dir, "run created", preset=preset)
    return cfg


def load_config(run_dir: Path) -> dict:
    path = Path(run_dir) / "config.json"
    if not path.exists():
        raise SystemExit(f"{run_dir} has no config.json; create the run with design.py first.")
    return C.read_json(path)


def event(run_dir: Path, kind: str, **fields) -> None:
    record = {"time": C.now(), "event": kind, **fields}
    with open(Path(run_dir) / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=C._json_default) + "\n")


def logger(run_dir: Path, stage: str):
    """A function that prints a timestamped line and appends it to RUN_DIR/logs/<stage>.log."""
    path = Path(run_dir) / "logs" / f"{stage}.log"
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        line = f"[{C.now()}] {message}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


# --------------------------------------------------------------------------------------
# Cell markers
# --------------------------------------------------------------------------------------

def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def cell_state(run_dir: Path, cell: dict) -> tuple:
    """(state, result dict or None) of one fit."""
    d = K.cell_dir(run_dir, cell)
    result = d / "result.json"
    if result.exists():
        r = C.read_json(result)
        return r.get("state", "done"), r
    marker = d / "RUNNING.json"
    if marker.exists():
        m = C.read_json(marker)
        if m.get("host") != socket.gethostname() or _pid_alive(int(m.get("pid", -1))):
            return "running", m
    return "pending", None


def claim(run_dir: Path, cell: dict) -> None:
    C.write_json(K.cell_dir(run_dir, cell) / "RUNNING.json",
                 {"host": socket.gethostname(), "pid": os.getpid(), "started": C.now()})


def release(run_dir: Path, cell: dict) -> None:
    marker = K.cell_dir(run_dir, cell) / "RUNNING.json"
    if marker.exists():
        marker.unlink()


# --------------------------------------------------------------------------------------
# The log
# --------------------------------------------------------------------------------------

def collect(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    cfg = load_config(run_dir)
    stages = []
    done = run_dir / "design" / "DONE.json"
    stages.append({"stage": "design", "state": "done" if done.exists() else "pending",
                   **(C.read_json(done) if done.exists() else {})})
    for spam in cfg["spam_cases"]:
        for rep in range(cfg["truth"]["replicates"]):
            done = run_dir / "data" / spam / f"r{rep}" / "DONE.json"
            stages.append({"stage": f"data {spam} r{rep}", "state": "done" if done.exists() else "pending",
                           **(C.read_json(done) if done.exists() else {})})
    fits = []
    for i, cell in enumerate(K.cells(cfg)):
        state, info = cell_state(run_dir, cell)
        row = {"index": i, **cell, "state": state}
        if state in ("done", "failed") and info:
            for key in ("finished", "seconds_fit", "seconds_evaluate", "stage_sizes", "num_params",
                        "two_delta_logl", "dof", "heldout_tvd_mean", "design_tvd_mean", "error",
                        "optimizer_messages", "optimizations_at_iteration_cap"):
                if key in info:
                    row[key] = info[key]
        elif state == "running" and info:
            row["started"] = info.get("started")
        fits.append(row)
    notes = []
    history = run_dir / "history.jsonl"
    if history.exists():
        for line in history.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("event") == "note":
                notes.append(rec)
    counts = {s: sum(1 for f in fits if f["state"] == s) for s in STATES}
    return {"run": run_dir.name, "updated": C.now(), "preset": cfg.get("preset"), "counts": counts,
            "stages": stages, "fits": fits, "notes": notes}


def _fmt(x, spec):
    return "" if x is None else format(x, spec)


def render(summary: dict) -> str:
    c = summary["counts"]
    total = sum(c.values())
    lines = [f"# Run log: {summary['run']}", "",
             f"Updated {summary['updated']}. Preset `{summary['preset']}`. "
             f"Fits: {c['done']} of {total} done, {c['failed']} failed, {c['running']} running, "
             f"{c['pending']} pending.", "",
             "This file is rebuilt from the artifacts on disk by every stage and by "
             "`python status.py RUN_DIR`. Add a remark with `python status.py RUN_DIR --note \"...\"`.", "",
             "## Stages", "", "| Stage | State | Finished | Seconds |", "|---|---|---|---:|"]
    for s in summary["stages"]:
        lines.append(f"| {s['stage']} | {s['state']} | {s.get('finished', '')} | {_fmt(s.get('seconds'), '.0f')} |")
    lines += ["", "## Fits", "",
              "Rows are in the order the fits run. TVD is the mean over circuits of the total variation "
              "distance between the fitted model's and the true model's outcome distributions: "
              "\"held-out\" over the circuits no rule could select, \"design\" over the circuits that were "
              "fitted. 2ΔlogL is the multinomial deviance on the fitted circuits, and dof is 7 per "
              "circuit minus the number of parameters.", "",
              "\"Capped\" counts the optimizations of the fit (one chi2 fit per stage, then the final "
              "log-likelihood fit) that stopped at the iteration limit instead of converging.", "",
              "| # | SPAM | Rep | Budget | Rule | State | Stage sizes | Fit min | Capped | Held-out TVD "
              "| Design TVD | 2ΔlogL / dof | Finished |",
              "|---:|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|"]
    for f in summary["fits"]:
        ratio = None
        if f.get("two_delta_logl") is not None and f.get("dof"):
            ratio = f["two_delta_logl"] / f["dof"] if f["dof"] > 0 else None
        minutes = f["seconds_fit"] / 60 if f.get("seconds_fit") is not None else None
        sizes = "/".join(str(x) for x in f.get("stage_sizes", []))
        state = f["state"] if f["state"] != "failed" else f"failed: {str(f.get('error', ''))[:60]}"
        capped = ""
        if f.get("optimizer_messages") is not None:
            capped = f"{f.get('optimizations_at_iteration_cap', 0)} of {len(f['optimizer_messages'])}"
        lines.append(
            f"| {f['index']} | {f['spam']} | {f['replicate']} | {f['budget']} | {f['rule']} | {state} | {sizes} | "
            f"{_fmt(minutes, '.1f')} | {capped} | {_fmt(f.get('heldout_tvd_mean'), '.4f')} | "
            f"{_fmt(f.get('design_tvd_mean'), '.4f')} | {_fmt(ratio, '.2f')} | {f.get('finished', '')} |")
    lines += ["", "## Notes", ""]
    lines += [f"- {n['time']}: {n.get('text', '')}" for n in summary["notes"]] or ["None."]
    return "\n".join(lines) + "\n"


def refresh(run_dir: Path) -> dict:
    """Rebuild STATUS.md and status.json from what is on disk."""
    summary = collect(run_dir)
    C.atomic_write_text(Path(run_dir) / "STATUS.md", render(summary))
    C.write_json(Path(run_dir) / "status.json", summary)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--pending", action="store_true", help="list the fits that have not finished")
    parser.add_argument("--note", help="append a dated note to the log")
    args = parser.parse_args(argv)
    if args.note:
        event(args.run_dir, "note", text=args.note)
    summary = refresh(args.run_dir)
    if args.pending:
        for f in summary["fits"]:
            if f["state"] != "done":
                print(f"{f['index']:4d}  {f['spam']:5s} r{f['replicate']} k={f['budget']:<5d} "
                      f"{f['rule']:10s} {f['state']}")
    else:
        print((Path(args.run_dir) / "STATUS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
