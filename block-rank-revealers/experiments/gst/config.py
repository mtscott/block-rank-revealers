"""Run configurations for the three-qubit GST held-out TVD experiment.

A run directory holds one configuration, written as config.json by `design.py` when the run is
created. Every later stage reads it from there, so a run cannot drift from its own settings.

`MAIN` is the experiment the paper reports. `SMOKE` has the same structure at a size that a
laptop CPU handles in minutes, to check that every stage works.
"""

from __future__ import annotations

import copy

# The orderings of the candidate circuits. "volume" is block greedy, "frobenius" is
# block-Frobenius QRCP, "shortest" takes the candidates from shortest to longest, and the paper's
# random column averages the two random orders.
RULES = ["volume", "frobenius", "shortest", "random0", "random1"]
PIVOT_RULES = ["volume", "frobenius"]

MAIN = {
    "preset": "main",

    # ---- candidate pool -------------------------------------------------------------------
    "max_length": 32,                 # largest germ-power depth
    "stitch_seed": 1234,              # pyGSTi's stitching of the single-edge circuits
    "mixed": {                        # multi-edge circuits: germs with CNOTs on two different edges
        "random_germs_per_length": 24,
        "random_germ_lengths": [3, 4],
        "pairs_per_germ_power": 24,   # random fiducial pairs, out of 64 x 27
        "germ_seed": 20261130,
        "pair_seed": 20261131,
    },
    "pool_subsample": None,           # keep only this many pool circuits (the smoke preset)
    "pool_subsample_seed": 20261129,
    "holdout": {"fraction": 0.10, "seed": 20261132},

    # ---- selection ------------------------------------------------------------------------
    "design_point": {"scale": 1e-3, "seed": 2026},
    "ridge": 0.01,                    # Fisher log-volume: 0.5 logdet(I + X_S X_S^T / ridge)
    "spam_cases": ["ideal"],          # preparation and measurement fixed at their ideal values
    "rules": RULES,
    "budgets": [250, 500, 1000, 2000, 3000, 4000],   # design sizes at which the orders are scored
    "order_seed": 20261133,           # random orders, and ties among circuits of equal depth
    "greedy_refresh": 250,            # re-whiten the candidates from scratch this often

    # ---- data-generating models and data ------------------------------------------------------
    "truth": {
        "replicates": 2,              # data-generating models, numbered from 0
        "seed": 20261134,
        "relative_HS_contribution": [0.5, 0.5],
        # generator infidelity of each gate placement's error
        "infidelity": {"Gi": 1e-3, "Gxpi2": 1e-3, "Gypi2": 1e-3, "Gii": 1e-3, "Gcnot": 1e-2},
    },
    "shots": 4000,                    # per circuit, whatever the number of circuits
    "data_seed": 20261135,

    # ---- fits -------------------------------------------------------------------------------
    # The fits that are run, in this order: block by block, smallest budget first, and the rules
    # in the order listed. These are the 52 fits behind the paper's figure and table.
    "fits": [
        # first data-generating model: every ordering at every budget
        {"replicate": 0, "budgets": [250, 500, 1000, 2000, 3000, 4000], "rules": RULES},
        # second data-generating model: every ordering through 2,000 circuits ...
        {"replicate": 1, "budgets": [250, 500, 1000, 2000], "rules": RULES},
        # ... and the two pivot rules through 3,000
        {"replicate": 1, "budgets": [3000], "rules": PIVOT_RULES},
    ],
    "fit": {
        "maxiter": 100,               # Levenberg-Marquardt iterations per stage and objective
        "maxfev": 100,
        "tol": 1e-6,
        # A stage (the retained circuits with germ-power depth <= L) is fitted on its own only
        # if it supplies at least this many independent outcomes per model parameter, counting
        # 7 per circuit. Otherwise it is merged into the next stage. The last stage always runs.
        "min_outcomes_per_parameter": 1.0,
    },

    # ---- numerics -----------------------------------------------------------------------------
    "jacobian_chunk": 1024,           # circuits per Jacobian evaluation in the design stage
}

# A run small enough for a laptop CPU, to check that every stage works end to end. Its grid of
# fits has the shape of the main one.
SMOKE = copy.deepcopy(MAIN)
SMOKE.update({
    "preset": "smoke",
    "max_length": 8,
    "pool_subsample": 700,
    "budgets": [60, 120],
    "greedy_refresh": 40,
    "jacobian_chunk": 256,
    "fits": [
        {"replicate": 0, "budgets": [60, 120], "rules": RULES},
        {"replicate": 1, "budgets": [60], "rules": RULES},
        {"replicate": 1, "budgets": [120], "rules": PIVOT_RULES},
    ],
})
SMOKE["mixed"].update({"random_germs_per_length": 4, "pairs_per_germ_power": 6})
SMOKE["fit"].update({"maxiter": 30, "maxfev": 30})

PRESETS = {"main": MAIN, "smoke": SMOKE}


def make_config(preset: str) -> dict:
    """A copy of a preset, checked for consistency."""
    cfg = copy.deepcopy(PRESETS[preset])
    for block in cfg["fits"]:
        if not 0 <= block["replicate"] < cfg["truth"]["replicates"]:
            raise ValueError(f"fits ask for replicate {block['replicate']}, which has no data")
        if not set(block["budgets"]) <= set(cfg["budgets"]) or not set(block["rules"]) <= set(cfg["rules"]):
            raise ValueError(f"fits ask for a budget or a rule that the design stage does not prepare: {block}")
    return cfg


def cells(cfg: dict):
    """Every fit of the run, in the order they are run."""
    for spam in cfg["spam_cases"]:
        for block in cfg["fits"]:
            for budget in block["budgets"]:
                for rule in block["rules"]:
                    yield {"spam": spam, "replicate": int(block["replicate"]), "budget": int(budget),
                           "rule": rule}


def cell_dir(run_dir, cell: dict):
    from pathlib import Path
    return (Path(run_dir) / "fits" / cell["spam"] / f"r{cell['replicate']}"
            / f"k{cell['budget']:05d}" / cell["rule"])
