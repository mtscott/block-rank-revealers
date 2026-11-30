# Circuit selection for three-qubit gate set tomography

This directory holds the experiment of the paper's section "Circuit selection for gate set tomography": the scripts, and the results of the run that the paper reports. From one pool of candidate circuits the experiment retains k circuits by each of four orderings, fits a three-qubit gate model to simulated data for those circuits, and measures how far the fitted model's predictions are from the truth on circuits that no ordering was allowed to select.

## Software

The run reported in the paper used pyGSTi at commit [`1bff7707efa11c46952b97d9819ee0d3153c6d93`](https://github.com/sandialabs/pyGSTi/commit/1bff7707efa11c46952b97d9819ee0d3153c6d93), the head of pyGSTi's `develop` branch on 30 November 2026. That commit merges [sandialabs/pyGSTi#996](https://github.com/sandialabs/pyGSTi/pull/996), which lets pyGSTi's PyTorch simulator handle operations that share parameters. The experiment cannot run without that change, and the latest pyGSTi release at the time, 0.10.2, does not contain it. Install pyGSTi from its repository at that commit:

```sh
git clone https://github.com/sandialabs/pyGSTi.git
git -C pyGSTi checkout 1bff7707efa11c46952b97d9819ee0d3153c6d93
pip install -e pyGSTi
pip install torch matplotlib        # PyTorch in a build that can use your GPU
```

The other packages of that run were NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.15.0 (CUDA 13.2 build), on an NVIDIA GH200. `results/design/summary.json` records them, with the pyGSTi version string `0.10.2.post1.dev215+g1bff7707e.develop.CLEAN`, which names the commit.

The scripts stop at start-up with a message if pyGSTi is too old for them: the 0.10.2 release, or a `develop` commit before #996. With an editable install as above they record the commit of the pyGSTi checkout in `design/summary.json` and in the logs, because the version string of an editable install is the one of the day it was installed. Our run was made before the scripts kept that record.

Every stage that simulates circuits takes `--device`. The default, `auto`, means `cuda:0` when `torch.cuda.is_available()` and the CPU otherwise, so with a PyTorch build that lacks CUDA support a run goes ahead on the CPU. `--device cuda:0` makes that an error instead. The logs, `design/summary.json` and every fit's `result.json` state the device.

## What is run

**Model.** Three qubits with directed edges (0,1), (1,2) and (2,0). The gates are an idle, X(π/2) and Y(π/2) on each qubit, and a two-qubit idle and a CNOT on each edge. Each of the 15 gate placements has its own CPTP-constrained Lindblad error generator (pyGSTi's `CPTPLND`), 1,548 parameters in all. State preparation and measurement are fixed at their ideal values. Every circuit layer acts on all three qubits, so the model holds one operation for each of the 45 possible layers, composed from the 15 gates and sharing their parameters.

**Pool.** 15,402 candidate circuits with germ powers of depth at most 32.

- The 7,554 *single-edge* circuits are pyGSTi's simultaneous GST design for the three edges: a two-qubit GST circuit on one edge in parallel with a one-qubit GST circuit on the remaining qubit.
- The 7,848 *multi-edge* circuits have the form (preparation fiducial)(germ)ᵖ(measurement fiducial) with product fiducials and a germ that puts CNOTs on two different edges. There are 75 germs: the 27 two-layer germs made of CNOT layers on two different edges, and 24 random germs of each of the lengths 3 and 4. Every germ power gets 24 random fiducial pairs.

A uniformly random 10% of the pool, 1,540 circuits, is held out before any ordering sees it.

**Orderings.** Both pivot rules act on the Fisher blocks of the 13,862 remaining candidates at a design point, with α = 10 in the paper's notation. The design point gives every gate type one small seeded error, shared by its three placements.

| name in the files | ordering |
|---|---|
| `volume` | block greedy (Algorithm 1 of the paper) |
| `frobenius` | block-Frobenius QRCP |
| `shortest` | shortest circuits first, with ties in depth broken by a seeded shuffle |
| `random0`, `random1` | two uniformly random orders; the paper's random columns average them |

A design of budget k is the first k circuits of an ordering, for k = 250, 500, 1000, 2000, 3000, 4000.

`design.py` implements the two pivot rules in PyTorch, so that they can run on the GPU, and does not use the `blockrr` package. In every run it compares the first pivots of its block greedy on a subset of the pool with pyGSTi's own routine for this selection (`block_linear_dopt`). We also compared it with `blockrr.algorithm1` on a random subset of 300 candidates, where both picked the same first 30 circuits.

**Data.** Two data-generating models from the fitted family, each with generic CPTP gate errors drawn independently of the design point: generator infidelity 10⁻³ for one-qubit gates and idles, and 10⁻² for CNOT. Each circuit gets 4,000 simulated shots. Counts are drawn once for the whole pool, so two designs that share a circuit share its data.

**Fits.** pyGSTi's `GateSetTomography` protocol with the PyTorch simulator, starting from the ideal gates, with pyGSTi's default optimizer settings and no gauge optimization. Stages follow germ-power depth. A stage with too few circuits to determine the model is merged into the next, and the last stage ends with the maximum-likelihood fit.

**Metric.** For each held-out circuit, the total variation distance (TVD) between the fitted model's outcome distribution and the exact distribution of the data-generating model.

**Fits that are run.** 52 in all, listed in [config.py](config.py):

- for the first data-generating model, all five orders at all six budgets (30 fits);
- for the second, all five orders at the budgets through 2,000 (20 fits), and the two pivot rules at 3,000 (2 fits).

These are the fits behind the paper's figure and table.

## Running

Every script takes the run directory as its first argument and can be started from any working directory.

```sh
sh run_all.sh runs/main                    # every stage, in order
sh run_all.sh runs/main --device cuda:0    # the same, but stop if PyTorch cannot use the GPU
sh run_all.sh runs/smoke smoke             # a small version of the experiment, to check the installation
```

or stage by stage:

```sh
python design.py   runs/main           # pool, held-out set, Fisher blocks, the five orders
python datagen.py  runs/main           # data-generating models and counts
python fit.py      runs/main           # the fits, each scored on the held-out circuits as it finishes
python evaluate.py runs/main           # summary.csv and baselines.json
python pool_information.py runs/main   # ranks of the Fisher blocks
python analyze.py  runs/main           # tables, the numbers the paper quotes, and the figure
```

On the GH200 the design stage took a few minutes and a fit took between 3 and 14 minutes, 6.6 hours for the 52 fits. `fit.py` can be stopped and restarted: finished fits are skipped and an interrupted fit starts again. Useful options:

```sh
python fit.py runs/main --dry-run               # list what would run
python fit.py runs/main --only replicate=0      # a part of the grid
python fit.py runs/main --max-fits 10
python fit.py runs/main --retry-failed
```

A run keeps the configuration it was created with, in `config.json`. The `smoke` preset has the structure of the main one, with 17 small fits, and takes about a quarter of an hour on an eight-core laptop without a GPU.

`STATUS.md` in the run directory lists every stage and every fit with its state, stage sizes, fit time, how many of its optimizations stopped at the iteration limit, and its mean TVD on held-out and on fitted circuits. It is rebuilt from the artifacts on disk after every fit. `python status.py RUN_DIR` refreshes and prints it, and `python status.py RUN_DIR --pending` lists what is left.

## The run in the paper

[`results/`](results) is the run directory of the run that the paper reports, made on 30 November 2026 on the GH200 and reduced to 15 MB. It has the layout described under [Artifacts](#artifacts), without the logs, the event history and the model files, and each fit's `tvd.npz` holds `tvd` and `in_design` but not the fitted probabilities. Everything else in it is as that run wrote it, except for `config.json`, which is the main preset of these scripts, and the files that these scripts rebuild from the others, which we rebuilt on a CPU: `STATUS.md`, `status.json`, `summary.csv`, `baselines.json` and `analysis/`.

That run was made with an earlier revision of these scripts, whose grid was larger: it also listed the second data-generating model's remaining fits, a third data-generating model, and a model family with errors in state preparation and measurement (`hd` in `results/design/summary.json`). We stopped the run after the 52 fits above, and the scripts here are restricted to them.

| in `results/analysis/` | in the paper |
|---|---|
| `fig_gst_heldout.png` (and `.pdf`) | the figure: Fisher log-volume of each design, and held-out TVD of its fitted model |
| `table_rows.tex` | the rows of the table, for the first data-generating model |
| `quoted_in_paper.md` | every number that the text and the captions state, recomputed |
| `tables.md`, `numbers.json` | the same quantities for both data-generating models, with breakdowns by germ-power depth and circuit family |
| `pool_information.json` | ranks of the Fisher blocks of the two circuit families |

`python analyze.py results` rebuilds all but the last from the stored fits and needs only NumPy and Matplotlib. [`results/STATUS.md`](results/STATUS.md) and [`results/summary.csv`](results/summary.csv) list the 52 fits one by one.

One fit, to the 250 circuits of block-Frobenius QRCP with data from the second model, stopped at a poor local maximum of the likelihood. `analyze.py` leaves out any fit whose deviance exceeds twice the number of independent outcomes of its circuits and lists it in its output. This fit is the only one it leaves out.

Of the 217 optimizations in the 52 fits, 177 stopped at pyGSTi's default limit of 100 iterations and the others converged. The `Capped` column of `STATUS.md` has the count for each fit.

## What a rerun reproduces

The pool, the held-out set, the design point, the data-generating models and the counts follow from the seeds in `config.py`. We ran the design and data stages of these scripts again on a CPU, with the pyGSTi source of the commit above, and compared their output with `results/`:

- the pool, the held-out set, the data-generating models and the counts were identical;
- the block greedy order, the shortest order and the two random orders were identical in all 4,000 positions;
- the block-Frobenius order had the same three circuits in its first three positions in another order, and was identical from there on;
- the Fisher log-volumes agreed to 10⁻⁹.

Those three circuits are one single-edge circuit placed on each of the three edges. The design point gives the three placements of a gate the same error, so the three have equal scores, and rounding decides which goes first. The designs at the six budgets hold the same circuits either way.

A fit depends on the hardware through rounding, and most of its optimizations stop at the iteration limit, where two runs that differ by rounding have not reached the same point. We refitted four of the 52 fits on a CPU from the designs and the data in `results/`: both pivot rules at 250 circuits, for both data-generating models. Their held-out TVDs were within 0.3% of the GPU's, and the fit that `analyze.py` leaves out stopped at the same local maximum.

To fit the designs and the data of our run, start a run directory from them:

```sh
mkdir -p runs/refit && cp -r results/config.json results/design results/data runs/refit/
python fit.py runs/refit
```

The TVDs in `results/` can also be recomputed from the stored parameter vectors, with `python evaluate.py RUN_DIR --recompute` on a copy of `results/`. On a CPU this changed no per-circuit TVD by more than 4 × 10⁻¹⁵.

## Artifacts

```text
RUN_DIR/
  config.json  STATUS.md  status.json  history.jsonl  summary.csv  baselines.json
  logs/                         one log per stage
  design/
    pool.npz                    circuit strings, family, germ-power depth, depth, germ, held-out mask
    germs.json                  germs of the multi-edge circuits
    summary.json                sizes, checks against pyGSTi's selection kernel, timings, versions
    ideal/orders.npz            each ordering (indices into the pool) and its Fisher log-volumes
    ideal/spectra.npz           eigenvalues of the Fisher information of each budget's design
    ideal/design_point.npz      design-point vector; pool probabilities there and at the ideal model
    DONE.json                   marks the stage as finished
  data/ideal/r<replicate>/
    truth.npz  truth_model.json  probabilities.npy  counts.npy  DONE.json
  fits/ideal/r<replicate>/k<budget>/<ordering>/
    result.json                 state, stage sizes, timings, deviance, mean TVDs
    fit.npz                     fitted parameter vector, and the vector after each stage
    model.json                  fitted model in pyGSTi's format
    tvd.npz                     per-circuit TVD and fitted probabilities for every pool circuit
    fit.log                     pyGSTi's optimizer output
  analysis/                     outputs of analyze.py and pool_information.py
```

A run writes about 2.5 MB per fit, 150 MB in all. `runs/` is ignored by git.

Names in the files, and in the paper:

| in the files | in the paper |
|---|---|
| `ideal` | state preparation and measurement fixed at their ideal values, the only model family used |
| replicates 0 and 1 (`r0`, `r1`) | the first and the second data-generating model |
| family 0, `simultaneous` | single-edge circuits |
| family 1, `mixed_edge` | multi-edge circuits |
| `length` | germ-power depth |
| `ridge` = 0.01 | α⁻², with α = 10 |
| `log10_volume`, `log10_fisher_volume` | Fisher log-volume, ½ log₁₀ det(I + α² X_S X_Sᵀ) |

The model of a fit is `common.build_model("ideal")` after `from_vector` with the array `final` of the fit's `fit.npz`. `model.json` holds the same model in pyGSTi's own format, and `truth_model.json` a data-generating model. Both files name pyGSTi's map simulator, because pyGSTi cannot read back a file that names the PyTorch one, so call `common.attach_torch` on a model read from them.

## Conventions worth knowing

- Every circuit has line labels (0, 1, 2), and outcome strings list qubit 0 first. The stitched simultaneous design gives each patch its own line-label order, and `common.simultaneous_design` rewrites them. This matters because a `LocalNoiseModel` orders outcome bits by a circuit's line labels while an `ExplicitOpModel` orders them by the model's qubits ([sandialabs/pyGSTi#998](https://github.com/sandialabs/pyGSTi/issues/998)).
- pyGSTi layer labels depend on the order of their gates. `common.canonical_layer` fixes it (by first qubit), which is also the order the simultaneous design uses.
- The Fisher block of a circuit has rows ∇p_o / √p_o, one for each of the eight outcomes o. The paper writes the same block with eight columns.
