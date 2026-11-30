"""Shared pieces of the three-qubit GST held-out TVD experiment.

Everything here is deterministic given the run's configuration: the circuit pool, the
models, and the mapping between them. The stage scripts (design.py, datagen.py, fit.py,
evaluate.py) import from this module and write their artifacts under one run directory.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np

import pygsti
from pygsti.baseobjs import Label
from pygsti.circuits import Circuit
from pygsti.modelmembers import operations as _op
from pygsti.modelmembers import states as _state
from pygsti.modelpacks import smq1Q_XYI, smq2Q_XYICNOT
from pygsti.models import ExplicitOpModel
from pygsti.processors import QubitProcessorSpec

PYGSTI_NEEDED = ("Install pyGSTi at commit 1bff7707e of its develop branch, which merged sandialabs/pyGSTi "
                 "PR #996 and is the commit the paper's run used (see README.md).")
try:        # pyGSTi 0.10.2 and earlier releases do not have these
    from pygsti.protocols import SimultaneousGSTDesign
    from pygsti.tools.edesigntools import perturb_errorgen_rates
    from pygsti.tools.lindbladtools import random_cptp_errorgen_rates
except ImportError as e:
    raise SystemExit(f"This pyGSTi is too old for the experiment ({e}). {PYGSTI_NEEDED}") from e

QUBITS = (0, 1, 2)
EDGES = [(0, 1), (1, 2), (2, 0)]
GATES_1Q = ("Gi", "Gxpi2", "Gypi2")
GATES_2Q = ("Gii", "Gcnot")
GATE_NAMES = ("Gi", "Gxpi2", "Gypi2", "Gcnot", "Gii")     # as listed in the processor specification
OUTCOMES = [format(i, "03b") for i in range(8)]
LENGTHS = (1, 2, 4, 8, 16, 32)
# "ideal": preparation and measurement are fixed at their ideal values, so the model's 1,548
# parameters are those of its gates. It is the only case; its name appears in the paths of a
# run directory and in the records of the fits.
SPAM_CASES = ("ideal",)


# --------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------

def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=False, default=_json_default) + "\n")


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"not JSON serializable: {type(x)}")


def save_npz(path: Path, **arrays) -> None:
    """np.savez_compressed, written to a temporary file and then moved into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def child_seed(base: int, *keys) -> int:
    """A reproducible seed derived from `base` and a tuple of labels."""
    digest = hashlib.sha256(repr((int(base),) + tuple(keys)).encode()).digest()
    return int.from_bytes(digest[:8], "little")


@contextlib.contextmanager
def quiet_pygsti():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def pygsti_commit() -> str | None:
    """The commit of the git checkout pyGSTi is imported from ("-dirty" if tracked files differ).

    None if pyGSTi is not installed from a checkout. An editable install keeps the version string
    of the day it was installed, so the commit is what identifies the code that actually ran.
    """
    import subprocess
    package = Path(pygsti.__file__).resolve().parent

    def git(*args):
        try:
            done = subprocess.run(["git", "-C", str(package), *args], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    if top is None or Path(top).resolve() != package.parent:
        return None
    commit = git("rev-parse", "HEAD")
    if commit is None:
        return None
    dirty = git("status", "--porcelain", "--untracked-files=no")
    return commit + ("-dirty" if dirty else "")


def versions() -> dict:
    import platform
    import scipy
    import torch
    return {"pygsti": pygsti.__version__, "pygsti_commit": pygsti_commit(),
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "torch": torch.__version__, "cuda": bool(torch.cuda.is_available()),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def require_shared_parameter_support() -> None:
    """Stop early if this pyGSTi lacks the torch-simulator fix for members that share parameters."""
    try:
        from pygsti.forwardsims.torchfwdsim_plan import MemberColumns  # noqa: F401
    except ImportError as e:
        raise SystemExit("This pyGSTi cannot run the torch simulator on whole-layer operations that share "
                         f"gate parameters. {PYGSTI_NEEDED}") from e


# --------------------------------------------------------------------------------------
# Layers and circuits
# --------------------------------------------------------------------------------------

def canonical_layer(components) -> Label:
    """A whole-register layer label with its gates in a fixed order (by first qubit).

    pyGSTi layer labels depend on the order of their gates, and the simultaneous design writes
    them in this order, so everything in the experiment is put through this function.
    """
    comps = sorted((Label(c) for c in components), key=lambda c: c.sslbls[0])
    covered = sorted(q for c in comps for q in c.sslbls)
    if covered != list(QUBITS):
        raise ValueError(f"layer {comps} does not act on every qubit exactly once")
    return Label(comps)


def layer_alphabet() -> dict:
    """The 45 whole-register layers, split into the 27 product layers and the 18 edge layers."""
    prod = [canonical_layer([(g, q) for q, g in zip(QUBITS, gs)]) for gs in product(GATES_1Q, repeat=3)]
    edge = []
    for e in EDGES:
        third = (set(QUBITS) - set(e)).pop()
        for g2 in GATES_2Q:
            for g1 in GATES_1Q:
                edge.append(canonical_layer([(g2,) + e, (g1, third)]))
    assert len(set(prod + edge)) == 45
    return {"product": prod, "edge": edge, "all": prod + edge}


def cnot_edge(layer: Label):
    """The directed edge of the CNOT in `layer`, or None."""
    for c in layer.components:
        if c.name == "Gcnot":
            return tuple(c.sslbls)
    return None


def make_spec() -> QubitProcessorSpec:
    singles = [(q,) for q in QUBITS]
    availability = {g: singles for g in GATES_1Q}
    availability.update({g: EDGES for g in GATES_2Q})
    return QubitProcessorSpec(3, list(GATE_NAMES), nonstd_gate_unitaries={"Gii": np.eye(4)},
                              availability=availability, qubit_labels=QUBITS)


def simultaneous_design(max_length: int, stitch_seed: int = 1234):
    """The single-edge circuits: pyGSTi's simultaneous GST design for the three directed edges.

    Each circuit runs a two-qubit GST circuit on one edge and a one-qubit GST circuit on the
    remaining qubit. Returns the circuits, deduplicated in design order, and for each the first
    maximum length at which it appears. The stitcher gives each patch's circuits their own
    line-label order ((0,1,2), (1,2,0) or (2,0,1)). Outcome probabilities do not depend on that
    order, but two circuits with the same layers and different orders are different pyGSTi
    circuits, so every circuit is rewritten here with line labels (0,1,2).
    """
    spec = make_spec()
    options = dict(max_max_length=max_length, fpr=True, lite=True)
    with quiet_pygsti():
        one = smq1Q_XYI.create_gst_experiment_design(qubit_labels=(0,), **options)
        two = smq2Q_XYICNOT.create_gst_experiment_design(qubit_labels=(0, 1), **options)
        coloring = {0: [EDGES[0]], 1: [EDGES[1]], 2: [EDGES[2]]}
        design = SimultaneousGSTDesign(spec, one, two, edge_coloring=coloring, seed=stitch_seed)
    lengths = [L for L in LENGTHS if L <= max_length]
    assert len(design.circuit_lists) == len(lengths)
    first_length = {}
    for L, lst in zip(lengths, design.circuit_lists):
        for c in lst:
            first_length.setdefault(Circuit(list(c), line_labels=QUBITS), L)
    circuits = list(first_length)
    for c in circuits:
        for layer in c:
            assert layer == canonical_layer(layer.components), f"non-canonical layer {layer}"
    return circuits, [first_length[c] for c in circuits]


PREP_FIDUCIALS_1Q = ((), ("Gxpi2",), ("Gypi2",), ("Gxpi2", "Gxpi2"))
MEAS_FIDUCIALS_1Q = ((), ("Gxpi2",), ("Gypi2",))


def product_fiducial(per_qubit) -> list:
    """Parallel layers applying one single-qubit fiducial per qubit, padded with explicit idles."""
    depth = max(len(f) for f in per_qubit)
    return [canonical_layer([(f[i] if i < len(f) else "Gi", q) for q, f in zip(QUBITS, per_qubit)])
            for i in range(depth)]


def _canonical_rotation(seq) -> tuple:
    """The lexicographically least rotation of a cyclic word (by label string)."""
    keys = [str(x) for x in seq]
    n = len(seq)
    best = min(range(n), key=lambda r: keys[r:] + keys[:r])
    return tuple(seq[best:] + seq[:best])


def _is_primitive(seq) -> bool:
    n = len(seq)
    return not any(n % d == 0 and list(seq) == list(seq[:d]) * (n // d) for d in range(1, n))


def mixed_edge_germs(num_random_per_length: int, lengths=(3, 4), seed: int = 0) -> list:
    """Germs whose layers put CNOTs on at least two different edges.

    All 27 two-layer germs made of CNOT layers on two different edges, followed by seeded random
    germs of each length in `lengths` that contain such a pair. Germs are primitive cyclic words,
    reported in a canonical rotation, with no repeats.
    """
    alphabet = layer_alphabet()
    cnots = [layer for layer in alphabet["edge"] if cnot_edge(layer) is not None]
    germs, seen = [], set()

    def add(seq):
        seq = _canonical_rotation(list(seq))
        if seq in seen or not _is_primitive(seq):
            return False
        seen.add(seq)
        germs.append(seq)
        return True

    for i, a in enumerate(cnots):
        for b in cnots[i + 1:]:
            if cnot_edge(a) != cnot_edge(b):
                add([a, b])
    assert len(germs) == 27

    rng = np.random.default_rng(seed)
    for n in lengths:
        made = 0
        while made < num_random_per_length:
            i, j = rng.choice(len(cnots), 2, replace=False)
            if cnot_edge(cnots[i]) == cnot_edge(cnots[j]):
                continue
            rest = [alphabet["all"][k] for k in rng.integers(0, 45, n - 2)]
            seq = [cnots[i], cnots[j]] + rest
            seq = [seq[k] for k in rng.permutation(n)]
            made += add(seq)
    return [list(g) for g in germs]


def mixed_edge_circuits(germs, max_length: int, pairs_per_germ_power: int, seed: int = 0):
    """(product prep fiducial)(germ)^p(product measurement fiducial) circuits.

    For every germ and every germ-power depth L in 2, 4, ..., `max_length` that fits at least one
    copy of the germ, draw `pairs_per_germ_power` distinct fiducial pairs at random. Returns the
    circuits and, for each, its L and the index of its germ.
    """
    preps = list(product(PREP_FIDUCIALS_1Q, repeat=3))      # 64
    meass = list(product(MEAS_FIDUCIALS_1Q, repeat=3))      # 27
    num_pairs = len(preps) * len(meass)
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    for gi, germ in enumerate(germs):
        for L in (x for x in LENGTHS if 2 <= x <= max_length):
            power = L // len(germ)
            if power < 1:
                continue
            for pair in rng.choice(num_pairs, pairs_per_germ_power, replace=False):
                prep, meas = preps[pair // len(meass)], meass[pair % len(meass)]
                layers = product_fiducial(prep) + list(germ) * power + product_fiducial(meas)
                c = Circuit(layers, line_labels=QUBITS)
                if c not in seen:
                    seen.add(c)
                    out.append((c, L, gi))
    return [c for c, _, _ in out], [L for _, L, _ in out], [g for _, _, g in out]


def circuits_from_strings(strings) -> list:
    """Parse circuit strings written with `Circuit.str` back into circuits."""
    from pygsti.io.readers import convert_strings_to_circuits
    circuits = list(convert_strings_to_circuits([str(s) for s in strings]))
    for c in circuits:
        assert tuple(c.line_labels) == QUBITS, c
    return circuits


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------

def _full_terms(width: int) -> dict:
    paulis = ["".join(p) for p in product("IXYZ", repeat=width)][1:]
    return dict.fromkeys(product(("H", "S"), paulis), 0.0)


def _local_noise_model(shared: bool = False):
    """The per-site (or shared) CPTPLND crosstalk-free model, at zero error, with ideal SPAM."""
    coeffs = {g: _full_terms(2 if g in GATES_2Q else 1) for g in GATE_NAMES}
    with quiet_pygsti():
        return pygsti.models.create_crosstalk_free_model(
            make_spec(), lindblad_error_coeffs=coeffs, lindblad_parameterization="CPTPLND",
            independent_gates=not shared, independent_spam=True,
            ideal_spam_type="computational", simulator="map")


def build_model(spam_case: str) -> ExplicitOpModel:
    """The model that is fitted: an ExplicitOpModel at zero error ("the ideal model").

    It holds the 15 gate placements of the per-site CPTPLND model as embedded operations, and
    one operation for each of the 45 whole-register layers, composed from those gates and so
    sharing their parameters. Preparation and measurement are ideal and have no parameters, so
    the parameter vector lists the 15 gates in the order of `gate_labels(model)`.
    """
    if spam_case not in SPAM_CASES:
        raise ValueError(f"unknown SPAM case {spam_case!r}")
    lnm = _local_noise_model()
    ss, evo = lnm.state_space, lnm.evotype
    model = ExplicitOpModel(ss, basis="pp", evotype=evo, simulator="map")
    # pyGSTi's ComputationalBasisState is not torch-compatible; composing it with a
    # parameter-free identity map gives the same state in a form that is.
    identity = _op.StaticArbitraryOp(np.eye(ss.dim), basis="pp", evotype=evo, state_space=ss)
    model.preps["rho0"] = _state.ComposedState(lnm.prep_blks["layers"]["rho0"].copy(), identity)
    model.povms["Mdefault"] = lnm.povm_blks["layers"]["Mdefault"].copy()
    for lbl, op in lnm.operation_blks["layers"].items():
        model.operations[lbl] = op.copy()
    for layer in layer_alphabet()["all"]:
        model.operations[layer] = _op.ComposedOp([model.operations[c] for c in layer.components])
    model._clean_paramvec()
    assert model.num_params == 1548, model.num_params
    return model


def gate_labels(model) -> list:
    """The 15 single-gate operation labels of `model`, in parameter order."""
    return [lbl for lbl in model.operations if len(lbl.components) == 1 and lbl.name in GATE_NAMES
            and not _is_layer(lbl)]


def _is_layer(lbl) -> bool:
    return sorted(q for c in lbl.components for q in c.sslbls) == list(QUBITS)


def gate_error_block(model, lbl):
    """The local (one- or two-qubit) gate with its error generator, inside the embedded op."""
    return model.operations[lbl].embedded_op


def set_gate_vectors(model, vectors: dict) -> None:
    """Set the parameters of the gates named in `vectors` (label -> local parameter vector)."""
    v = model.to_vector().copy()
    for lbl, vec in vectors.items():
        v[model.operations[lbl].gpindices_as_array()] = vec
    model.from_vector(v)


def design_point(spam_case: str, scale: float, seed: int) -> ExplicitOpModel:
    """The model at which circuits are selected.

    Every gate type gets one seeded perturbation (Hamiltonian rates of size `scale`, and one
    common stochastic rate), and its three placements all take that same error.
    """
    with quiet_pygsti():
        shared = perturb_errorgen_rates(_local_noise_model(shared=True), scale=scale, seed=seed)
    by_name = {lbl.name: gate.to_vector() for lbl, gate in shared.operation_blks["gates"].items()}
    model = build_model(spam_case)
    set_gate_vectors(model, {lbl: by_name[lbl.name] for lbl in gate_labels(model)})
    return model


def truth_model(spam_case: str, replicate: int, cfg: dict) -> ExplicitOpModel:
    """A data-generating model: the fitted model class at a random point.

    Every gate placement gets its own generic CPTP error generator (Hamiltonian, stochastic,
    correlated and active terms) with a prescribed generator infidelity, drawn from a seed that
    depends on the replicate and the gate.
    """
    t = cfg["truth"]
    model = build_model(spam_case)
    for lbl in gate_labels(model):
        block = gate_error_block(model, lbl)
        eps = t["infidelity"][lbl.name]
        rates = random_cptp_errorgen_rates(
            block.state_space, errorgen_types=("H", "S", "C", "A"),
            error_metric="generator_infidelity", error_metric_value=eps,
            relative_HS_contribution=tuple(t["relative_HS_contribution"]), label_type="local",
            seed=child_seed(t["seed"], "gate", replicate, str(lbl)))
        block.set_errorgen_coefficients(rates, truncate=False)
    model._clean_paramvec()
    model.from_vector(model.to_vector())      # settle every layer operation on the new point
    return model


# --------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------

def resolve_device(device: str = "auto") -> str:
    """'auto' is cuda:0 when PyTorch can use CUDA and the CPU otherwise; any other value is kept."""
    import torch
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(device)


def attach_torch(model, device: str = "auto"):
    """Give `model` a float64 TorchForwardSimulator on `device` (see resolve_device)."""
    import torch
    from pygsti.forwardsims.torchfwdsim import TorchForwardSimulator
    model.sim = TorchForwardSimulator(device=resolve_device(device), dtype=torch.float64)
    return model


def write_model(model, path) -> None:
    """Write `model` in pyGSTi's own format, naming pyGSTi's map simulator in the file.

    pyGSTi cannot read back a file that names the torch simulator. After `Model.read`, call
    `attach_torch` to simulate as these scripts do.
    """
    sim = model.sim
    model.sim = "map"
    try:
        model.write(str(path))
    finally:
        model.sim = sim


def _layout_order(layout, circuits) -> np.ndarray:
    """Row indices that put a layout's elements in (circuit, outcome 000..111) order."""
    idx = np.arange(layout.num_elements)
    rows = np.empty((len(circuits), 8), dtype=np.int64)
    position = {(o,): i for i, o in enumerate(OUTCOMES)}
    for k, c in enumerate(circuits):
        inds, outcomes = layout.indices_and_outcomes(c)
        inds = idx[inds]
        assert len(outcomes) == 8, f"{c} has {len(outcomes)} outcomes"
        for i, o in zip(inds, outcomes):
            rows[k, position[tuple(o)]] = i
    return rows


def probabilities(model, circuits, chunk: int = 2048) -> np.ndarray:
    """Outcome probabilities, shape (len(circuits), 8), outcomes ordered 000..111."""
    out = np.empty((len(circuits), 8))
    for start in range(0, len(circuits), chunk):
        part = circuits[start:start + chunk]
        layout = model.sim.create_layout(part, array_types=("e",))
        p = np.empty(layout.num_elements)
        model.sim.bulk_fill_probs(p, layout)
        out[start:start + len(part)] = p[_layout_order(layout, part)]
    return out


def probabilities_and_jacobian(model, circuits, chunk: int = 1024, on_chunk=None):
    """Probabilities (n, 8) and their Jacobian (n, 8, num_params), computed in chunks.

    If `on_chunk` is given it is called as on_chunk(start, probs, jac) for each chunk and nothing
    is accumulated, so the caller decides what to keep.
    """
    n, npar = len(circuits), model.num_params
    P = None if on_chunk else np.empty((n, 8))
    J = None if on_chunk else np.empty((n, 8, npar))
    for start in range(0, n, chunk):
        part = circuits[start:start + chunk]
        layout = model.sim.create_layout(part, array_types=("ep",))
        j = np.empty((layout.num_elements, npar))
        p = np.empty(layout.num_elements)
        model.sim.bulk_fill_dprobs(j, layout, p)
        rows = _layout_order(layout, part)
        if on_chunk:
            on_chunk(start, p[rows], j[rows])
        else:
            P[start:start + len(part)] = p[rows]
            J[start:start + len(part)] = j[rows]
    return P, J


def tvd(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Total variation distance between rows of two (n, 8) probability arrays."""
    return 0.5 * np.abs(p - q).sum(axis=1)


def deviance(counts: np.ndarray, probs: np.ndarray) -> float:
    """Multinomial deviance 2 sum n log(f / p), with f the observed frequencies."""
    n = counts.astype(float)
    f = n / n.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(n > 0, n * (np.log(f) - np.log(np.clip(probs, 1e-300, None))), 0.0)
    return float(2.0 * terms.sum())
