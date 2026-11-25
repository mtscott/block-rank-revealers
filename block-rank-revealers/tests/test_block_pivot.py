"""Norm-based block pivoting: block-Frobenius QRCP and dgeqp3 on vectorized blocks."""

import numpy as np
import pytest

from blockrr import block_pivot as BP, core, problems as P
from blockrr.column import get


def _rand(m, n, b, seed):
    rng = np.random.default_rng(seed)
    # unequal column scales so that the norm rules have no ties
    return rng.standard_normal((m, n * b)) * rng.uniform(0.2, 3.0, n * b)


def _reference_block_fro(A, b, k, first=None):
    """The rule written out with explicit projectors."""
    n = A.shape[1] // b
    order, rem = [], list(range(n))
    for t in range(k):
        if order:
            Qs, _ = np.linalg.qr(A[:, core.cols_of(order, b)])
            C = A - Qs @ (Qs.T @ A)
        else:
            C = A
        sc = [np.linalg.norm(C[:, core.block_cols(j, b)]) ** 2 for j in rem]
        p = first if (t == 0 and first is not None) else rem[int(np.argmax(sc))]
        order.append(p)
        rem.remove(p)
    return order


def _reference_vec(A, b, first=None):
    """Greedy Gram-Schmidt on [vec(A_1), ..., vec(A_n)]."""
    W = BP.vec_blocks(A, b)
    n = W.shape[1]
    order, rem = [], list(range(n))
    for t in range(n):
        p = first if (t == 0 and first is not None) else rem[int(np.argmax((W[:, rem] ** 2).sum(0)))]
        order.append(p)
        rem.remove(p)
        q = W[:, p] / np.linalg.norm(W[:, p])
        W = W - np.outer(q, q @ W)
    return order


@pytest.mark.parametrize("seed", range(5))
def test_block_fro_matches_reference(seed):
    A = _rand(40, 9, 3, seed)
    ref = _reference_block_fro(A, 3, 9)
    for update in ("downdate", "recompute"):
        out = BP.block_fro_qrcp(A, 3, update=update, compress=False)
        assert out["order"] == ref
        assert BP.block_fro_qrcp(A, 3, update=update)["order"] == ref     # compressed: same pivots


def test_block_fro_forced_first_and_factorization():
    A = _rand(30, 7, 3, 11)
    out = BP.block_fro_qrcp(A, 3, k=5, first=4, compress=False, want_q=True)
    assert out["order"][:5] == _reference_block_fro(A, 3, 5, first=4)
    AP = A[:, core.cols_of(out["order"], 3)]
    assert np.linalg.norm(AP - out["Q"] @ out["R"]) < 1e-12 * np.linalg.norm(A)
    R = out["R"]
    for t in range(5):              # block upper triangular, diagonal blocks upper triangular
        assert np.allclose(R[t * 3 + 3:, t * 3:t * 3 + 3], 0)
        assert np.allclose(np.tril(R[t * 3:t * 3 + 3, t * 3:t * 3 + 3], -1), 0)
    # the scores are the residual volumes' Frobenius analogue: sum of squared R entries of the block row
    for t in range(5):
        assert np.isclose(out["scores"][t], np.linalg.norm(R[t * 3:, t * 3:t * 3 + 3]) ** 2)


def test_b1_is_businger_golub():
    A = _rand(25, 12, 1, 3)
    p = get("businger_golub")(A, want_q=False).p
    assert BP.block_fro_qrcp(A, 1, compress=False)["order"] == list(p)
    assert BP.vec_geqp3(A, 1)["order"] == list(get("geqp3")(A, want_q=False).p)


@pytest.mark.parametrize("seed", range(4))
def test_vec_geqp3_matches_reference(seed):
    A = _rand(35, 8, 4, seed)
    assert BP.vec_geqp3(A, 4, compress=False)["order"] == _reference_vec(A, 4)
    assert BP.vec_geqp3(A, 4)["order"] == _reference_vec(A, 4)      # Gram matrix unchanged by compression
    assert BP.vec_geqp3(A, 4, first=5)["order"] == _reference_vec(A, 4, first=5)


def test_first_steps_agree_and_later_steps_can_differ():
    """Step 1 of both rules is the largest Frobenius norm; afterwards they differ in general."""
    differ = 0
    for seed in range(20):
        A = _rand(30, 8, 3, 100 + seed)
        f = BP.block_fro_qrcp(A, 3)["order"]
        v = BP.vec_geqp3(A, 3)["order"]
        assert f[0] == v[0]
        differ += f != v
    assert differ > 0


def test_block_kahan():
    K = P.block_kahan(4, 3, c=0.25, pert=0.0)
    assert np.allclose(np.linalg.norm(K, axis=0), 1.0)          # c^2 + s^2 = 1: unit columns
    Kp = P.block_kahan(16, 4, c=0.25)
    # the perturbation steers norm-based block pivoting to the natural order
    assert BP.block_fro_qrcp(Kp, 4)["order"] == list(range(16))
    assert BP.vec_geqp3(Kp, 4)["order"][0] == 0
