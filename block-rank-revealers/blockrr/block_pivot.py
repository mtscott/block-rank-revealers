"""Norm-based block pivoting: block-respecting analogues of column-pivoted QR.

A column-pivoted QR (Businger--Golub, ``dgeqp3``) knows nothing about blocks; the paper's
older experiments made it select a block the first time one of the block's columns was
pivoted.  The two rules here pick a whole block at every step, as block greedy does, but
rank the candidates by a norm instead of a volume.

``block_fro_qrcp``  block QR, pivoting on the squared Frobenius norm of the residual blocks.
    At step t every remaining block j has a residual C_j = (I - P_t) A_j, where P_t is the
    orthogonal projector onto the span of the t blocks chosen so far.  The rule takes

        p = argmax_j ||C_j||_F^2 = argmax_j trace(C_j^T C_j),

    while block greedy takes argmax_j log det(C_j^T C_j).  With b = 1 both are Businger--Golub
    pivoting.  ||C_j||_F^2 is the sum of the residual norms of the columns of block j, so it
    can be kept up to date by the column-norm downdating of ``dgeqp3``, which is how it is
    computed here (``update="downdate"``); ``update="recompute"`` recomputes it from scratch
    at every step.

``vec_geqp3``  ``dgeqp3`` on the mb x n matrix W = [vec(A_1), ..., vec(A_n)].
    A block becomes a single column, so column pivoting on W picks whole blocks.  The first
    step agrees with ``block_fro_qrcp``: ||vec(A_j)||_2 = ||A_j||_F.  Later steps project in
    R^{mb}, i.e. with respect to the trace inner product <A_i, A_j> = trace(A_i^T A_j): the
    residual of A_j is A_j - sum_i c_i A_i for scalars c_i, not A_j minus its projection onto
    span(A_S).  The selection is pivoted Cholesky on the n x n Gram matrix G_ij = <A_i, A_j>,
    so it cannot see how the columns of a block sit relative to range(A_S).

Both rules are invariant under A -> Q A with Q^T Q = I (``block_fro_qrcp`` because volumes
and projections are, ``vec_geqp3`` because G is), so a tall A may be replaced by R0 from
A = Q0 R0 first; ``compress=True`` does that.

Ties.  With standardized columns, as in the Perdigão problems, every block has the same
Frobenius norm and the first step of both rules is an exact tie.  Both functions accept
``first`` to force the first pivot, so that a tie can be treated like a seed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.linalg import lapack

from .core import compress as _compress

_TOL_DOWNDATE = np.sqrt(np.finfo(float).eps)


def vec_blocks(A: np.ndarray, b: int) -> np.ndarray:
    """The mb x n matrix whose column j is vec(A_j) (column-major)."""
    m, N = A.shape
    n = N // b
    if N != n * b:
        raise ValueError("number of columns must be a multiple of b")
    return np.stack([np.asarray(A[:, j * b:(j + 1) * b], dtype=np.float64).ravel(order="F")
                     for j in range(n)], axis=1)


def vec_geqp3(A: np.ndarray, b: int, *, first: Optional[int] = None, compress: bool = True) -> dict:
    """``dgeqp3`` on [vec(A_1), ..., vec(A_n)]: returns dict(order, R).

    ``order`` is the full block order and ``R`` the n x n triangular factor of the pivoted W.
    With ``first`` given, block ``first`` is pivoted to the front and reduced by one
    Householder reflector, and ``dgeqp3`` orders the rest; this is what ``dgeqp3`` does with
    a fixed leading column.
    """
    A0 = _compress(A) if compress else np.asarray(A, dtype=np.float64)
    W = vec_blocks(A0, b)
    n = W.shape[1]
    if first is None:
        qr, jpvt, _, _, info = lapack.dgeqp3(np.asfortranarray(W))
        if info != 0:
            raise RuntimeError(f"dgeqp3 returned info={info}")
        order = (jpvt.astype(np.int64) - 1).tolist()
        R = np.triu(qr[:n, :])
        return {"order": [int(j) for j in order], "R": R}
    if not 0 <= first < n:
        raise ValueError("first must be a block index")
    rest = [j for j in range(n) if j != first]
    W = W[:, [first] + rest]
    Q1, R11 = np.linalg.qr(W[:, :1], mode="complete")
    W = Q1.T @ W
    R = np.zeros((n, n))
    R[0, :] = W[0, :]
    R[0, 0] = R11[0, 0]
    if n > 1:
        qr, jpvt, _, _, info = lapack.dgeqp3(np.asfortranarray(W[1:, 1:]))
        if info != 0:
            raise RuntimeError(f"dgeqp3 returned info={info}")
        p = jpvt.astype(np.int64) - 1
        R[0, 1:] = R[0, 1:][p]
        R[1:, 1:] = np.triu(qr[:n - 1, :])
        order = [first] + [rest[i] for i in p]
    else:
        order = [first]
    return {"order": [int(j) for j in order], "R": R}


def block_fro_qrcp(A: np.ndarray, b: int, k: Optional[int] = None, *, first: Optional[int] = None,
                   update: str = "downdate", compress: bool = True, want_q: bool = False) -> dict:
    """Block QR with pivoting on the squared Frobenius norm of the residual blocks.

    Returns dict(order, R, Q, scores, recomputed): ``order`` is the block order (the first k
    entries are the pivots), A[:, blocks order] = Q R with R block upper triangular (each
    diagonal block upper triangular), ``scores[t]`` is the winning ||C_p||_F^2 at step t, and
    ``recomputed`` counts the column norms that downdating had to recompute.  Ties go to the
    lowest index among the remaining blocks in their current position.

    ``update`` is "downdate" (``dgeqp3``-style: subtract the squares of the entries that a
    step moves into R; recompute a column norm once cancellation has eaten more than
    half its digits) or "recompute" (recompute every residual norm at every step).
    """
    if update not in ("downdate", "recompute"):
        raise ValueError("update must be 'downdate' or 'recompute'")
    R = np.array(_compress(A) if compress else A, dtype=np.float64, copy=True)
    m, N = R.shape
    n = N // b
    if N != n * b:
        raise ValueError("number of columns must be a multiple of b")
    kk = min(n, m // b) if k is None else k
    if kk * b > m:
        raise ValueError("need kb <= m")
    order = list(range(n))
    Q = np.eye(m) if want_q else None
    cn = np.sum(R * R, axis=0)          # residual column norms squared (current column positions)
    cref = cn.copy()                    # value at the last recomputation, for the safeguard
    scores, recomputed = [], 0
    for t in range(kk):
        r = t * b
        if update == "recompute":
            cn[r:] = np.sum(R[r:, r:] ** 2, axis=0)
        blk = cn[r:].reshape(-1, b).sum(axis=1)
        if t == 0 and first is not None:
            p = int(first)
        else:
            p = t + int(np.argmax(blk))
        scores.append(float(blk[p - t]))
        if p != t:
            ct, cp = np.arange(r, r + b), np.arange(p * b, (p + 1) * b)
            sw = np.concatenate([ct, cp])
            R[:, sw] = R[:, np.concatenate([cp, ct])]
            cn[sw] = cn[np.concatenate([cp, ct])]
            cref[sw] = cref[np.concatenate([cp, ct])]
            order[t], order[p] = order[p], order[t]
        U, _ = np.linalg.qr(R[r:, r:r + b], mode="complete")
        R[r:, r:] = U.T @ R[r:, r:]
        R[r + b:, r:r + b] = 0.0
        if want_q:
            Q[:, r:] = Q[:, r:] @ U
        if update == "downdate":
            c = slice(r + b, N)
            cn[c] = cn[c] - np.sum(R[r:r + b, c] ** 2, axis=0)
            bad = np.flatnonzero(cn[c] <= _TOL_DOWNDATE * cref[c]) + r + b
            if bad.size:
                cn[bad] = np.sum(R[r + b:, bad] ** 2, axis=0)
                cref[bad] = cn[bad]
                recomputed += int(bad.size)
            cn[c] = np.maximum(cn[c], 0.0)
    return {"order": [int(j) for j in order], "R": R, "Q": Q, "scores": scores,
            "recomputed": recomputed, "steps": kk}
