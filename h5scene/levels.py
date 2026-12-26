"""Strands at 2**n + 1 points: every level's points are a subset of the next one's, so going up and back down changes nothing.

A level with K = 9, 17, 33, 65, 129 or 257 points is the natural cubic spline through K points, equally spaced in t = arc length / length.
The numbers are points on the hair, not control points off it. A coarse spline is also a spline of every finer level, exactly.

    C = fit(P, count, 33)               strands with any number of points -> (S,33,3), least squares, root kept
    K, err = level_for(P, count, tol)   the fewest points per strand that stay within tol of every stored point; K = 0: none does
    up(C), down(C)                      33 -> 65, 65 -> 33; down(up(C)) == C
    evaluate(C, 100)                    any number of points, e.g. what another method or a metric wants
    split(C), join(parts)               coarsest level + what each finer level adds; join(split(C)) == C

The stored strands stay the reference; a level is a reading of them with a known error. More points do not bring back curls a coarse level lost.
A small distance does not mean the same look: short hair can stay within 0.5 mm and lose a third of its curl. Compare the turning as well."""
from functools import lru_cache

import numpy as np

LEVELS = (9, 17, 33, 65, 129, 257)
_N = 1025                                                                                 # samples per strand the fit sees


def _check(K):
    if K not in LEVELS:
        raise ValueError(f"a level has {LEVELS} points, got {K}")


@lru_cache(None)
def _second(K):
    """(K,K): point values -> second derivatives of the natural spline, in units of the spacing."""
    A, B = np.eye(K) * 4, np.zeros((K, K))
    i = np.arange(1, K - 1)
    A[i, i - 1] = A[i, i + 1] = 1
    A[0], A[-1] = np.eye(K)[0], np.eye(K)[-1]
    B[i, i - 1], B[i, i], B[i, i + 1] = 6, -12, 6
    return np.linalg.solve(A, B)


def _weights(t, K):
    x = np.clip(np.asarray(t, np.float64), 0, 1) * (K - 1)
    j = np.minimum(x.astype(np.int64), K - 2)
    b = x - j
    a = 1 - b
    return j, a, b, (a ** 3 - a) / 6, (b ** 3 - b) / 6


@lru_cache(None)
def _basis(K, n):
    """(n,K): values at K points -> values at n equally spaced t."""
    j, a, b, c, d = _weights(np.linspace(0, 1, n), K)
    r, M = np.arange(n), _second(K)
    B = c[:, None] * M[j] + d[:, None] * M[j + 1]
    B[r, j] += a
    B[r, j + 1] += b
    return B


@lru_cache(None)
def _solver(K):
    B = _basis(K, _N)
    return B[:, 0], np.linalg.pinv(B[:, 1:])


def _mul(M, X):
    return np.einsum("ij,sjc->sic", M, X, optimize=True)


def evaluate(C, n):
    """(S,K,3) level -> (S,n,3) points equally spaced in t."""
    C = np.asarray(C, np.float64)
    _check(C.shape[1])
    return _mul(_basis(C.shape[1], n), C)


def up(C):
    """(S,K,3) -> (S,2K-1,3), the same curves."""
    C = np.asarray(C, np.float64)
    _check(C.shape[1])
    _check(2 * C.shape[1] - 1)
    F = evaluate(C, 2 * C.shape[1] - 1)
    F[:, ::2] = C
    return F


def down(C):
    """(S,2K-1,3) -> (S,K,3), every second point."""
    C = np.asarray(C)
    _check(C.shape[1])
    _check((C.shape[1] + 1) // 2)
    return C[:, ::2]


def _params(P, count):
    P, count = np.asarray(P, np.float64), np.asarray(count, np.int64)
    if P.ndim != 2 or P.shape[1] != 3 or count.min() < 1 or count.sum() != len(P):
        raise ValueError(f"need (M,3) points and a count that sums to M, got {P.shape} and {count.sum()}")
    o = np.r_[0, np.cumsum(count)]
    seg = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1)]
    seg[o[:-1]] = 0.0
    s = np.cumsum(seg)
    s0 = np.repeat(s[o[:-1]], count)
    L = np.repeat(s[o[1:] - 1] - s[o[:-1]], count)
    return P, count, o, np.where(L > 0, (s - s0) / np.where(L > 0, L, 1), 0.0)


def fit(P, count, K):
    """Strands (M,3) + points per strand -> (S,K,3) float64: the level-K curves closest to them. The root is kept exactly."""
    from .h5hair import resample
    _check(K)
    P, count, o, _ = _params(P, count)
    b0, pinv = _solver(K)
    out = np.empty((len(count), K, 3))
    for a in range(0, len(count), 4096):
        e = min(a + 4096, len(count))
        Q = resample(P[o[a]:o[e]], count[a:e], _N).astype(np.float64)
        r = P[o[a:e]][:, None]
        out[a:e, :1] = r
        out[a:e, 1:] = _mul(pinv, Q - b0[None, :, None] * r)
    return out


def error(C, P, count):
    """(S,) the largest distance between a stored point and the curve at the same arc length, in the file's unit.
    It is an upper bound of the distance from the stored points to the curve."""
    C = np.asarray(C, np.float64)
    _check(C.shape[1])
    P, count, o, t = _params(P, count)
    s = np.repeat(np.arange(len(count)), count)
    M = _mul(_second(C.shape[1]), C)
    j, a, b, c, d = (x[:, None] if x.dtype != np.int64 else x for x in _weights(t, C.shape[1]))
    Q = a * C[s, j] + b * C[s, j + 1] + c * M[s, j] + d * M[s, j + 1]
    return np.maximum.reduceat(np.linalg.norm(Q - P, axis=1), o[:-1])


def level_for(P, count, tol):
    """-> K (S,) int64, the smallest level within tol of all stored points (0 = none: use the stored points), and its error (S,)."""
    P, count, o, _ = _params(P, count)
    K, err, todo = np.zeros(len(count), np.int64), np.full(len(count), np.inf), np.arange(len(count))
    for k in LEVELS:
        m = np.zeros(len(count), bool)
        m[todo] = True
        Q, c = P[np.repeat(m, count)], count[todo]
        e = error(fit(Q, c, k), Q, c)
        K[todo[e <= tol]] = k
        err[todo] = np.minimum(err[todo], e)
        todo = todo[e > tol]
        if not len(todo):
            break
    return K, err


def split(C):
    """(S,K,3) -> [(S,9,3), then (S,k//2,3) per finer level]: the coarsest points and what each level adds at its new points."""
    C = np.asarray(C, np.float64)
    _check(C.shape[1])
    parts = []
    while C.shape[1] > LEVELS[0]:
        coarse = down(C)
        parts.append(C[:, 1::2] - up(coarse)[:, 1::2])
        C = coarse
    return [C.copy()] + parts[::-1]


def join(parts):
    """The inverse of split. Leave out the last parts, or change one, to get a smoother or a different hair."""
    C = np.asarray(parts[0], np.float64)
    for d in parts[1:]:
        C = up(C)
        C[:, 1::2] += d
    return C
