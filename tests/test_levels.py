"""Strands at 2**n + 1 points: exact loops, known error, stored points as the reference."""
import numpy as np
import pytest

from h5scene import H5Hair
from h5scene.levels import LEVELS, coarsen, down, error, evaluate, fit, join, level_for, refine, split, up


def _helix(n, turns=3, S=5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    r, h, p = rng.uniform(.002, .01, (S, 1)), rng.uniform(.05, .2, (S, 1)), rng.uniform(0, 6, (S, 1))
    a = 2 * np.pi * turns * t + p
    return np.stack([r * np.cos(a), r * np.sin(a), h * t], 2) + rng.random((S, 1, 3))


def _flat(X):
    return X.reshape(-1, 3), np.full(len(X), X.shape[1])


def test_a_level_is_exactly_a_finer_level_too():
    C = np.random.default_rng(0).random((4, 9, 3))
    F = up(up(up(C)))
    assert F.shape[1] == 65 and np.array_equal(down(down(down(F))), C)
    assert np.abs(evaluate(F, 777) - evaluate(C, 777)).max() < 1e-13                       # the same curve, not only the same points


def test_ten_loops_change_nothing():
    C = X = fit(*_flat(_helix(100)), 17)
    for _ in range(10):
        X = down(down(up(up(X))))
    assert np.array_equal(X, C)


def test_split_and_join_are_inverse():
    C = fit(*_flat(_helix(200)), 129)
    parts = split(C)
    assert [p.shape[1] for p in parts] == [9, 8, 16, 32, 64] and np.abs(join(parts) - C).max() < 1e-15
    assert np.abs(join(parts[:3]) - down(down(C))).max() < 1e-15


def test_fit_keeps_the_root_and_gets_closer_with_every_level():
    P, c = _flat(_helix(256))
    e = []
    for K in LEVELS:
        C = fit(P, c, K)
        assert np.array_equal(C[:, 0], P[::256])
        e.append(error(C, P, c).max())
    assert all(a > b for a, b in zip(e, e[1:4])) and e[0] > 1e-3 and e[3] < 1e-4


def test_error_is_the_distance_at_the_stored_points():
    X = _helix(50, S=3)
    C = fit(*_flat(X), 65)
    e = error(C + np.array([0, .003, 0]), *_flat(X))
    assert np.allclose(e, .003, atol=2e-4)


def test_level_for_mixed_strands():
    line, curl = np.linspace([0, 0, 0], [0, 0, .1], 7), _helix(256, turns=12, S=1)[0]
    P, c = np.concatenate([line, curl, [[1., 1, 1]]]), np.array([7, 256, 1])
    K, e = level_for(P, c, 2e-4)
    assert K[0] == 9 and K[1] in (65, 129) and K[2] == 9 and (e <= 2e-4).all()
    assert level_for(P, c, 1e-9)[0][1] == 0                                                # nothing is close enough: keep the stored points


def test_bad_sizes():
    for f in (lambda: evaluate(np.zeros((1, 16, 3)), 10), lambda: fit(np.zeros((4, 3)), [4], 100), lambda: up(np.zeros((1, 257, 3))),
              lambda: down(np.zeros((1, 9, 3))), lambda: fit(np.zeros((4, 3)), [3], 9)):
        with pytest.raises(ValueError):
            f()


def test_from_a_file(tmp_path):
    X = _helix(100).astype(np.float32)
    with H5Hair.create(tmp_path / "a.h5", X, up="z", is_metric=True) as h:
        C, e = h.level(33)
        assert np.array_equal(C, fit(h.P(), h.counts, 33)) and np.array_equal(e, error(C, h.P(), h.counts))
        assert np.array_equal(h.strands(), X)                                              # the stored points are untouched


def test_refine_keeps_every_stored_point_and_coarsen_undoes_it():
    rng = np.random.default_rng(0)
    c = np.array([8, 1, 2, 13, 8, 100])
    P = np.concatenate([np.cumsum(rng.normal(size=(k, 3)), 0) for k in c]).astype(np.float32)
    F, f = refine(P, c, 3)
    assert f.tolist() == [57, 1, 9, 97, 57, 793] and F.dtype == np.float32
    for m in (3, 1):                                                                       # all at once, or level by level
        B, b = F, f
        for _ in range(3 // m):
            B, b = coarsen(B, b, m)
        assert np.array_equal(B, P) and np.array_equal(b, c)
    G, g = refine(P, c, 1)
    assert np.array_equal(coarsen(F, f, 2)[0], G) and g[0] == 15                           # one curve, read at several densities
    with pytest.raises(ValueError):
        coarsen(P, c)


def test_refined_points_lie_nearer_the_true_curve_than_straight_segments():
    X, T = _helix(17, turns=1.5), _helix(4 * 16 + 1, turns=1.5)
    F, f = refine(*_flat(X), 2)
    e = np.linalg.norm(F.reshape(T.shape) - T, axis=2)
    line = np.stack([[np.interp(np.arange(65) / 4, np.arange(17), X[i, :, k]) for k in range(3)] for i in range(len(X))]).transpose(0, 2, 1)
    line = np.linalg.norm(line - T, axis=2).max()
    assert e[:, 8:-8].max() < .05 * line and e.max() < .5 * line                          # the spline has no curvature at its two ends


def test_refine_survives_repeated_points_and_straight_strands():
    P = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 2.]])
    F, _ = refine(P, [4], 2)
    assert np.isfinite(F).all() and np.allclose(F[:, :2], 0) and F[:, 2].min() > -.2 and F[:, 2].max() < 2.2
