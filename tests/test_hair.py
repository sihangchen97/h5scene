"""H5Hair, H5HairTex, and what they need from H5Geo: motion, textures, ids."""
import h5py
import numpy as np
import pytest

from h5scene import H5Geo, H5Hair, H5HairTex
from h5scene.h5hair import resample
from h5scene.h5hairtex import g2p, p2g, texel


def _mixed(seed=0):
    rng = np.random.default_rng(seed)
    count = np.array([5, 1, 9, 2])
    return np.concatenate([np.cumsum(rng.random((c, 3)), 0) for c in count]).astype(np.float32), count


def test_fixed_round_trip(tmp_path):
    X = np.random.default_rng(0).random((7, 32, 3)).astype(np.float32)
    with H5Hair.create(tmp_path / "a.h5", X, up="z", is_metric=True) as h:
        h.set_meta(dataset="d", license="CC-BY 4.0", tags={"a": "b"})
    with H5Hair.open(tmp_path / "a.h5") as h:
        assert (h.S, h.M, h.strand_size, h.up, h.is_metric, h.n_frames) == (7, 224, 32, "z", True, 0)
        assert np.array_equal(h.strands(), X) and np.array_equal(h.strand(-1), X[-1]) and np.array_equal(h.roots(), X[:, 0])
        assert "strands/count" not in h.h and h.meta("license") == "CC-BY 4.0"


def test_mixed_round_trip(tmp_path):
    P, c = _mixed()
    H5Hair.create(tmp_path / "a.h5", P, c, up="y").close()
    with H5Hair.open(tmp_path / "a.h5") as h:
        assert h.strand_size == 0 and np.array_equal(h.counts, c) and np.array_equal(h.P(), P)
        assert np.array_equal(h.strand(2), P[6:15]) and h.strand(1).shape == (1, 3)
        with pytest.raises(ValueError, match="different numbers"):
            h.strands()
        assert h.strands(16).shape == (4, 16, 3)


def test_resample_is_by_arc_length_and_per_strand():
    P = np.array([[0, 0, 0], [1, 0, 0], [4, 0, 0], [9, 9, 9], [0, 5, 0], [0, 5, 2]], float)
    X = resample(P, [3, 1, 2], 5)
    assert np.allclose(X[0, :, 0], [0, 1, 2, 3, 4]) and np.allclose(X[1], 9) and np.allclose(X[2, :, 2], [0, .5, 1, 1.5, 2])
    Y = resample(np.zeros((3, 3)), [3], 4)                        # zero length: no NaN
    assert np.isfinite(Y).all()


def test_resample_same_points_is_identity():
    t = np.linspace(0, 1, 50)
    X = np.stack([t, 0 * t, 0 * t], 1)[None] * np.arange(1, 4)[:, None, None]
    assert np.allclose(resample(X.reshape(-1, 3), [50] * 3, 50), X, atol=1e-6)


@pytest.mark.parametrize("P,count,kw", [(np.zeros((4, 3)), [2, 1], {}), (np.zeros((4, 3)), [4, 0], {}), (np.full((4, 3), np.nan), [4], {}),
                                        (np.zeros((2, 4, 2)), None, {}), (np.zeros((4, 3)), [4], {"up": "x"})])
def test_bad_create_leaves_no_file(tmp_path, P, count, kw):
    with pytest.raises(ValueError):
        H5Hair.create(tmp_path / "a.h5", P, count, **{"up": "y", **kw})
    assert not (tmp_path / "a.h5").exists()


def test_attributes_check_rows_and_types(tmp_path):
    P, c = _mixed()
    with H5Hair.create(tmp_path / "a.h5", P, c, up="y") as h:
        h.set_strand_attr("root_uv", np.zeros((4, 2)))
        h.set_strand_attr("layer", np.arange(4))
        h.set_strand_attr("my_score", np.zeros(4))
        h.set_point_attr("width", np.ones(len(P)))
        assert h.strand_attr("layer").dtype == np.int32 and h.point_attr("width").dtype == np.float32 and h.strand_attr("none") is None
        for bad in (lambda: h.set_strand_attr("root_uv", np.zeros((3, 2))), lambda: h.set_strand_attr("root_uv", np.zeros((4, 3))),
                    lambda: h.set_point_attr("width", np.ones(4))):
            with pytest.raises(ValueError):
                bad()
        with pytest.raises(TypeError):
            h.set_strand_attr("layer", np.zeros(4))


TRI = np.array([[0, 1, 2], [2, 3, 4]])


def _geo(path, tri=TRI, uv=0.0):
    g = H5Geo.create(path, np.random.default_rng(1).random((5, 3)).astype(np.float32))
    g.set_triangles(tri)
    g.set_vertex_attr("uv", np.full((3 * len(tri), 2), uv, np.float32))
    return g


def test_motion_and_mesh_link(tmp_path):
    P, c = _mixed()
    (tmp_path / "sub").mkdir()
    with _geo(tmp_path / "body.h5") as g:
        g.set_motion(np.stack([g.P() + t for t in range(3)]), 24)
    with H5Hair.create(tmp_path / "sub" / "a.h5", P, c, up="y") as h:
        with pytest.raises(ValueError, match="no mesh"):
            h.mesh()
        with pytest.raises(ValueError):
            h.set_motion(np.zeros((3, len(P) + 1, 3)), 24)
        h.set_motion(np.stack([P + t for t in range(3)]), 24)
        h.set_mesh(tmp_path / "body.h5")
    with H5Hair.open(tmp_path / "sub" / "a.h5") as h:
        assert h.attr("mesh") == "../body.h5" and h.n_frames == 3 and h.fps == 24
        assert np.allclose(h.frame(-1), P + 2) and h.strands(8, t=1).shape == (4, 8, 3)
        with h.mesh() as g:
            assert g.n_frames == 3 and np.allclose(g.frame(2), g.P() + 2, atol=1e-6)


def test_wrong_or_missing_mesh_is_refused(tmp_path):
    P, c = _mixed()
    _geo(tmp_path / "body.h5").close()
    with H5Hair.create(tmp_path / "a.h5", P, c, up="y") as h:
        h.set_mesh(tmp_path / "body.h5")
    with H5HairTex.create(tmp_path / "g.h5", up="y") as g:
        g.set_mesh(tmp_path / "body.h5")
    _geo(tmp_path / "body.h5", uv=.5).close()                       # same triangles, other uv: fine for strands, not for maps
    with H5Hair.open(tmp_path / "a.h5") as h, H5HairTex.open(tmp_path / "g.h5") as g:
        h.mesh().close()
        with pytest.raises(ValueError, match="uv_id"):
            g.mesh()
        _geo(tmp_path / "body.h5", tri=TRI[:, ::-1]).close()
        with pytest.raises(ValueError, match="topology_id"):
            h.mesh()
        (tmp_path / "body.h5").unlink()
        with pytest.raises(FileNotFoundError):
            h.mesh()


def test_frame_counts_of_hair_and_mesh_must_agree(tmp_path):
    P, c = _mixed()
    with _geo(tmp_path / "body.h5") as g:
        g.set_motion(np.stack([g.P()] * 4), 24)
    with H5Hair.create(tmp_path / "a.h5", P, c, up="y") as h:
        h.set_motion(np.stack([P] * 3), 24)
        h.set_mesh(tmp_path / "body.h5")
        with pytest.raises(ValueError, match="frames"):
            h.mesh()


def test_geo_texture_is_lossless(tmp_path):
    img = np.random.default_rng(0).integers(0, 256, (16, 24, 3)).astype(np.uint8)
    with _geo(tmp_path / "b.h5") as g:
        g.set_texture("albedo", img)
        with pytest.raises(ValueError):
            g.set_texture("density", np.zeros((4, 4, 3), np.float32))
    with H5Geo.open(tmp_path / "b.h5") as g:
        assert g.textures == ["albedo"] and np.array_equal(g.texture("albedo"), img) and g.n_frames == 0


def test_grid_round_trip_and_axes(tmp_path):
    r = np.random.default_rng(0)
    a, b, m = r.random((8, 9, 31, 3)).astype(np.float32), r.random((4, 8, 9, 5, 2)).astype(np.float16), r.random((8, 9, 1)) > .5
    e = [0, .001, .002, .004, .008, .02]
    with H5HairTex.create(tmp_path / "g.h5", up="z", is_metric=True) as g:
        g.set_map("offset", a, "HWKC", frame="tangent", note="n")
        g.set_map("speed", b, "THWLC", frame="world", h_edges=e, fps=24)
        g.set_map("mask", m, "HWC")
        for bad in (lambda: g.set_map("x", a, "HWC"), lambda: g.set_map("x", a, "HWLC"), lambda: g.set_map("x", a, "HWKC", h_edges=e),
                    lambda: g.set_map("x", b, "THWLC", h_edges=e), lambda: g.set_map("x", b, "THWLC", h_edges=e, fps=30),
                    lambda: g.set_map("x", b, "THWLC", h_edges=e[::-1], fps=24), lambda: g.set_map("a/b", m, "HWC")):
            with pytest.raises(ValueError):
                bad()
    with H5HairTex.open(tmp_path / "g.h5") as g:
        assert g.maps == ["mask", "offset", "speed"] and np.array_equal(g.map("offset"), a) and np.array_equal(g.map("mask"), m)
        assert g.map("speed").dtype == np.float16 and np.array_equal(g.map("speed", t=-1), b[-1]) and np.allclose(g.h_edges("speed"), e)
        assert g.shape("speed") == {"T": 4, "H": 8, "W": 9, "L": 5, "C": 2} and g.shape("offset")["K"] == 31
        assert g.axes("offset") == "HWKC" and g.frame_of("offset") == "tangent" and g.h_edges("offset") is None and g.fps == 24


def test_texel_convention_matches_images():
    i, j = texel([[0.01, 0.99], [0.99, 0.01], [1, 1], [0, 0]], 4, 8)
    assert i.tolist() == [0, 3, 0, 3] and j.tolist() == [0, 7, 7, 0]


def test_p2g_mean_sum_and_layers():
    uv = np.array([[.1, .9], [.1, .9], [.9, .1]])
    a = np.array([[1., 0], [3, 0], [5, 1]])
    m, n = p2g(uv, a, 2, 2)
    assert m[0, 0].tolist() == [2, 0] and m[1, 1].tolist() == [5, 1] and n.tolist() == [[2, 0], [0, 1]]
    m, n = p2g(uv, a, 2, 2, h=np.array([.001, .003, .9]), h_edges=[0, .002, .004], reduce="sum")
    assert m[0, 0].tolist() == [[1, 0], [3, 0]] and n.sum() == 2       # the point above the top layer is left out


def test_g2p_is_exact_for_linear_maps_and_respects_the_mask():
    H, W = 16, 32
    v, u = np.meshgrid(1 - (np.arange(H) + .5) / H, (np.arange(W) + .5) / W, indexing="ij")
    m = np.stack([u, v], -1)
    uv = np.random.default_rng(0).uniform(.1, .9, (200, 2))
    assert np.allclose(g2p(m, uv), uv, atol=1e-5)
    one = np.zeros((4, 4), bool)
    one[1, 1] = True
    out = g2p(np.full((4, 4, 1), 7.), [[.4, .6], [.95, .05]], one)     # near the one valid texel: its value; far away: NaN
    assert out[0, 0] == 7 and np.isnan(out[1, 0])


def test_wrong_file_and_broken_rows_are_refused(tmp_path):
    H5Geo.create(tmp_path / "g.h5", np.zeros((3, 3), np.float32)).close()
    with pytest.raises(ValueError):
        H5Hair.open(tmp_path / "g.h5")
    P, c = _mixed()
    H5Hair.create(tmp_path / "a.h5", P, c, up="y").close()
    with h5py.File(tmp_path / "a.h5", "r+") as f:
        f["strands/layer"] = np.zeros(3)
    with pytest.raises(ValueError, match="rows"):
        H5Hair.open(tmp_path / "a.h5")


def test_peek(tmp_path):
    P, c = _mixed()
    H5Hair.create(tmp_path / "a.h5", P, c, up="y").close()
    p = H5Hair.peek(tmp_path / "a.h5")
    assert p["file_type"] == "h5hair" and p["n_strands"] == 4 and p["up"] == "y"
