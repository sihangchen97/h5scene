"""Sizes on a uv map, against a sheet whose size is known."""
import numpy as np

from h5scene import H5Geo
from h5scene.uvmetric import metric, rasterize, resolution_for, skin_area


def _sheet(path, sx=.2, sy=.1, u=(.25, .75), v=(.5, 1.)):
    """a sx x sy m rectangle mapped to u x v"""
    P = np.array([[0, 0, 0], [sx, 0, 0], [sx, sy, 0], [0, sy, 0]], np.float32)
    c = np.array([[u[0], v[0]], [u[1], v[0]], [u[1], v[1]], [u[0], v[1]]], np.float32)
    T = np.array([[0, 1, 2], [0, 2, 3]])
    g = H5Geo.create(path, P, is_metric=True)
    g.set_triangles(T)
    g.set_vertex_attr("uv", c[T].reshape(-1, 2))
    return g


def test_area_and_metric_of_a_known_sheet(tmp_path):
    with _sheet(tmp_path / "a.h5") as g:
        a = skin_area(g, 64, 64)
        assert np.isclose(a.sum(), .02, rtol=1e-3) and a[:32, 16:48].min() > 0 and a[32:].sum() == 0 and a[:, :16].sum() == 0
        m = metric(g, 64, 64)[5, 20]
        assert np.allclose(m, [(.2 / 32) ** 2, 0, (.1 / 32) ** 2], atol=1e-9) and np.isnan(metric(g, 64, 64)[50, 20]).all()


def test_rasterize_returns_the_point_under_the_texel(tmp_path):
    with _sheet(tmp_path / "a.h5") as g:
        prim, b = rasterize(g, 32, 32)
        i, j = np.where(prim >= 0)
        X = (g.P()[g.triangles()[prim[i, j]]] * b[i, j][:, :, None]).sum(1)
        u, v = (j + .5) / 32, 1 - (i + .5) / 32
        assert np.allclose(X[:, 0], (u - .25) / .5 * .2, atol=1e-6) and np.allclose(X[:, 1], (v - .5) / .5 * .1, atol=1e-6)


def test_resolution_for_a_cell_size(tmp_path):
    with _sheet(tmp_path / "a.h5", sx=.1, sy=.1) as g:                # .5 of the map = 10 cm: a 1 mm texel needs 200
        assert resolution_for(g, .001) == 200 and resolution_for(g, .0005) == 400
