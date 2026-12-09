import numpy as np
import pytest

from qc_approximants import TAU, icosahedral, fibonacci, octagonal, preset_approximant, convergents
from qc_approximants.approximant import (row_reduce_with_transform, icosahedral_cubic_vectors,
                                         search_approximant_vectors, lll_transform)
from qc_approximants.hyperlattice import centering_vectors


@pytest.mark.parametrize("lat", [icosahedral(), fibonacci(), octagonal()])
def test_projectors_orthonormal(lat):
    E = np.vstack([lat.E_par, lat.E_perp])
    assert np.allclose(E @ E.T, np.eye(lat.n), atol=1e-12)


def test_row_reduction_random():
    rng = np.random.default_rng(1)
    for _ in range(50):
        n, d = rng.integers(2, 7), None
        d = rng.integers(1, n)
        L = rng.integers(-5, 6, size=(n, d))
        if np.linalg.matrix_rank(L) < d:
            continue
        U, Ui, H = map(np.array, row_reduce_with_transform(L))
        assert round(abs(np.linalg.det(U))) == 1
        assert np.array_equal(U @ Ui, np.eye(n, dtype=int))
        UL = U @ L
        assert np.array_equal(UL[:d], H) and not UL[d:].any()
        assert np.array_equal(H, np.triu(H)) and (np.diag(H) > 0).all()


def test_lll_unimodular():
    rng = np.random.default_rng(2)
    B = rng.normal(size=(3, 3)) @ np.array([[1, 7, 3], [0, 1, 5], [0, 0, 1]])
    V = lll_transform(B)
    assert round(abs(np.linalg.det(V))) == 1
    assert np.linalg.norm(B @ V, axis=0).max() <= np.linalg.norm(B, axis=0).max() + 1e-9


@pytest.mark.parametrize("order", ["1/1", "2/1", "3/2", "5/3"])
def test_icosahedral_approximant_algebra(order):
    lat = icosahedral(1.0)
    ap = preset_approximant(lat, "icosahedral", order)
    assert np.allclose(ap.perp_map @ ap.S, 0, atol=1e-10)          # periodic
    assert np.allclose(ap.perp_map @ ap.L, 0, atol=1e-10)
    SM = np.hstack([ap.S, ap.M])
    assert round(abs(np.linalg.det(SM))) == 1                     # unimodular
    C = ap.conventional_cell
    assert np.allclose(C, np.diag(np.diag(C)), atol=1e-10)        # cubic, along x, y, z
    assert np.allclose(np.diag(C), C[0, 0])
    # |det Q| * V_prim = |det B|
    assert np.isclose(abs(np.linalg.det(ap.Q)) * abs(np.linalg.det(ap.primitive_cell)),
                      lat.cell_volume, rtol=1e-10)


def test_icosahedral_cell_edges_scale_by_tau():
    lat = icosahedral(1.0)
    a = [preset_approximant(lat, "icosahedral", o).conventional_cell[0, 0] for o in ["1/1", "2/1", "3/2", "5/3"]]
    assert np.allclose(np.array(a[1:]) / np.array(a[:-1]), TAU)
    # edge ∝ q + pτ with the 1/1 edge = τ² · 2/√(2(2+τ)) for a_nd = 1
    assert np.isclose(a[0], TAU ** 2 * 2 / np.sqrt(2 * (2 + TAU)))
    s = [preset_approximant(lat, "icosahedral", o).strain_norm for o in ["1/1", "2/1", "3/2"]]
    assert s[0] > s[1] > s[2]


def test_icosahedral_1_1_is_body_centred():
    ap = preset_approximant(icosahedral(), "icosahedral", "1/1")
    assert ap.index == 2                                          # bcc: primitive cell is half the cube
    assert preset_approximant(icosahedral(), "icosahedral", "2/1").index == 1


def test_convergents_of_tau():
    assert convergents(TAU, 6) == [(1, 1), (2, 1), (3, 2), (5, 3), (8, 5), (13, 8)]


def test_search_recovers_icosahedral_cell_vectors():
    lat = icosahedral(1.0)
    found = search_approximant_vectors(lat, [1, 0, 0], max_coeff=2)
    pars = [p for _, p, _ in found]
    for o in ["1/1", "2/1"]:
        a = preset_approximant(lat, "icosahedral", o).conventional_cell[0, 0]
        assert any(np.isclose(a, p) for p in pars)


def test_centering_counts():
    assert len(centering_vectors(6, "P")) == 0
    assert len(centering_vectors(6, "I")) == 1
    assert len(centering_vectors(6, "F")) == 31
