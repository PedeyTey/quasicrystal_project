"""Known vertex sets: Fibonacci chain, Ammann–Beenker, 3D Penrose (AKN) approximants."""
import numpy as np
import pytest
from ase.neighborlist import neighbor_list

from qc_approximants import (TAU, icosahedral, fibonacci, octagonal, preset_approximant, make_window,
                             SiteClass, generate, qc_density)
from qc_approximants.checks import min_distances, spacegroup, density
from qc_approximants.density import unstrained_windows


def build(lat, preset, order, shift=None, cell="primitive", scale=1.0, shape="canonical"):
    ap = preset_approximant(lat, preset, order)
    site = SiteClass("v", np.zeros(lat.n), "Al")
    W = {"v": make_window(shape, ap.perp_map, scale)}
    atoms, info = generate(ap, [site], {"v": "Al"}, W, shift=shift, cell=cell)
    return atoms, info, ap


# ---------------------------------------------------------------- Fibonacci

@pytest.mark.parametrize("p,q", [(1, 1), (2, 1), (3, 2), (5, 3), (8, 5), (13, 8)])
def test_fibonacci_counts_and_segments(p, q):
    lat = fibonacci(1.0)
    atoms, info, _ = build(lat, "fibonacci", f"{p}/{q}")
    assert len(atoms) == p + q
    x = np.sort(atoms.positions[:, 0])
    seg = np.diff(np.append(x, x[0] + atoms.cell[0, 0]))
    th = np.arctan(1 / TAU)
    long_, short = np.cos(th), np.sin(th)
    assert np.allclose(np.sort(seg)[::-1][:p], long_, atol=1e-9) or p == 0
    assert np.sum(np.isclose(seg, long_)) == p
    assert np.sum(np.isclose(seg, short)) == q


def test_fibonacci_phason_shift_keeps_counts_and_flips():
    lat = fibonacci(1.0)
    seqs = set()
    for u in np.linspace(0, 1, 13, endpoint=False):
        atoms, _, _ = build(lat, "fibonacci", "5/3", shift=[u])
        assert len(atoms) == 8
        x = np.sort(atoms.positions[:, 0])
        seg = np.round(np.diff(np.append(x, x[0] + atoms.cell[0, 0])), 6)
        # a cyclic segment sequence, read from its smallest rotation
        rots = [tuple(np.roll(seg, k)) for k in range(len(seg))]
        seqs.add(min(rots))
    assert len(seqs) == 1        # in 1D every shift is a translation of the same periodic chain


def _cyclic_segments(atoms):
    x = np.sort(atoms.positions[:, 0])
    seg = np.round(np.diff(np.append(x, x[0] + atoms.cell[0, 0])), 6)
    return min(tuple(np.roll(seg, k)) for k in range(len(seg)))


def test_fibonacci_shift_by_period_is_a_translation():
    # γ → γ + Q·1 maps accepted b → b + 1: the same structure, translated by par(M)
    lat = fibonacci(1.0)
    a, _, _ = build(lat, "fibonacci", "8/5", shift=[0.37])
    b, _, _ = build(lat, "fibonacci", "8/5", shift=[1.37])
    assert _cyclic_segments(a) == _cyclic_segments(b)
    assert len(a) == len(b)


# ---------------------------------------------------------------- Ammann–Beenker

@pytest.mark.parametrize("order,count", [("1/1", 7), ("3/2", 41), ("7/5", 239)])
def test_octagonal_known_counts(order, count):
    atoms, info, _ = build(octagonal(1.0), "octagonal", order)
    assert len(atoms) == count
    assert np.isclose(info["expected_atoms_primitive"], count)


# ---------------------------------------------------------------- 3D Penrose / AKN

@pytest.mark.parametrize("order,prim,conv", [("1/1", 16, 32), ("2/1", 136, 136), ("3/2", 576, 576)])
def test_akn_known_counts(order, prim, conv):
    lat = icosahedral(1.0)
    a, info, _ = build(lat, "icosahedral", order)
    assert len(a) == prim and np.isclose(info["expected_atoms_primitive"], prim)
    c, _, _ = build(lat, "icosahedral", order, cell="conventional")
    assert len(c) == conv


@pytest.mark.parametrize("order", ["1/1", "2/1", "3/2"])
def test_akn_shortest_distance_and_periodicity(order):
    lat = icosahedral(1.0)
    atoms, _, _ = build(lat, "icosahedral", order, cell="conventional")
    a_R = 1 / np.sqrt(2)                 # rhombohedron edge for a_nd = 1
    dm = min_distances(atoms)["all"]
    # shortest vertex distance of the 3D Penrose tiling: short diagonal of the
    # oblate rhombohedron, 0.5628 a_R (as obtained for every order)
    assert np.isclose(dm / a_R, 0.5628, atol=2e-4)
    big = atoms.repeat((2, 2, 2))        # no close pairs across cell boundaries
    assert neighbor_list("d", big, 0.99 * dm).size == 0


def _build_bd(order, boundary, shift=None):
    lat = icosahedral(1.0)
    ap = preset_approximant(lat, "icosahedral", order)
    W = {"v": make_window("canonical", ap.perp_map, 1.0, boundary=boundary)}
    return generate(ap, [SiteClass("v", np.zeros(6), "Al")], {"v": "Al"}, W, shift=shift, cell="conventional")


def test_akn_unshifted_window_is_singular_and_symmetric_modes_are_cubic():
    # the unshifted canonical window passes through lattice points: the generic
    # tie-break keeps the exact count but lowers the symmetry; open/closed keep it
    for order, sg_expected in [("1/1", "Im-3 (204)"), ("2/1", "Pm-3 (200)")]:
        a, info = _build_bd(order, "generic")
        assert info["singular"] and info["n_boundary_points"] > 0
        for bd in ("open", "closed"):
            b, _ = _build_bd(order, bd)
            assert spacegroup(b, 1e-4) == sg_expected


def test_akn_2_1_special_shift_is_nonsingular_pa3():
    # u = (½,½,½): non-singular, symmetric, Pa-3 (the Tsai 2/1 space group)
    counts = set()
    for bd in ("generic", "open", "closed"):
        a, info = _build_bd("2/1", bd, shift=[0.5, 0.5, 0.5])
        counts.add(len(a))
        assert spacegroup(a, 1e-4) == "Pa-3 (205)"
    assert counts == {136}
    assert not info["singular"]


def test_density_approaches_qc_limit():
    lat = icosahedral(1.0)
    site = SiteClass("v", np.zeros(6), "Al")
    rho_qc = qc_density(lat, [site], unstrained_windows(lat, [site], "canonical", {"v": 1.0}))
    errs = []
    for order in ["1/1", "2/1", "3/2"]:
        atoms, _, _ = build(lat, "icosahedral", order)
        errs.append(abs(density(atoms) - rho_qc) / rho_qc)
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.01


def test_sphere_window_same_mean_density():
    lat = icosahedral(1.0)
    a, ia, _ = build(lat, "icosahedral", "2/1", shape="sphere", shift=[0.1, 0.2, 0.3])
    assert abs(len(a) - ia["expected_atoms_primitive"]) <= 0.1 * ia["expected_atoms_primitive"]


def test_phason_shift_changes_structure_not_count_much():
    lat = icosahedral(1.0)
    a0, _, _ = build(lat, "icosahedral", "2/1")
    a1, i1, _ = build(lat, "icosahedral", "2/1", shift=[0.31, 0.47, 0.12])
    assert len(a1) == 136                      # canonical window: count fixed by vol/|det Q|
    p0 = {tuple(np.round(x, 6)) for x in a0.arrays["nd_coords"]}
    p1 = {tuple(np.round(x, 6)) for x in a1.arrays["nd_coords"]}
    assert p0 != p1
