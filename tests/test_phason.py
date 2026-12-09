"""Singular windows: margin diagnostic, symmetric shift scan, desingularization."""
import numpy as np
import pytest

from qc_approximants import icosahedral, preset_approximant, make_window, SiteClass, generate
from qc_approximants.checks import spacegroup
from qc_approximants.generate import window_margin
from qc_approximants.phason import desingularize, symmetric_shifts


def setup(order, scales=None, a=1.0, boundary="generic"):
    scales = scales or {"v": 1.0}
    pos = {"v": np.zeros(6), "bc": np.full(6, 0.5)}
    ap = preset_approximant(icosahedral(a), "icosahedral", order)
    sites = [SiteClass(k, pos[k], "Al" if k == "v" else "Cu") for k in scales]
    W = {k: make_window("canonical", ap.perp_map, s, boundary=boundary) for k, s in scales.items()}
    return ap, sites, W, {s.name: s.species[0] for s in sites}


@pytest.mark.parametrize("a", [1.0, 8.0])
def test_boundary_count_is_scale_invariant(a):
    # the closed-mode tolerance must not grow with the window size
    ap, sites, W, sp = setup("2/1", a=a)
    m, nb = window_margin(ap, sites, W, np.zeros(3))
    assert m < 1e-12 and nb == 50
    counts = {bd: len(generate(ap, sites, sp, setup("2/1", a=a, boundary=bd)[2])[0]) for bd in ("open", "closed")}
    assert counts["closed"] - counts["open"] == nb


def test_desingularize_unshifted_2_1_keeps_3fold_and_count():
    ap, sites, W, sp = setup("2/1", a=8.0)
    u, info = desingularize(ap, sites, sp, W, np.zeros(3))
    atoms, gi = generate(ap, sites, sp, W, shift=u)
    assert info["desingularized"] and not gi["singular"] and gi["window_margin"] > 1e-4
    assert len(atoms) == 136
    assert spacegroup(atoms, 1e-4) == "R3 (146)" == info["spacegroup"]


def test_desingularize_leaves_nonsingular_shift_alone():
    ap, sites, W, sp = setup("1/1", {"v": 0.8}, a=8.0)
    u, info = desingularize(ap, sites, sp, W, np.zeros(3))
    assert not info["desingularized"] and np.allclose(u, 0)


@pytest.mark.parametrize("order,scales,sg,n", [
    ("2/1", {"v": 1.0}, "Pa-3 (205)", 136),       # canonical 2/1: u = (½,½,½)
    ("1/1", {"v": 1.0}, "I2_13 (199)", 16),       # canonical 1/1: no non-singular Im-3 exists
    ("1/1", {"v": 0.8}, "Im-3 (204)", 13),        # scaled 1/1: u = 0 is fine
])
def test_symmetric_scan_finds_most_symmetric(order, scales, sg, n):
    ap, sites, W, sp = setup(order, scales, a=8.0)
    best = symmetric_shifts(ap, sites, sp, W)[0]
    assert best["spacegroup"] == sg and best["n_atoms"] == n and best["window_margin"] > 1e-3


def test_run_auto_has_no_singular_candidates(tmp_path):
    from qc_approximants import load_spec, run
    spec = dict(hyperlattice=dict(preset="icosahedral", a_nd=8.0),
                sites=[dict(name="v", position=[0] * 6, species="Al")],
                windows=dict(shape="canonical", scale={"v": 1.0}),
                orders=["1/1", "2/1"], phason=dict(n_shifts=1, seed=0, symmetric=2),
                constraints=dict(min_distance={"default": 2.0}), sampling=dict(n=1))
    recs = run(load_spec(spec), tmp_path, verbose=False)
    assert recs and not any(r["singular"] for r in recs)
    assert any(r.get("desingularized") for r in recs)
    sgs = {r["spacegroup"] for r in recs if r["accepted"]}
    assert "Pa-3 (205)" in sgs and "I2_13 (199)" in sgs
