"""Hyperlattice-only decorations: dual-face ODs, points, clusters, symmetry tools."""
from pathlib import Path
import numpy as np
import pytest

from qc_approximants import (TAU, icosahedral, octagonal, fibonacci, preset_approximant, load_spec, run)
from qc_approximants.checks import min_distances, spacegroup
from qc_approximants.decoration import face_types, finalize, cluster_centre_od
from qc_approximants.generate import generate
from qc_approximants.io import build_windows
from qc_approximants.phason import desingularize
from qc_approximants.symmetry import orbit, point_group, shells
from qc_approximants.window import canonical_window

ELS = ["Fe", "Co", "Ni", "Cu", "Zn"]


def all_types_structure(preset, a, order, shift=None, scale=1.0):
    from qc_approximants.hyperlattice import from_spec
    lat = from_spec(dict(preset=preset, a_nd=a))
    types = face_types(lat)
    spec = dict(hyperlattice=dict(preset=preset, a_nd=a),
                decoration=dict(types={t: {"species": ELS[i], "scale": scale} for i, t in enumerate(types)}))
    S = load_spec(spec)
    ap = preset_approximant(lat, preset, order)
    sc = {g.scale_key: scale for g in S.groups}
    sp = {g.name: g.species[0] for g in S.groups}
    cls, W, spm = build_windows(S.groups, ap.perp_map, sc, sp)
    if shift is None:
        shift, _ = desingularize(ap, cls, spm, W, np.zeros(lat.n - lat.d))
    atoms, info = generate(ap, cls, spm, W, shift=shift)
    counts = {t: int(np.sum(np.array(atoms.get_chemical_symbols()) == ELS[i])) for i, t in enumerate(types)}
    return atoms, info, counts, types, ap


def test_point_group_orders():
    assert len(point_group(icosahedral(1.0))) == 120
    assert len(point_group(octagonal(1.0))) == 16
    assert len(point_group(fibonacci(1.0))) == 2


def test_face_types_icosahedral():
    t = face_types(icosahedral(8.0))
    assert {k: len(v["faces"]) for k, v in t.items()} == {"V": 1, "E": 6, "F": 15, "C1": 10, "C2": 10}
    assert t["C1"]["aliases"] == ["C_prolate"] and t["C2"]["aliases"] == ["C_oblate"]


def test_fibonacci_midpoints():
    atoms, info, c, _, _ = all_types_structure("fibonacci", 1.0, "5/3")
    assert c == {"V": 8, "E1": 5, "E2": 3}          # 5 long and 3 short segments, one midpoint each


@pytest.mark.parametrize("preset,a,order,shift", [
    ("octagonal", 1.0, "3/2", None),
    ("icosahedral", 8.0, "1/1", [0.5, 0.25, 0.75]),
    ("icosahedral", 8.0, "2/1", [0.5, 0.5, 0.5]),
])
def test_dual_ods_build_one_tiling(preset, a, order, shift):
    atoms, info, c, types, ap = all_types_structure(preset, a, order, shift)
    assert not info["singular"] and info["n_merged"] == 0
    byk = {}
    for t, d in types.items():
        byk[d["k"]] = byk.get(d["k"], 0) + c[t]
    assert sum((-1) ** k * v for k, v in byk.items()) == 0           # Euler characteristic of the torus
    # the top-dimensional tiles fill the cell exactly
    top = max(byk)
    vol = 0.0
    labels = atoms.arrays["site_class"]
    for t, d in types.items():
        if d["k"] == top:
            for I in d["faces"]:
                name = f"{t}[{''.join(map(str, I))}]"
                G = ap.par_map[:, list(I)]
                vol += np.sqrt(abs(np.linalg.det(G.T @ G))) * np.sum(labels == name)
    cell = atoms.cell[:ap.lattice.d, :ap.lattice.d]
    assert np.isclose(vol, abs(np.linalg.det(cell)), rtol=1e-9)


def test_icosahedral_type_densities():
    from qc_approximants.decoration import describe
    rho = [float(l.split("density=")[1]) for l in describe(icosahedral(8.0))]
    assert np.allclose(rho[:3], [0.008501, 0.025503, 0.025503], rtol=1e-3)
    assert np.isclose(rho[3] / rho[4], TAU, rtol=1e-4)               # prolate : oblate = τ : 1


def test_shrinking_only_removes_atoms():
    full, _, _, _, _ = all_types_structure("icosahedral", 8.0, "2/1", [0.5, 0.5, 0.5])
    small, _, _, _, _ = all_types_structure("icosahedral", 8.0, "2/1", [0.5, 0.5, 0.5], scale=0.8)
    pf = {tuple(np.round(p, 5)) for p in full.get_scaled_positions() % 1}
    ps = {tuple(np.round(p, 5)) for p in small.get_scaled_positions() % 1}
    assert len(ps) < len(pf) and ps <= pf
    assert min_distances(small)["all"] >= min_distances(full)["all"] - 1e-9


def test_scale_auto_bound_respects_hard_distance():
    """scale: auto → [0.5, s_max(d_hard)]; s_max > 1 for V alone at d_hard = 1.5 Å (recall: expansion
    allowed), and just below s_max no generated pair is closer than d_hard."""
    from qc_approximants.io import build_windows
    from qc_approximants import preset_approximant, generate
    spec = dict(hyperlattice=dict(preset="icosahedral", a_nd=8.045),
                decoration=dict(types={"V": {"species": "Cd", "scale": "auto"}}),
                constraints={"hard": {"min_distance": 1.5}})
    S = load_spec(spec)
    lo, hi = S.window_scales["V"]
    assert lo == 0.5 and 1.0 < hi < 2.0
    for order in ("2/1", "3/2"):
        ap = preset_approximant(S.lattice, "icosahedral", order)
        for s in (hi * 0.999, hi * 1.05):
            cls, W, sp = build_windows(S.groups, ap.perp_map, {"V": s}, {"V": "Cd"})
            at, _ = generate(ap, cls, sp, W, shift=np.full(3, 0.137))
            d = min_distances(at)["all"]
            if s < hi:
                assert d >= 1.5 - 1e-6


def test_points_on_prolate_diagonal():
    spec = dict(hyperlattice=dict(preset="icosahedral", a_nd=8.0),
                decoration=dict(types={"C_prolate": {"species": "Cu",
                                                     "points": [{"along": "long", "t": 0.2, "species": "Zn"}]}}))
    S = load_spec(spec)
    ap = preset_approximant(S.lattice, "icosahedral", "2/1")
    cls, W, sp = build_windows(S.groups, ap.perp_map, {g.scale_key: 1.0 for g in S.groups},
                               {g.name: g.species[0] for g in S.groups})
    atoms, info = generate(ap, cls, sp, W, shift=[0.5, 0.5, 0.5])
    sym = np.array(atoms.get_chemical_symbols())
    assert (sym == "Zn").sum() == 2 * (sym == "Cu").sum()            # two points per prolate tile
    # each point lies at 0.2 × the long diagonal from a tile centre (6.74·2·0.2 Å)
    from ase.neighborlist import neighbor_list
    i, j, d = neighbor_list("ijd", atoms, 3.0)
    dcz = d[(sym[i] == "Cu") & (sym[j] == "Zn")]
    assert np.isclose(dcz.min(), 0.2 * 2 * 6.7429, atol=1e-3)


RTH = [[-.5] * 5 + [.5], [-.5] * 6]


def test_cluster_centre_od_is_rt_over_tau2():
    lat = icosahedral(8.0)
    G = point_group(lat)
    req = np.vstack([orbit(G, r) for r in RTH])
    assert len(req) == 32
    P = lat.E_perp @ lat.basis
    W = cluster_centre_od(P, np.full(6, 0.5), req)
    assert np.isclose(W.volume / canonical_window(P).volume, TAU ** -6, rtol=1e-9)
    # the strained 1/1 cannot host a complete RTH of tile vertices
    ap = preset_approximant(lat, "icosahedral", "1/1")
    assert cluster_centre_od(ap.perp_map, np.full(6, 0.5), req) is None


def test_shell_census_finds_yb_icosahedron():
    rows = shells(icosahedral(8.0), [0.5] * 6, 6.0)
    ico = [r for r in rows if r["multiplicity"] == 12 and np.isclose(r["radius"], 8 / np.sqrt(2), atol=1e-3)]
    assert ico and ico[0]["k"] == 6                                  # B ± e_i: body-centre points


def test_tsai_skeleton_example():
    recs = run(load_spec(str(Path(__file__).resolve().parents[1] / "examples" / "tsai_cluster_skeleton.yaml")), None, verbose=False)
    acc = {(r["order"], r["spacegroup"], r["formula"]) for r in recs if r["accepted"]}
    assert ("1/1", "Im-3 (204)", "Cd50Yb12") in acc                 # bcc clusters, Yb24 per cube
    assert any(o == "2/1" and sg == "Pa-3 (205)" and "Yb96" in f for o, sg, f in acc)   # 8 clusters


def test_clearing_and_ghost_removal():
    spec = dict(hyperlattice=dict(preset="icosahedral", a_nd=8.0),
                decoration=dict(types={"V": "Cd", "E": "Cd"},
                                clusters=[dict(name="tsai", centre=[.5] * 6, requires=RTH, od="qc", species=None,
                                               clear_radius=7.0,
                                               shells=[dict(name="ico", offset=[1, 0, 0, 0, 0, 0], species="Yb")])]))
    S = load_spec(spec)
    ap = preset_approximant(S.lattice, "icosahedral", "2/1")
    from qc_approximants.io import GHOST
    sp = {g.name: g.species[0] for g in S.groups}
    cls, W, spm = build_windows(S.groups, ap.perp_map, {g.scale_key: 1.0 for g in S.groups}, sp)
    atoms, _ = generate(ap, cls, spm, W, shift=[0.5, 0.5, 0.5])
    n_ghost = int(np.sum(np.array(atoms.get_chemical_symbols()) == GHOST))
    out, info = finalize(atoms, S.groups)
    assert n_ghost == info["n_clusters"]["tsai"] == 8
    assert GHOST not in out.get_chemical_symbols() and info["n_cleared"] > 0
    assert min_distances(out)["Cd-Yb"] > 3.0
