"""Off-lattice shells, cubic sub-orbits, variants and energy screening."""
import numpy as np
import pytest
from ase.spacegroup import crystal

from qc_approximants import generate, load_spec, preset_approximant
from qc_approximants.decoration import cluster_centred_shifts, cubic_subgroup, finalize, shell_choices, suborbits
from qc_approximants.hyperlattice import from_spec
from qc_approximants.io import build_windows, run
from qc_approximants.phason import desingularize
from qc_approximants.symmetry import orbit, point_group, stabilizer

h = 0.5
RTH = [[-h] * 5 + [h], [-h] * 6]
LAT = dict(preset="icosahedral", centering="P", a_nd=7.448)


def _lat():
    return from_spec(LAT)


def test_cubic_subgroup_and_suborbits():
    lat = _lat()
    H = cubic_subgroup(lat)
    assert len(H) == 24                                        # T_h
    G = stabilizer(point_group(lat), [h] * 6)
    sizes = lambda v: sorted(len(s) for s in suborbits(orbit(G, v), H))
    assert sizes([1, 0, 0, 0, 0, 0]) == [12]                   # icosahedron: one T_h orbit
    assert sizes([h, -h, h, -h, h, 0]) == [12, 24, 24]         # icosidodecahedron + 2 × 24
    assert sizes([h, 0, h, 0, h, 0]) == [8, 12]                # dodecahedron: cube + 12
    assert sizes([1, -1, 0, 0, 0, 0]) == [6, 24]               # 2-fold axes


def test_off_lattice_shell_radius():
    spec = dict(hyperlattice=LAT, decoration=dict(types={}, clusters=[dict(
        name="t", centre=[h] * 6, od="qc", requires=RTH,
        shells=[dict(name="d", direction=[-h] * 5 + [h], radius=3.9, species="Au")])]))
    S = load_spec(spec)
    g = [g for g in S.groups if g.kind == "cluster_shell"][0]
    assert g.info["off_lattice"] and len(g.classes) == 20
    Pp = S.lattice.E_par @ S.lattice.basis
    r = [np.linalg.norm(Pp @ (c.position - np.full(6, h))) for c in g.classes]
    assert np.allclose(r, 3.9)


def test_variant_enumeration_counts():
    cl = dict(centre=[h] * 6, shells=[
        dict(name="a", offset=[h, -h, h, -h, h, 0], suborbits="enumerate"),          # 3 singles + all
        dict(name="b", direction=[-h] * 5 + [h], radius=[3.7, 3.9]),                  # 2 radii
        dict(name="c", offset=[h, 0, h, 0, h, 0], suborbits="enumerate", include_all=False)])  # 2
    assert len(shell_choices(_lat(), cl)) == 4 * 2 * 2


def test_reproduces_au_al_yb_1_1():
    """One sub-orbit variant gives every ordered site of the Au–Al–Yb 1/1 (Ishimasa 2011, Im-3)."""
    a = 14.500
    shells = [dict(name="Yb", offset=[0, 0, 0, 1, 0, 0], species="Yb"),
              dict(name="M1", offset=[h, -h, h, -h, h, 0], species="Au", suborbits=[[2]]),
              dict(name="M3", offset=[h, -h, 0, h, h, -h], species="Pt"),
              dict(name="M5", offset=[h, -h, h, h, h, h], species="Al", suborbits=[[1]]),
              dict(name="M8", offset=[h, 0, h, 0, h, 0], species="Ga", suborbits=[[1]]),
              dict(name="dod", direction=[-h] * 5 + [h], radius=3.83, species="Cu"),
              dict(name="M6", direction=[1, -1, 0, 0, 0, 0], radius=5.77, species="Ag", suborbits=[[1]])]
    S = load_spec(dict(hyperlattice=LAT, decoration=dict(types={}, clusters=[dict(
        name="t", centre=[h] * 6, od="qc", requires=RTH, shells=shells)])))
    assert len(S.variants) == 1
    ap = preset_approximant(S.lattice, "icosahedral", "1/1")
    sc = {g.scale_key: 1.0 for g in S.groups}
    sp = {g.name: g.species[0] for g in S.groups}
    cls, W, spm = build_windows(S.groups, ap.perp_map, sc, sp)
    u = cluster_centred_shifts(ap, S.groups, sc)[0]
    u, _ = desingularize(ap, cls, spm, W, u)
    at, _ = generate(ap, cls, spm, W, shift=u, cell="conventional")
    at, _ = finalize(at, S.groups)
    assert len(at) == 168
    real = {"Yb": [(0, .1894, .3035)], "Au": [(.3428, .1966, .1077)], "Pt": [(0, .5954, .6488)],
            "Al": [(.192, 0, .5)], "Ga": [(.25, .25, .25)], "Cu": [(0, .2503, .0856), (.1525,) * 3],
            "Ag": [(.398, 0, 0)]}
    R = {k: np.vstack([crystal("Cu", [x], spacegroup=204, cellpar=[a] * 3 + [90] * 3).get_scaled_positions()
                       for x in v]) for k, v in real.items()}
    sym, F = np.array(at.get_chemical_symbols()), at.get_scaled_positions()

    def nn(A, B):
        d = ((A[:, None] - B[None]) + .5) % 1 - .5
        return np.linalg.norm(d * a, axis=2).min(1)
    Gyb = F[sym == "Yb"]
    t = min((nn(Gyb + (R["Yb"][0] - g), R["Yb"]).mean(), tuple(R["Yb"][0] - g)) for g in Gyb)[1]
    for k, Rk in R.items():
        G = F[sym == k] + np.array(t)
        assert len(G) == len(Rk), k
        assert nn(G, Rk).max() < 0.5 and nn(Rk, G).max() < 0.5, k


def test_screen_with_emt(tmp_path):
    pytest.importorskip("mlip_learning")
    from qc_approximants.io import run_and_screen
    spec = dict(hyperlattice=dict(preset="icosahedral", centering="P", a_nd=7.0),
                decoration=dict(types={}, clusters=[dict(
                    name="t", centre=[h] * 6, od="qc", requires=RTH, species="Al",
                    shells=[dict(name="ico", offset=[1, 0, 0, 0, 0, 0], species="Au"),
                            dict(name="g", offset=[h, 0, h, 0, h, 0], species="Al", suborbits="enumerate")])]),
                orders=["1/1"], phason=dict(n_shifts=0, symmetric=0),
                constraints=dict(min_distance=dict(default=2.0)),
                screening=dict(calculator=dict(kind="emt"), relax=dict(steps=20, fmax=0.2)))
    recs = run_and_screen(load_spec(spec), tmp_path, verbose=False)
    acc = [r for r in recs if r["accepted"]]
    assert len(acc) >= 2 and len({r["variant"] for r in acc}) == len(acc)
    assert all(r["prescreen_ok"] for r in acc)                   # descriptors only: nothing dropped
    assert sorted(r["screen_rank"] for r in acc) == list(range(len(acc)))
    assert all(np.isfinite(r["e_above_hull"]) for r in acc)
    assert (tmp_path / "structures_relaxed").exists()
