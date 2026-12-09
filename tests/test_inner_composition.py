"""Inner tetrahedron (symmetry-breaking cluster centre) and composition axes."""
from collections import Counter

import numpy as np
import pytest

from qc_approximants.benchmark import DATA, TSAI_RULES, build_variant, inner_recall, tsai_spec
from qc_approximants.io import load_spec, run

needs_data = pytest.mark.skipif(not (DATA / "YbCd6.cif").exists(), reason="benchmark data not present")


def _rules_spec(a_nd=7.997, **inner):
    spec = tsai_spec(a_nd, links=TSAI_RULES["links"], yields=TSAI_RULES["yields"],
                     min_separation=float(round(1.8 * a_nd / np.sqrt(2), 4)), inner=None)
    if inner:
        spec["decoration"]["clusters"][0]["inner"] = dict(kind="tetrahedron", species="Cd", **inner)
    return spec


def test_inner_options_are_a_variant_axis():
    S = load_spec(_rules_spec(radius=[1.7, 1.8], n_random=2))
    labels = [v[0] for v in S.variants]
    assert sum("tet:none" in l for l in labels) == 1
    assert sum(":d" in l for l in labels) == 20                  # 10 dodecahedral × 2 radii
    assert sum(":r" in l for l in labels) == 2 * 2 * 2           # seeds × patterns × radii


def test_tetrahedron_completes_ybcd6_composition():
    S = load_spec(_rules_spec(radius=1.75, n_random=1, orientations=["random"], include_empty=False))
    at, info = build_variant(S, S.variants[0][2], "1/1")
    c = Counter(at.get_chemical_symbols())
    assert info["n_inner"] == 8 and c == {"Yb": 24, "Cd": 144}     # YbCd6 with 2 Cd4 tetrahedra
    inner = np.char.startswith(np.asarray(at.arrays["site_class"]), "tsai.inner")
    d = at.get_all_distances(mic=True)[np.ix_(inner, inner)]
    e = np.sort(d[d > 0])[:12]
    assert np.allclose(e, 1.75 * np.sqrt(8 / 3), atol=1e-6)        # regular tetrahedron, edge 2.86 Å


@needs_data
def test_inner_recall_ybcd6():
    r = inner_recall("YbCd6", n_random=16)
    assert r["best"] < 0.8 and r["n_centres"] == 2


def test_species_by_suborbit_and_substitution(tmp_path):
    spec = dict(hyperlattice=dict(preset="icosahedral", centering="P", a_nd=7.0),
                decoration=dict(types={}, clusters=[dict(
                    name="t", centre=[0.5] * 6, od="qc", requires=[[-0.5] * 5 + [0.5], [-0.5] * 6], species="Al",
                    shells=[dict(name="ico", offset=[1, 0, 0, 0, 0, 0], species=["Au", "Al"]),
                            dict(name="g", offset=[0.5, 0, 0.5, 0, 0.5, 0], species=["Al", "Au"],
                                 species_by_suborbit=True)])]),
                orders=["1/1"], phason=dict(n_shifts=0, symmetric=0),
                substitution=[dict(**{"from": "Al", "to": "Au"}, fraction=[0.25], n_random=2, seed=3)],
                constraints={"hard": {"min_distance": 1.6}})
    S = load_spec(spec)
    gnames = [g.name for g in S.groups]
    assert "t.g#0" in gnames and "t.g#1" in gnames                 # 20 → 12 + 8: species per sub-orbit
    recs = run(S, tmp_path, verbose=False)
    acc = [r for r in recs if r["accepted"]]
    assert {r.get("substitution") for r in acc} >= {None, "Al->Au@0.25"}
    assert len({tuple(sorted(r["species"].items())) for r in acc}) >= 4
    subs = [r for r in recs if r.get("substitution")]
    assert all(r["n_substituted"] > 0 for r in subs)
    assert len({r["series_id"] for r in subs} & {r["series_id"] for r in recs if not r.get("substitution")}) == 0
