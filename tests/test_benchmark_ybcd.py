"""Tsai-type benchmark: CIF-free generation vs published structures (CIFs are only read for scoring)."""
import numpy as np
import pytest

from qc_approximants.benchmark import (DATA, a_nd_from_cubic, qc_limit_centres, tsai_spec,
                                       validate_reference)
from qc_approximants.decoration import separation_cut
from qc_approximants.io import load_spec
from qc_approximants.validate import compare_to_reference, load_reference

H = 0.5
needs_data = pytest.mark.skipif(not (DATA / "YbCd6.cif").exists(), reason="benchmark data not present")


def test_a_nd_from_cubic_cells():
    assert a_nd_from_cubic(15.567, "1/1") == pytest.approx(7.997, abs=2e-3)
    assert a_nd_from_cubic(25.3395, "2/1") == pytest.approx(8.045, abs=2e-3)   # = √2 × a_R(Takakura 2007)


def test_separation_cut_removes_fivefold_links():
    P = load_spec(tsai_spec(8.045, glue=False)).lattice
    S_cut = load_spec(tsai_spec(8.045, glue=False, min_separation=10.2))
    S_unc = load_spec(tsai_spec(8.045, glue=False, min_separation=None))
    Pq = S_cut.lattice.E_perp @ S_cut.lattice.basis
    Pp = S_cut.lattice.E_par @ S_cut.lattice.basis
    W = [g for g in S_cut.groups if g.kind == "cluster_centre"][0].info["centre_od"](Pq, 1.0)
    W0 = [g for g in S_unc.groups if g.kind == "cluster_centre"][0].info["centre_od"](Pq, 1.0)
    assert W.volume < W0.volume
    assert separation_cut(W0, Pq, Pp, 10.2).info_cut == [pytest.approx(8.045 / np.sqrt(2), abs=1e-3)]


def test_recall_spec_enumerates_cut_and_uncut():
    S = load_spec(tsai_spec(8.045))
    labels = [v[0] for v in S.variants]
    assert any("uncut" in l for l in labels) and any("cut10" in l for l in labels)
    assert len(S.variants) > 10


@needs_data
def test_g1_ybcd6_exact_with_tsai_rules():
    rep = validate_reference("YbCd6")
    assert rep["n_matched"] == rep["n_ordered"] == 160
    assert rep["n_extra"] == 0 and rep["n_duplicates"] == 0
    assert rep["info"]["n_clusters"]["tsai"] == 2


@needs_data
@pytest.mark.slow
def test_g2_ca13cd76_exact_with_tsai_rules():
    """The same rules reproduce the 2/1 (8 clusters, Pa-3 shift chosen without data, AR Ca pairs, glue)."""
    rep = validate_reference("Ca13Cd76")
    assert rep["info"]["n_clusters"]["tsai"] == 8
    assert rep["n_matched"] == rep["n_ordered"] == 680
    assert rep["n_extra"] == 0 and rep["n_duplicates"] == 0
    assert rep["min_distance"] > 2.5


@needs_data
@pytest.mark.slow
def test_recall_ybcd6_in_enumerated_set():
    """Recall: among enumerated link conditions (cut and uncut centre OD) one candidate is exact."""
    links = {"M1": [None, {"type": "c", "when": "present", "axis": 1}, {"type": "c", "when": "absent", "axis": 1}],
             "rth3": [None, {"type": "c", "when": "absent"}]}
    rep = validate_reference("YbCd6", variants="all", links=links)
    assert rep["mismatch"] == 0
    assert rep["n_candidates"] >= 4


@needs_data
def test_qc_limit_cluster_centres_match_dycd():
    r = qc_limit_centres("DyCd", order="5/3")
    ref, gen = r["reference"], r["generated"]
    assert gen["density"] == pytest.approx(ref["density"], rel=0.1)
    assert set(gen["linkages"]) == {13.3, 15.4}            # only c- and b-linkages, as in i-DyCd
    uncut = qc_limit_centres("DyCd", order="5/3", min_separation=0.0)["generated"]
    assert 5.6 in uncut["linkages"]                         # the uncut RT/τ² OD gives a-linkages
