"""Recall-first machinery: series bookkeeping, stratified variant sampling, impossible-variant pruning,
diversity selection."""
import json

import numpy as np

from qc_approximants.benchmark import tsai_spec
from qc_approximants.io import load_spec, run

H = 0.5
RTH = [[-H] * 5 + [H], [-H] * 6]


def _cluster_spec(**cl):
    base = dict(name="t", centre=[H] * 6, od="qc", requires=RTH, species="Al",
                shells=[dict(name="ico", offset=[1, 0, 0, 0, 0, 0], species="Au"),
                        dict(name="g", offset=[H, 0, H, 0, H, 0], species="Al", suborbits="enumerate")])
    base.update(cl)
    return dict(hyperlattice=dict(preset="icosahedral", centering="P", a_nd=7.0),
                decoration=dict(types={}, clusters=[base]), orders=["1/1", "2/1"],
                phason=dict(n_shifts=0, symmetric=0), constraints={"hard": {"min_distance": 1.6}})


def test_series_link_orders(tmp_path):
    run(load_spec(_cluster_spec()), tmp_path, verbose=False)
    series = json.load(open(tmp_path / "series.json"))
    cands = json.load(open(tmp_path / "candidates.json"))["candidates"]
    assert series and all(c["series_id"] in series for c in cands)
    multi = [s for s in series.values() if len(s["members"]) == 2]       # same hypothesis in 1/1 and 2/1
    assert multi
    assert all("phason_strain" in c for c in cands)


def test_min_separation_list_is_a_variant_axis():
    S = load_spec(_cluster_spec(min_separation=[None, 8.9]))
    labels = [v[0] for v in S.variants]
    assert any("uncut" in l for l in labels) and any("cut8.9" in l for l in labels)


def test_stratified_sampling_covers_every_option():
    spec = tsai_spec(8.045, links={"M1": "enumerate", "rth3": "enumerate"},
                     variant_sampling=dict(max=12, method="stratified", seed=1, min_per_option=1))
    S = load_spec(spec)
    labels = [v[0] for v in S.variants] + [v["variant"] for v in S.impossible_variants]
    for tag in ("M1|c+1", "M1|c-1", "M1|b+", "rth3|c-", "uncut", "cut10"):
        assert any(tag in l for l in labels), tag


def test_overlapping_full_orbit_is_impossible():
    """Full unconditioned M1 + ido2 orbits overlap inside one cluster (0.58 Å): a hard impossibility,
    so load_spec refuses instead of generating structures that the hard filter would reject anyway."""
    import pytest
    with pytest.raises(ValueError, match="overlapping shell atoms"):
        load_spec(tsai_spec(8.045, links=None, yields=None, min_separation=None))


def test_parallel_matches_serial(tmp_path):
    """Variants in worker processes give the same candidates as serially; output is written per
    variant and the partial index is removed at the end."""
    spec = _cluster_spec(min_separation=[None, 8.9])
    a = run(load_spec(spec), tmp_path / "serial", verbose=False, n_jobs=1)
    b = run(load_spec(spec), tmp_path / "par", verbose=False, n_jobs=2)
    key = lambda recs: sorted((r["id"], r.get("formula"), r["accepted"]) for r in recs)
    assert key(a) == key(b)
    assert not (tmp_path / "par" / "candidates.partial.jsonl").exists()
    files = {p.name for p in (tmp_path / "par" / "structures").glob("*.extxyz")}
    assert files == {f"{r['id']}.extxyz" for r in b if r["accepted"]}      # duplicates' files removed
