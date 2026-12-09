"""Spec-driven runs: sampling, prefilter, constraints, dedupe, output."""
import json

import numpy as np
from ase.io import read

from qc_approximants import load_spec, run

SPEC = {
    "hyperlattice": {"preset": "icosahedral", "centering": "P", "a_nd": 5.7},
    "sites": [
        {"name": "v", "position": [0, 0, 0, 0, 0, 0], "species": ["Yb", "Ca"]},
        {"name": "bc", "position": [0.5] * 6, "species": "Cd"},
    ],
    "windows": {"shape": "canonical", "scale": {"v": [0.6, 1.1], "bc": [0.7, 1.3]}},
    "orders": ["1/1", "2/1"],
    "phason": {"n_shifts": 2, "mode": "random", "seed": 0},
    "constraints": {"density": [0.005, 0.08], "min_distance": {"default": 1.8}, "max_atoms": 400},
    "sampling": {"method": "lhs", "n": 4, "seed": 3},
}


def test_dry_run_prefilter_counts():
    recs = run(load_spec(SPEC), dry_run=True, verbose=False)
    assert recs and all("expected_atoms" in r for r in recs)
    assert all(r["expected_atoms"] <= 1.05 * 400 for r in recs)


def test_run_writes_and_is_reproducible(tmp_path):
    r1 = run(load_spec(SPEC), tmp_path / "a", verbose=False)
    r2 = run(load_spec(SPEC), tmp_path / "b", verbose=False)
    assert [(r["id"], r.get("formula"), r["accepted"]) for r in r1] == \
           [(r["id"], r.get("formula"), r["accepted"]) for r in r2]
    idx = json.load(open(tmp_path / "a" / "candidates.json"))
    acc = [c for c in idx["candidates"] if c["accepted"]]
    assert idx["n_accepted"] == len(acc)
    for c in acc:
        at = read(c["path"])
        assert len(at) == c["n_atoms"]
        assert "site_class" in at.arrays and "nd_coords" in at.arrays
        assert c["min_distances"]["all"] >= 1.5 - 1e-9          # hard overlap limit
        if c["min_distances"]["all"] < 1.8:                     # soft limit → flag, still accepted
            assert any("1.8" in f for f in c["flags"])
    # every rejected structure has a reason
    assert all(c["reasons"] for c in idx["candidates"] if not c["accepted"])


def test_density_prefilter_matches_generated():
    spec = dict(SPEC, orders=["2/1"], phason={"n_shifts": 0},
                constraints={"max_atoms": 2000}, sampling={"method": "lhs", "n": 3, "seed": 1})
    for r in run(load_spec(spec), dry_run=False, verbose=False):
        assert abs(r["density"] - r["qc_density"]) / r["qc_density"] < 0.15


def test_hard_min_distance_rejects_soft_only_flags():
    recs = run(load_spec(dict(SPEC, constraints={"hard": {"min_distance": 10.0}})), verbose=False)
    assert recs and not any(r["accepted"] for r in recs)
    recs = run(load_spec(dict(SPEC, constraints={"min_distance": {"default": 10.0}})), verbose=False)
    acc = [r for r in recs if r["accepted"]]
    assert acc and all(r["flags"] for r in acc)          # recall first: soft limits never reject


def test_period_shift_is_duplicate():
    from qc_approximants.io import build_approximant
    from qc_approximants import generate, make_window
    from qc_approximants.checks import group_duplicates
    spec = load_spec(SPEC)
    ap = build_approximant(spec, "2/1")
    W = {s.name: make_window("canonical", ap.perp_map, 0.9) for s in spec.sites}
    sp = {"v": "Yb", "bc": "Cd"}
    a, _ = generate(ap, spec.sites, sp, W, shift=[0.2, 0.4, 0.6])
    b, _ = generate(ap, spec.sites, sp, W, shift=[1.2, -0.6, 0.6])
    c, _ = generate(ap, spec.sites, sp, W, shift=[0.0, 0.0, 0.0])
    reps = group_duplicates([a, b, c])
    assert reps[1] == 0
