"""Phason shifts that respect symmetry, and resolution of singular windows.

The phason shift γ never moves atoms (the phason strain makes physical
positions independent of γ); it only decides which hyperlattice points are
accepted. The shift space (the perpendicular torus R^k / Q Z^k) is therefore
cut by the window boundaries into *chambers*, and every shift inside one
chamber gives the same structure. A singular shift lies on a chamber wall.

Two consequences:

* A "small increment" away from a singular shift simply selects one of the
  neighbouring chambers. Its size does not matter (and is unrelated to the
  spglib ``symprec``); only its direction does. The structure keeps just the
  symmetries that fix that direction, so the direction is chosen among the
  window's symmetry axes (``desingularize``).
* The most symmetric non-singular structures usually sit at other symmetric
  points of the torus (e.g. Pa-3 at u = (½,½,½) for the icosahedral 2/1, I2₁3
  at u = (½,¼,¾) for the 1/1). ``symmetric_shifts`` finds them by scanning the
  rational grid {0, 1/m, …}^k and ranking by symmetry, which needs no group
  theory and works for any lattice, window and LLL basis of Q.
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .approximant import Approximant
from .generate import PerpTable, expected_count, generate, selection, window_margin
from .sites import SiteClass
from .window import SINGULAR_TOL, Window

SAFE_MARGIN = 1e-6        # relative margin regarded as safely inside a chamber


def symmetry_order(atoms, symprec: float = 1e-4) -> Tuple[int, Optional[str]]:
    """(point-group order, space group symbol) from spglib; (1, None) if unavailable."""
    try:
        import spglib
    except ImportError:
        return 1, None
    if sum(atoms.pbc) != 3 or not len(atoms):
        return 1, None
    cell = (np.array(atoms.cell), atoms.get_scaled_positions(), atoms.numbers)
    ds = spglib.get_symmetry_dataset(cell, symprec=symprec)
    if ds is None:
        return 1, None
    rots = {r.tobytes() for r in np.asarray(ds.rotations)}
    return len(rots), f"{ds.international} ({ds.number})"


def _directions(approx: Approximant, windows: Dict[str, Window], n_random: int, seed: int) -> np.ndarray:
    k = approx.Q.shape[0]
    # the symmetry axes of the largest OD (for dual decorations all ODs share the
    # tiling's symmetry, so one is enough and keeps the candidate list short)
    big = max(windows.values(), key=lambda w: w.volume)
    dirs = [big.symmetric_directions()]
    # short vectors of the perpendicular period lattice (symmetry directions of the torus)
    combos = np.array([c for c in itertools.product((-1, 0, 1), repeat=k) if any(c)], float)
    dirs.append(combos @ approx.Q.T)
    dirs.append(np.random.default_rng(seed).normal(size=(n_random, k)))
    d = np.vstack([x for x in dirs if len(x)])
    d = d / np.linalg.norm(d, axis=1)[:, None]
    return np.unique(np.round(d, 9), axis=0)


def desingularize(approx: Approximant, sites: Sequence[SiteClass], species: Dict[str, str],
                  windows: Dict[str, Window], u, symprec: float = 1e-4, n_random: int = 6,
                  seed: int = 0) -> Tuple[np.ndarray, dict]:
    """Move a singular shift u into the most symmetric neighbouring chamber.

    Candidate directions: the windows' vertices, facet normals and edge
    midpoints, the short vectors of the perpendicular period lattice, and a
    few random directions. For each, an infinitesimal step selects a chamber;
    the chambers are ranked by point-group order, then by how close the atom
    count is to the expected count. The returned shift lies halfway across the
    chosen chamber along that direction, so it is robustly non-singular.
    Returns (u_new, info); u is returned unchanged if it is not singular.
    """
    u = np.asarray(u, float)
    Q = approx.Q
    g0 = Q @ u
    m0, nb0 = window_margin(approx, sites, windows, g0)
    if m0 >= SINGULAR_TOL:
        return u, dict(desingularized=False, window_margin=m0)

    size = min(w.size for w in windows.values())
    n_exp = expected_count(approx, sites, windows)
    span = float(np.min(np.linalg.norm(Q, axis=0)))          # shortest period vector length
    # all margins / chamber keys below are for γ within span of g0: enumerate the grid once
    tab = PerpTable(approx, sites, windows, g0, 2.05 * span + 1e-3 * size)
    marg = lambda g: tab.margin(g) if tab.covers(g) else window_margin(approx, sites, windows, g)
    sel = lambda g: tab.selection(g) if tab.covers(g) else selection(approx, sites, windows, g)
    cache: Dict[tuple, Tuple[int, Optional[str], int]] = {}
    best = None
    for d in _directions(approx, windows, n_random, seed):
        for eps in (1e-5, 1e-4):
            g = g0 + eps * size * d
            if marg(g)[0] > 10 * SINGULAR_TOL:
                break
        else:
            continue                      # direction runs along a chamber wall
        key = sel(g)
        if key not in cache:
            atoms, _ = generate(approx, sites, species, windows, shift=np.linalg.solve(Q, g),
                                diagnose_singular=False)
            order, sg = symmetry_order(atoms, symprec)
            cache[key] = (order, sg, len(atoms))
        order, sg, n = cache[key]
        rank = (-order, abs(n - n_exp))
        if best is None or rank < best[0]:
            best = (rank, d, eps, key, sg, n, order)
    if best is None:
        return u, dict(desingularized=False, window_margin=m0, note="no non-singular direction found")

    _, d, eps, key, sg, n, order = best
    # walk along d while staying in the same chamber, then take the midpoint
    lo, hi = eps * size, eps * size
    while hi < span and sel(g0 + 2 * hi * d) == key:
        hi *= 2
    hi = min(2 * hi, span)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if sel(g0 + mid * d) == key:
            lo = mid
        else:
            hi = mid
    t = 0.5 * lo
    g = g0 + t * d
    m1, _ = marg(g)
    if sel(g) != key or m1 < 10 * SINGULAR_TOL:
        t, g = eps * size, g0 + eps * size * d                 # fall back to the small step
        m1, _ = marg(g)
    u_new = np.linalg.solve(Q, g)
    return u_new, dict(desingularized=True, shift_requested=u.tolist(), direction=d.tolist(),
                       step=float(t), n_boundary_before=nb0, window_margin=m1,
                       spacegroup=sg, point_group_order=order)


def symmetric_shifts(approx: Approximant, sites: Sequence[SiteClass], species: Dict[str, str],
                     windows: Dict[str, Window], denominator: int = 4, symprec: float = 1e-4,
                     dedupe: bool = True) -> List[dict]:
    """Non-singular shifts on the grid {0, 1/m, …, (m-1)/m}^k, most symmetric first.

    Returns dicts {u, spacegroup, point_group_order, n_atoms, window_margin},
    one per distinct structure (StructureMatcher, when ``dedupe``), sorted by
    point-group order and then by margin.
    """
    from .checks import group_duplicates
    k = approx.Q.shape[0]
    found, structs = [], []
    Q = approx.Q
    tab = PerpTable(approx, sites, windows, Q @ np.full(k, 0.5),
                    0.5 * float(np.sum(np.linalg.norm(Q, axis=0))) * 1.01)
    for u in itertools.product(np.arange(denominator) / denominator, repeat=k):
        u = np.array(u, float)
        m, _ = tab.margin(Q @ u)
        if m < SAFE_MARGIN:
            continue
        atoms, _ = generate(approx, sites, species, windows, shift=u, diagnose_singular=False)
        if not len(atoms):
            continue
        order, sg = symmetry_order(atoms, symprec)
        found.append(dict(u=u, spacegroup=sg, point_group_order=order, n_atoms=len(atoms), window_margin=m))
        structs.append(atoms)
    if dedupe and found:
        reps = group_duplicates(structs)
        found = [f for i, f in enumerate(found) if reps[i] == i]
    found.sort(key=lambda f: (-f["point_group_order"], -f["window_margin"]))
    return found
