"""Physics-based upper bound on the acceptance cutoff (window scale) from the hyperlattice alone.

The acceptance test of cut-and-project is "the perpendicular coordinate lies in
the occupation domain"; the window *scale* multiplies every directional cutoff
of an OD about its centre. Larger cutoffs accept more points, and at some
scale two accepted points come physically too close.

Two points of classes i and j, at n-D positions p_i + n and p_j + m, coexist
iff some y lies in W_i and y + q lies in W_j, with q = perp(p_j − p_i + v),
v = m − n; their physical distance is |par(p_j − p_i + v)|. With
W(s) = c + s (W(1) − c), "W_i(s_i) ∩ (W_j(s_j) − q) ≠ ∅" is linear in
(y, s), so the smallest scale at which a pair closer than d_hard appears is
one linear programme per (i, j, v):

    minimise s  s.t.  A_i (y − c_i) ≤ s h_i,   A_j (y + q − c_j) ≤ s_j h_j

(s_j = s when j has the same scale key, else its fixed value). The bound of a
scale key is the minimum over all such candidates. Above it, atoms overlap
physically somewhere in the quasicrystal; below it every structure is at
least physically possible. It is evaluated with the unstrained (QC) perp map;
approximants are covered by the per-structure hard distance check.
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence

import numpy as np

from .window import PolytopeWindow


def _halfspaces_about_centre(W: PolytopeWindow):
    """A, h with W(s) = {y : A (y − c) ≤ s h}."""
    H = W.halfspaces()
    A, b = H[:, :-1], H[:, -1]
    h = -(A @ W.center + b)
    return A, h


def _short_vectors(n: int, max_coeff: int) -> np.ndarray:
    return np.array(list(itertools.product(range(-max_coeff, max_coeff + 1), repeat=n)), float)


def touch_scale(Wi: PolytopeWindow, Wj: PolytopeWindow, q: np.ndarray, joint: bool, s_other: float = 1.0,
                s_cap: float = 4.0) -> float:
    """Smallest scale s of W_i (and of W_j if ``joint``) with W_i(s) ∩ (W_j(s_j) − q) ≠ ∅; inf if > s_cap."""
    from scipy.optimize import linprog
    Ai, hi = _halfspaces_about_centre(Wi)
    Aj, hj = _halfspaces_about_centre(Wj)
    d = Ai.shape[1]
    # variables x = (y, s); constraints Ai y − s hi ≤ Ai ci ; Aj y − s hj ≤ Aj (cj − q)   (joint)
    A1 = np.c_[Ai, -hi]
    b1 = Ai @ Wi.center
    if joint:
        A2 = np.c_[Aj, -hj]
        b2 = Aj @ (Wj.center - q)
    else:
        A2 = np.c_[Aj, np.zeros(len(Aj))]
        b2 = Aj @ (Wj.center - q) + s_other * hj
    res = linprog(np.r_[np.zeros(d), 1.0], A_ub=np.vstack([A1, A2]), b_ub=np.r_[b1, b2],
                  bounds=[(None, None)] * d + [(0, s_cap)], method="highs")
    return float(res.x[-1]) if res.success else float("inf")


def scale_bounds(lattice, groups, d_hard=1.5, fixed: Optional[Dict[str, float]] = None, max_coeff: int = 2,
                 s_cap: float = 4.0, keys: Optional[Sequence[str]] = None,
                 skip_cleared: bool = True) -> Dict[str, dict]:
    """Upper bound of the window scale per scale key: {key: {s_max, limiting: (class_i, class_j, |par|)}}.

    groups: the SiteGroups of a spec (ghost cluster centres and groups that are
    never occupied are ignored). d_hard: hard overlap distance (Å), a float or
    {'default': x, 'A-B': y}. fixed: scales of the other keys (default 1).
    skip_cleared: with a cluster ``clear_radius``, pairs between cluster and
    tiling classes are skipped (tiling atoms inside clusters are removed
    afterwards; the per-structure hard distance check still applies).
    Only one class per group is used on one side of each pair (the classes of
    a group are copies under the point group).
    """
    from .decoration import GHOST
    P = lattice.E_perp @ lattice.basis
    Pp = lattice.E_par @ lattice.basis
    fixed = dict(fixed or {})
    dmap = d_hard if isinstance(d_hard, dict) else {"default": float(d_hard)}
    norm = {("-".join(sorted(k.split("-"))) if "-" in k else k): float(v) for k, v in dmap.items()}

    cls = []          # (name, key, position, W at scale 1, species options)
    first, kind = [], []
    clearing = any(g.kind == "cluster_centre" and g.info.get("clear_radius", 0) > 0 for g in groups)
    for g in groups:
        sp = [s for s in g.species if s is not None]
        if g.kind == "cluster_centre" or not sp or all(s == GHOST for s in sp):
            continue
        built = g.build(P, 1.0)
        start = len(cls)
        for c in g.classes:
            W = built.get(c.name)
            if W is not None and isinstance(W, PolytopeWindow):
                cls.append((c.name, g.scale_key, c.position, W, sp))
                kind.append("cluster" if g.kind.startswith("cluster") else "tiling")
        if len(cls) > start:
            first.append(start)       # the classes of a group are symmetry copies: one representative suffices
    if not cls:
        return {}
    V = _short_vectors(lattice.n, max_coeff)
    Vpar, Vperp = V @ Pp.T, V @ P.T
    rad = np.array([np.max(np.linalg.norm(W.vertices - W.center, axis=1)) for _, _, _, W, _ in cls])
    cen = np.array([W.center for _, _, _, W, _ in cls])
    want = set(keys) if keys is not None else {k for _, k, _, _, _ in cls}
    out = {k: dict(s_max=float("inf"), limiting=None) for k in want}

    def dlim(si, sj):
        best = np.inf
        for a in si:
            for b in sj:
                pair = "-".join(sorted((a, b)))
                best = min(best, norm.get(pair, norm.get("default", 0.0)))
        return best

    for i, j in itertools.product(first, range(len(cls))):
        ni, ki, pi, Wi, si = cls[i]
        nj, kj, pj, Wj, sj = cls[j]
        if ki not in want and kj not in want:
            continue
        if clearing and skip_cleared and kind[i] != kind[j]:
            continue                  # tiling atoms inside clusters are removed by clear_radius
        d = dlim(si, sj)
        dp = pj - pi
        par = Pp @ dp + Vpar
        perp = P @ dp + Vperp
        r = np.linalg.norm(par, axis=1)
        if kind[i] == "cluster" and kind[j] == "cluster" and ki == kj:
            r = np.where(np.all(V == 0, axis=1), np.inf, r)   # same cluster: scale-independent, see shell_overlap
        # coexistence needs |q + c_j − c_i| ≤ s_cap (r_i + r_j)
        reach = np.linalg.norm(perp + cen[j] - cen[i], axis=1)
        m = (r > 1e-6) & (r < d) & (reach < s_cap * (rad[i] + rad[j]))
        if not m.any():
            continue
        for q, rr in zip(perp[m], r[m]):
            for key, joint, s_other in ((ki, ki == kj, float(fixed.get(kj, 1.0))),
                                        (kj, ki == kj, float(fixed.get(ki, 1.0)))):
                if key not in want:
                    continue
                if key == ki:
                    s = touch_scale(Wi, Wj, q, joint, s_other, s_cap)
                else:
                    s = touch_scale(Wj, Wi, -q, joint, s_other, s_cap)
                if s < out[key]["s_max"]:
                    out[key] = dict(s_max=s, limiting=(ni, nj, round(float(rr), 3)))
                if ki == kj:
                    break
    return out


def shell_overlap(lattice, cluster_spec_groups, d_hard: float = 1.5):
    """Shortest distance between two shell atoms of the *same* cluster (Å) and the pair.

    Atoms of one cluster always coexist (their ODs are translates of the same
    centre OD), so a distance below the hard limit makes the decoration
    variant physically impossible at every scale.
    """
    Pp = lattice.E_par @ lattice.basis
    pts, names = [], []
    for g in cluster_spec_groups:
        if g.kind != "cluster_shell" or all(s is None for s in g.species) or g.info.get("link") is not None:
            continue                       # link-conditioned shells are partial: checked per structure
        for c in g.classes:
            pts.append(Pp @ c.position)
            names.append(c.name)
    if len(pts) < 2:
        return float("inf"), None
    X = np.array(pts)
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(D, np.inf)
    D[D < 1e-6] = np.inf                  # coincident sites are merged, not overlaps
    i, j = np.unravel_index(np.argmin(D), D.shape)
    return float(D[i, j]), (names[i], names[j])
