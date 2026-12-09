"""Generate one approximant structure (one window set, one phason shift)."""
from __future__ import annotations

import itertools
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.build import make_supercell

from .approximant import Approximant
from .sites import SiteClass
from .window import SINGULAR_TOL, Window

PAD = 15.0   # Å, vacuum length for the unused axes of 1D/2D tilings


def expected_count(approx: Approximant, sites: Sequence[SiteClass], windows: Dict[str, Window]) -> float:
    """Expected atoms per primitive cell: Σ_s n_translations · vol(W_s) / |det Q|."""
    ntr = len(approx.lattice.translations())
    detQ = abs(np.linalg.det(approx.Q))
    return sum(ntr * windows[s.name].volume for s in sites) / detQ


def _grid_points(approx: Approximant, site_pos: np.ndarray, window: Window, gamma: np.ndarray,
                 pad: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Integer b (rows) whose perp image can lie in the window's bounding box (+ pad), and that image."""
    Q = approx.Q
    y0 = approx.perp_map @ site_pos - gamma
    Qinv = np.linalg.inv(Q)
    lo, hi = window.bounding_box()
    corners = np.array(list(itertools.product(*zip(lo - pad, hi + pad))))   # 2^(n-d) corners
    bc = (corners - y0) @ Qinv.T
    bmin = np.floor(bc.min(0)).astype(int) - 1
    bmax = np.ceil(bc.max(0)).astype(int) + 1
    axes = [np.arange(a, b + 1) for a, b in zip(bmin, bmax)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))
    return grid, grid @ Q.T + y0


def accepted_points(approx: Approximant, site_pos: np.ndarray, window: Window,
                    gamma: np.ndarray) -> np.ndarray:
    """Integer b (rows) with perp'(M b + s) − γ ∈ W, i.e. one point per primitive cell each."""
    grid, y = _grid_points(approx, site_pos, window, gamma)
    return grid[window.contains(y)]


def window_margin(approx: Approximant, sites: Sequence[SiteClass], windows: Dict[str, Window],
                  gamma: np.ndarray) -> Tuple[float, int]:
    """(margin, n_boundary) for the phason shift γ.

    margin: smallest distance of any hyperlattice point (all site classes and
    centring translations) to its window boundary, relative to that window's
    size. n_boundary: number of points per primitive cell closer than
    SINGULAR_TOL; the window is singular when it is > 0.
    """
    margin, n_bd = np.inf, 0
    for s in sites:
        w = windows[s.name]
        for t in approx.lattice.translations():
            _, y = _grid_points(approx, s.position + t, w, gamma, pad=0.05 * w.size)
            rel = np.abs(w.signed_distance(y)) / w.size
            if len(rel):
                margin = min(margin, float(rel.min()))
                n_bd += int(np.sum(rel < SINGULAR_TOL))
    return margin, n_bd


def boundary_points(approx: Approximant, sites: Sequence[SiteClass], windows: Dict[str, Window],
                    gamma: np.ndarray) -> int:
    """Number of hyperlattice points per primitive cell on a window boundary."""
    return window_margin(approx, sites, windows, gamma)[1]


def selection(approx: Approximant, sites: Sequence[SiteClass], windows: Dict[str, Window],
              gamma: np.ndarray) -> tuple:
    """Hashable record of which points are accepted (identifies the phason chamber)."""
    out = []
    for s in sites:
        for t in approx.lattice.translations():
            b = accepted_points(approx, s.position + t, windows[s.name], gamma)
            out.append(tuple(sorted(map(tuple, b.tolist()))))
    return tuple(out)


def generate(approx: Approximant, sites: Sequence[SiteClass], species: Dict[str, str],
             windows: Dict[str, Window], shift: Optional[np.ndarray] = None,
             cell: str = "primitive", diagnose_singular: bool = True,
             merge_coincident: bool = True) -> Tuple[Atoms, dict]:
    """Build the approximant.

    shift: phason shift as fractional coordinates u of the perpendicular period
    lattice (γ = Q u). Shifts that differ by an integer vector give the same
    structure up to a rigid translation (by par(M) times that vector).
    cell: "primitive" (saturated period lattice) or "conventional" (the
    requested L vectors, ``approx.index`` times larger).
    diagnose_singular: also report ``window_margin`` (smallest relative
    distance of a hyperlattice point to a window boundary) and the number of
    points on a boundary. A singular window makes the structure depend on the
    boundary rule (``Window.boundary``); the "generic" rule may lower the
    symmetry. ``phason.desingularize`` resolves it.
    """
    lat = approx.lattice
    n, d = lat.n, lat.d
    u = np.zeros(n - d) if shift is None else np.asarray(shift, float)
    gamma = approx.Q @ u

    prim = approx.primitive_cell                    # (d, d) rows
    prim_inv = np.linalg.inv(prim.T)
    syms, frac, labels, ndc = [], [], [], []
    for s in sites:
        for t in lat.translations():
            pos = s.position + t
            b = accepted_points(approx, pos, windows[s.name], gamma)
            if not len(b):
                continue
            nd = b @ approx.M.T + pos                 # n-D fractional coords (one rep per cell)
            r = nd @ approx.par_map.T                 # physical positions (Å)
            f = (r @ prim_inv.T) % 1.0
            frac.append(f)
            ndc.append(nd)
            syms += [species[s.name]] * len(b)
            labels += [s.name] * len(b)

    if frac:
        frac = np.vstack(frac)
        ndc = np.vstack(ndc)
    else:
        frac = np.zeros((0, d))
        ndc = np.zeros((0, n))
    # merge coincident atoms from different classes (e.g. a cluster-shell atom on a
    # tile vertex); the first class in ``sites`` wins
    n_merged = 0
    if merge_coincident and len(frac):
        key = np.round(frac, 6) % 1.0
        key[np.isclose(key, 1.0, atol=1e-6)] = 0.0
        _, first = np.unique(np.round(key, 6), axis=0, return_index=True)
        keep = np.sort(first)
        n_merged = len(frac) - len(keep)
        frac, ndc = frac[keep], ndc[keep]
        syms = [syms[i] for i in keep]
        labels = [labels[i] for i in keep]

    cell3 = np.eye(3) * PAD
    cell3[:d, :d] = prim
    f3 = np.zeros((len(frac), 3))
    f3[:, :d] = frac
    if d < 3:
        f3[:, d:] = 0.5
    atoms = Atoms(symbols=syms, scaled_positions=f3, cell=cell3, pbc=[True] * d + [False] * (3 - d))
    atoms.wrap()
    atoms.new_array("site_class", np.array(labels, dtype="<U48"))
    atoms.new_array("nd_coords", ndc.astype(float))

    if cell == "conventional" and approx.index > 1:
        P = np.eye(3, dtype=int)
        P[:d, :d] = approx.H.T
        atoms = make_supercell(atoms, P)
    elif cell not in ("primitive", "conventional"):
        raise ValueError(f"cell must be 'primitive' or 'conventional', got {cell!r}")

    margin, n_boundary = window_margin(approx, sites, windows, gamma) if diagnose_singular else (None, None)
    vol = abs(np.linalg.det(atoms.cell[:d, :d]))
    info = dict(
        n_boundary_points=n_boundary, singular=None if n_boundary is None else bool(n_boundary),
        window_margin=margin, n_merged=n_merged,
        order=approx.label, cell=cell, n_atoms=len(atoms), shift_u=u.tolist(), gamma=gamma.tolist(),
        expected_atoms_primitive=expected_count(approx, sites, windows),
        density=len(atoms) / vol if vol else 0.0, cell_index=approx.index,
        strain_norm=approx.strain_norm,
    )
    return atoms, info
