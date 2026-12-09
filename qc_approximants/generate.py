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


class PerpTable:
    """Perpendicular coordinates of every candidate hyperlattice point, enumerated once.

    For shifts γ within ``radius`` of ``gamma_ref``, window margins and chamber keys follow
    from the stored table instead of re-enumerating the grid of every site class per γ
    (``phason.desingularize`` and ``phason.symmetric_shifts`` query many γ). A KD-tree over
    the points relative to their window centres restricts each query to points within
    reach of their window (circumradius + 5 % of its size), so the cost per query scales
    with the number of accepted points, not with the table size. Margins are exact up to
    that 5 % reach (larger margins are only reported as larger), which is all the callers
    need (they compare against SINGULAR_TOL-scale thresholds).
    """

    REACH = 0.05

    def __init__(self, approx: Approximant, sites: Sequence[SiteClass], windows: Dict[str, Window],
                 gamma_ref, radius: float):
        from scipy.spatial import cKDTree
        self.gamma_ref = np.asarray(gamma_ref, float)
        self.radius = float(radius)
        Ys, cidx, self.windows = [], [], []
        for s in sites:
            w = windows[s.name]
            for t in approx.lattice.translations():
                _, y = _grid_points(approx, s.position + t, w, self.gamma_ref,
                                    pad=self.radius + self.REACH * w.size)
                Ys.append(y + self.gamma_ref)                   # γ-independent perp coordinates
                cidx.append(np.full(len(y), len(self.windows)))
                self.windows.append(w)
        dim = approx.Q.shape[0]
        self.Y = np.vstack(Ys) if Ys else np.zeros((0, dim))
        self.cidx = np.concatenate(cidx).astype(int) if cidx else np.zeros(0, int)
        lo_hi = [w.bounding_box() for w in self.windows]
        mid = np.array([(b[0] + b[1]) / 2 for b in lo_hi]) if lo_hi else np.zeros((0, dim))
        self.reach = np.array([np.linalg.norm(b[1] - b[0]) / 2 + self.REACH * w.size
                               for b, w in zip(lo_hi, self.windows)]) if lo_hi else np.zeros(0)
        self.sizes = np.array([w.size for w in self.windows])
        self._Z = self.Y - mid[self.cidx] if len(self.Y) else self.Y
        self._tree = cKDTree(self._Z) if len(self._Z) else None
        self._rmax = float(self.reach.max()) if len(self.reach) else 0.0
        # stacked half-spaces (a·y + b ≤ 0 inside) of the polytope windows, padded with b = -inf
        from .window import PolytopeWindow
        self._poly = np.array([isinstance(w, PolytopeWindow) for w in self.windows], bool)
        H = [w.halfspaces() if isinstance(w, PolytopeWindow) else np.zeros((0, dim + 1)) for w in self.windows]
        kmax = max([len(h) for h in H] + [1])
        self._A = np.zeros((len(H), kmax, dim))
        self._B = np.full((len(H), kmax), -np.inf)
        for i, h in enumerate(H):
            self._A[i, :len(h)] = h[:, :-1]
            self._B[i, :len(h)] = h[:, -1]

    def covers(self, gamma) -> bool:
        return float(np.linalg.norm(np.asarray(gamma, float) - self.gamma_ref)) <= self.radius

    def _near(self, gamma):
        """Indices of points within reach of their window, and their signed distances."""
        g = np.asarray(gamma, float)
        if self._tree is None:
            return np.zeros(0, int), np.zeros(0)
        idx = np.asarray(self._tree.query_ball_point(g, self._rmax, return_sorted=False), int)
        if not len(idx):
            return idx, np.zeros(0)
        c = self.cidx[idx]
        keep = np.einsum("ij,ij->i", self._Z[idx] - g, self._Z[idx] - g) <= self.reach[c] ** 2
        idx, c = idx[keep], c[keep]
        y = self.Y[idx] - g
        sd = np.empty(len(idx))
        pm = self._poly[c]
        if pm.any():
            cc = c[pm]
            sd[pm] = np.max(np.einsum("nkd,nd->nk", self._A[cc], y[pm]) + self._B[cc], axis=1)
        for k in np.unique(c[~pm]):                       # non-polytope windows (spheres)
            m = c == k
            sd[m] = self.windows[k].signed_distance(y[m])
        return idx, sd

    def margin(self, gamma) -> Tuple[float, int]:
        """``window_margin`` for γ inside the covered region (exact below the 5 % reach)."""
        idx, sd = self._near(gamma)
        if not len(idx):
            return float(self.REACH), 0
        rel = np.abs(sd) / self.sizes[self.cidx[idx]]
        return float(min(rel.min(), self.REACH)), int(np.sum(rel < SINGULAR_TOL))

    def selection(self, gamma) -> bytes:
        """Chamber key: indices of the candidate points strictly inside their window."""
        idx, sd = self._near(gamma)
        return np.sort(idx[sd < 0]).tobytes()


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
