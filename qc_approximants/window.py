"""Acceptance windows (occupation domains) in perpendicular space.

Windows are centred at the origin of the site class they belong to. A
hyperlattice point ``n`` of site class ``s`` is accepted if
``perp'(n + s) − γ ∈ W_s``, where γ is the global phason shift.

``scale`` is a *linear* factor relative to the canonical window, so the volume
goes as ``scale^(n-d)``. A sphere window of scale 1 has the canonical window's
volume, which makes scales comparable between shapes.

Points exactly on the window boundary (a "singular" window, e.g. the unshifted
canonical window) are ambiguous. ``boundary`` sets how they are treated:
  "generic" (default): a tiny fixed offset breaks ties. The count is exactly
             vol(W)/|det Q|, but the result can have lower point symmetry.
  "open":    every boundary point is excluded (the symmetry is kept; vacancies).
  "closed":  every boundary point is included (the symmetry is kept; possible close pairs).
A point counts as "on the boundary" when its distance to it is below
``SINGULAR_TOL`` times the window size. ``io.run`` additionally offers
``boundary: auto``, which moves singular shifts into the most symmetric
neighbouring chamber (see ``phason.py``).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from math import gamma, pi
from typing import Optional

import numpy as np
from scipy.spatial import ConvexHull

# generic, irrational-ish direction; scaled by the window size at use
_OFFSET_DIR = np.array([0.3183098861837907, 0.1414213562373095, 0.2718281828459045,
                        0.5772156649015329, 0.6931471805599453, 0.4142135623730951])
BOUNDARY_OFFSET = 1e-7
SINGULAR_TOL = 1e-8      # relative to the window size


class Window:
    dim: int
    boundary: str = "generic"   # "generic" | "open" | "closed"

    def contains(self, y: np.ndarray, tol: float = 1e-10) -> np.ndarray:
        raise NotImplementedError

    @property
    def volume(self) -> float:
        raise NotImplementedError

    def bounding_box(self) -> np.ndarray:
        """(2, dim) array [min, max]."""
        raise NotImplementedError

    def offset(self) -> np.ndarray:
        """Tie-breaking offset. Only "generic" shifts; "open"/"closed" keep the window's symmetry."""
        if self.boundary != "generic":
            return np.zeros(self.dim)
        return BOUNDARY_OFFSET * self.size * _OFFSET_DIR[: self.dim]

    def _tol(self, tol: float) -> float:
        """Signed tolerance: > 0 excludes boundary points (open/generic), < 0 includes them (closed).

        For open/closed the magnitude is SINGULAR_TOL times the window size, the
        same threshold that ``window_margin`` uses to call a point singular.
        """
        if self.boundary == "generic":
            return tol
        t = max(abs(tol), SINGULAR_TOL * self.size)
        return -t if self.boundary == "closed" else t

    def signed_distance(self, y: np.ndarray) -> np.ndarray:
        """Distance to the boundary, negative inside (no tie-breaking offset)."""
        raise NotImplementedError

    def symmetric_directions(self) -> np.ndarray:
        """Unit vectors through vertices, facet centres and edge midpoints (rows).

        Every rotation axis of a convex polytope passes through one of these, so
        they are the candidate directions that can keep a symmetry when a
        singular shift is resolved.
        """
        return np.zeros((0, self.dim))

    @property
    def size(self) -> float:
        lo, hi = self.bounding_box()
        return float(np.max(hi - lo))


@dataclass
class PolytopeWindow(Window):
    """Convex polytope from its vertices (1D: interval).

    ``center`` is the point that ``scaled`` shrinks towards (default: the
    origin). Shrinking a convex window towards a point inside it always gives a
    subset, which is what keeps shrunken dual-face windows clash-free.
    """

    vertices: np.ndarray
    center: Optional[np.ndarray] = None

    def __post_init__(self):
        v = np.atleast_2d(np.asarray(self.vertices, float))
        if v.shape[0] == 1 and v.shape[1] > 1:      # 1D given as a row
            v = v.T
        self.vertices = v
        self.dim = v.shape[1]
        self.center = np.zeros(self.dim) if self.center is None else np.atleast_1d(np.asarray(self.center, float))
        if self.dim == 1:
            self._lo, self._hi = float(v.min()), float(v.max())
            self._eq = None
        else:
            hull = ConvexHull(v)
            self.vertices = v[hull.vertices]
            self._eq = hull.equations                  # a·y + b ≤ 0 inside
            self._vol = hull.volume

    def contains(self, y, tol=1e-10):
        y = np.atleast_2d(np.asarray(y, float)) + self.offset()
        tol = self._tol(tol)
        if self.dim == 1:
            return (y[:, 0] >= self._lo + tol) & (y[:, 0] <= self._hi - tol)
        return np.all(y @ self._eq[:, :-1].T + self._eq[:, -1] <= -tol, axis=1)

    def signed_distance(self, y):
        y = np.atleast_2d(np.asarray(y, float))
        if self.dim == 1:
            return np.maximum(self._lo - y[:, 0], y[:, 0] - self._hi)
        return np.max(y @ self._eq[:, :-1].T + self._eq[:, -1], axis=1)

    def symmetric_directions(self):
        v = self.vertices
        if self.dim == 1:
            return np.array([[1.0], [-1.0]])
        planes = np.unique(np.round(self._eq, 9), axis=0)
        on = np.abs(v @ planes[:, :-1].T + planes[:, -1]) < 1e-7 * self.size     # vertex × facet
        dirs = [v, planes[:, :-1]]
        shared = on.astype(int) @ on.T.astype(int)
        i, j = np.where(np.triu(shared >= self.dim - 1, 1))
        dirs.append(0.5 * (v[i] + v[j]))                                          # edge midpoints
        d = np.vstack(dirs)
        d = d[np.linalg.norm(d, axis=1) > 1e-9 * self.size]
        return d / np.linalg.norm(d, axis=1)[:, None]

    @property
    def volume(self):
        return self._hi - self._lo if self.dim == 1 else self._vol

    def bounding_box(self):
        return np.vstack([self.vertices.min(0), self.vertices.max(0)])

    def scaled(self, s: float) -> "PolytopeWindow":
        """Linear scaling by s about ``center``."""
        c = self.center
        w = PolytopeWindow(c + (self.vertices - c) * s, c)
        w.boundary = self.boundary
        return w

    def translated(self, t) -> "PolytopeWindow":
        t = np.asarray(t, float)
        w = PolytopeWindow(self.vertices + t, self.center + t)
        w.boundary = self.boundary
        return w

    def halfspaces(self) -> np.ndarray:
        """Rows [a, b] with a·y + b ≤ 0 inside (unit normals)."""
        if self.dim == 1:
            return np.array([[1.0, -self._hi], [-1.0, self._lo]])
        return self._eq


@dataclass
class SphereWindow(Window):
    radius: float
    dim: int

    def contains(self, y, tol=1e-10):
        y = np.atleast_2d(np.asarray(y, float)) + self.offset()
        tol = self._tol(tol)
        return np.linalg.norm(y, axis=1) <= self.radius - tol

    def signed_distance(self, y):
        return np.linalg.norm(np.atleast_2d(np.asarray(y, float)), axis=1) - self.radius

    @property
    def volume(self):
        return pi ** (self.dim / 2) / gamma(self.dim / 2 + 1) * self.radius ** self.dim

    def bounding_box(self):
        return np.vstack([-np.full(self.dim, self.radius), np.full(self.dim, self.radius)])

    def scaled(self, s: float) -> "SphereWindow":
        w = SphereWindow(self.radius * s, self.dim)
        w.boundary = self.boundary
        return w


def canonical_window(perp_map: np.ndarray) -> PolytopeWindow:
    """Projection of the n-D unit cell [−½, ½]^n by ``perp_map`` ((n-d)×n).

    For the 6D hypercube under the icosahedral projector this is the rhombic
    triacontahedron; for the square lattice → line it is an interval.
    """
    perp_map = np.atleast_2d(perp_map)
    n = perp_map.shape[1]
    corners = np.array(list(itertools.product((-0.5, 0.5), repeat=n)))
    return PolytopeWindow(corners @ perp_map.T)


def zonotope(vectors: np.ndarray, center: Optional[np.ndarray] = None) -> Optional[PolytopeWindow]:
    """Σ_j [−½, ½] v_j for the columns v_j of ``vectors`` ((dim, m)).

    Returns None when the zonotope is flat (the v_j do not span the space),
    i.e. it has zero volume and selects no points.
    """
    V = np.atleast_2d(np.asarray(vectors, float))
    dim, m = V.shape
    if m < dim or np.linalg.matrix_rank(V, tol=1e-9 * max(1.0, np.abs(V).max())) < dim:
        return None
    corners = np.array(list(itertools.product((-0.5, 0.5), repeat=m))) @ V.T
    return PolytopeWindow(corners, np.zeros(dim))


def intersect_polytopes(windows, offsets=None, center=None) -> Optional[PolytopeWindow]:
    """Intersection ⋂_i (W_i + t_i) of convex polytopes; None if it is empty or flat."""
    from scipy.optimize import linprog
    from scipy.spatial import HalfspaceIntersection
    offsets = [np.zeros(w.dim) for w in windows] if offsets is None else offsets
    H = []
    for w, t in zip(windows, offsets):
        h = w.halfspaces().copy()
        h[:, -1] -= h[:, :-1] @ np.asarray(t, float)        # a·(y − t) + b ≤ 0
        H.append(h)
    H = np.vstack(H)
    A, b = H[:, :-1], H[:, -1]
    dim = A.shape[1]
    # Chebyshev centre: max r s.t. a·x + r ≤ −b
    res = linprog(np.r_[np.zeros(dim), -1.0], A_ub=np.c_[A, np.ones(len(A))], b_ub=-b,
                  bounds=[(None, None)] * dim + [(0, None)], method="highs")
    if not res.success or res.x[-1] < 1e-9:
        return None
    x0 = res.x[:dim]
    if dim == 1:
        lo = max(-bb / a for a, bb in zip(A[:, 0], b) if a < 0)
        hi = min(-bb / a for a, bb in zip(A[:, 0], b) if a > 0)
        return PolytopeWindow(np.array([[lo], [hi]]), x0 if center is None else center)
    hs = HalfspaceIntersection(H, x0)
    return PolytopeWindow(hs.intersections, x0 if center is None else center)


def cut_slabs(W: PolytopeWindow, normals, half_widths, center=None) -> Optional[PolytopeWindow]:
    """W ∩ {y : |n·(y − c)| ≤ w} for each unit normal n and half-width w (c = W.center by default)."""
    c = W.center if center is None else np.asarray(center, float)
    H = [W.halfspaces()]
    for n, w in zip(normals, half_widths):
        n = np.asarray(n, float) / np.linalg.norm(n)
        H.append(np.array([np.r_[n, -n @ c - w], np.r_[-n, n @ c - w]]))
    from scipy.optimize import linprog
    from scipy.spatial import HalfspaceIntersection
    H = np.vstack(H)
    A, b = H[:, :-1], H[:, -1]
    dim = A.shape[1]
    res = linprog(np.r_[np.zeros(dim), -1.0], A_ub=np.c_[A, np.ones(len(A))], b_ub=-b,
                  bounds=[(None, None)] * dim + [(0, None)], method="highs")
    if not res.success or res.x[-1] < 1e-9:
        return None
    if dim == 1:
        lo = max(-bb / a for a, bb in zip(A[:, 0], b) if a < 0)
        hi = min(-bb / a for a, bb in zip(A[:, 0], b) if a > 0)
        return PolytopeWindow(np.array([[lo], [hi]]), c)
    hs = HalfspaceIntersection(H, res.x[:dim])
    return PolytopeWindow(hs.intersections, c)


def sphere_like(canonical: Window) -> SphereWindow:
    """Sphere with the same volume as ``canonical``."""
    d = canonical.dim
    r = (canonical.volume * gamma(d / 2 + 1) / pi ** (d / 2)) ** (1 / d)
    return SphereWindow(r, d)


def make_window(shape: str, perp_map: np.ndarray, scale: float = 1.0,
                vertices: Optional[np.ndarray] = None, boundary: str = "generic") -> Window:
    """Window of a given shape and linear scale for a (possibly strained) perp map.

    shape: "canonical" | "sphere" | "custom". For "custom", ``vertices`` are
    perpendicular-space coordinates in Å, centred on the site, used as given
    and then multiplied by ``scale``.
    """
    if boundary not in ("generic", "open", "closed"):
        raise ValueError(f"boundary must be generic, open or closed, got {boundary!r}")
    if shape == "canonical":
        w = canonical_window(perp_map).scaled(scale)
    elif shape == "sphere":
        w = sphere_like(canonical_window(perp_map)).scaled(scale)
    elif shape == "custom":
        if vertices is None:
            raise ValueError("custom window needs vertices")
        w = PolytopeWindow(np.asarray(vertices, float)).scaled(scale)
    else:
        raise ValueError(f"unknown window shape {shape!r} (canonical, sphere, custom)")
    w.boundary = boundary
    return w
