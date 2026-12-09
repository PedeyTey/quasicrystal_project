"""Rational approximants by linear phason strain.

Pick d integer n-D vectors ``L`` (columns) whose physical projections span the
wanted periodic cell. The perpendicular projector is then sheared:

    E_perp' = E_perp − A E_par,   A = (E_perp B L)(E_par B L)^{-1},

so that ``E_perp' B L = 0``. The cut-and-project set becomes periodic with
period lattice ``E_par B L``, and physical positions are unchanged.

The lattice ``Z^n ∩ span_R(L)`` can be finer than the one spanned by ``L``
(e.g. the icosahedral 1/1 cubic cell is body-centred). An exact integer row
reduction ``U L = [H; 0]`` (U unimodular) gives:
  * the saturated (primitive) basis  ``S = U^{-1}[:, :d]``, with ``L = S H``;
  * a completion ``M = U^{-1}[:, d:]``, with ``[S M]`` unimodular.
Every hyperlattice point is ``S a + M b`` with integer a, b. Because
``perp'(S) = 0``, one primitive cell only needs the integers b in
``Q^{-1}(window)`` with ``Q = perp'(M)``.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Sequence, Tuple

import numpy as np

from .hyperlattice import HyperLattice, TAU


# --------------------------------------------------------------------------- exact integer algebra

def row_reduce_with_transform(L: np.ndarray) -> Tuple[List[List[int]], List[List[int]], List[List[int]]]:
    """Exact integer row reduction ``U L = [H; 0]`` for an n×d integer matrix of rank d.

    Returns (U, Uinv, H) as nested Python-int lists. U is unimodular and H is
    d×d upper triangular with positive diagonal.
    """
    A = [[int(x) for x in row] for row in np.asarray(L)]
    n, d = len(A), len(A[0])
    U = [[int(i == j) for j in range(n)] for i in range(n)]
    Ui = [[int(i == j) for j in range(n)] for i in range(n)]

    def add_row(i, j, k):          # row_i += k * row_j  (Ui: col_j -= k * col_i)
        if k == 0:
            return
        A[i] = [a + k * b for a, b in zip(A[i], A[j])]
        U[i] = [a + k * b for a, b in zip(U[i], U[j])]
        for r in range(n):
            Ui[r][j] -= k * Ui[r][i]

    def swap(i, j):
        A[i], A[j] = A[j], A[i]
        U[i], U[j] = U[j], U[i]
        for r in range(n):
            Ui[r][i], Ui[r][j] = Ui[r][j], Ui[r][i]

    def negate(i):
        A[i] = [-a for a in A[i]]
        U[i] = [-a for a in U[i]]
        for r in range(n):
            Ui[r][i] = -Ui[r][i]

    for c in range(d):
        while True:
            nz = [r for r in range(c, n) if A[r][c] != 0]
            if not nz:
                raise ValueError("approximant vectors are linearly dependent")
            piv = min(nz, key=lambda r: abs(A[r][c]))
            if piv != c:
                swap(piv, c)
            done = True
            for r in range(c + 1, n):
                if A[r][c]:
                    add_row(r, c, -(A[r][c] // A[c][c]))
                    if A[r][c]:
                        done = False
            if done:
                break
        if A[c][c] < 0:
            negate(c)
        for r in range(c):             # reduce entries above the pivot
            add_row(r, c, -(A[r][c] // A[c][c]))
    H = [row[:d] for row in A[:d]]
    assert all(all(x == 0 for x in row) for row in A[d:])
    return U, Ui, H


def lll_transform(Bm: np.ndarray, delta: float = 0.75) -> np.ndarray:
    """Unimodular integer V such that the columns of ``Bm @ V`` are LLL-reduced."""
    Bm = np.array(Bm, float)
    k_dim = Bm.shape[1]
    V = np.eye(k_dim, dtype=int)
    if k_dim == 1:
        return V
    b = Bm.copy()

    def gso(b):
        bs = np.zeros_like(b)
        mu = np.zeros((k_dim, k_dim))
        for i in range(k_dim):
            bs[:, i] = b[:, i]
            for j in range(i):
                mu[i, j] = b[:, i] @ bs[:, j] / (bs[:, j] @ bs[:, j])
                bs[:, i] -= mu[i, j] * bs[:, j]
        return bs, mu

    k = 1
    bs, mu = gso(b)
    it = 0
    while k < k_dim:
        it += 1
        if it > 10000:
            raise RuntimeError("LLL did not converge")
        for j in range(k - 1, -1, -1):
            r = int(round(mu[k, j]))
            if r:
                b[:, k] -= r * b[:, j]
                V[:, k] -= r * V[:, j]
                bs, mu = gso(b)
        if bs[:, k] @ bs[:, k] >= (delta - mu[k, k - 1] ** 2) * (bs[:, k - 1] @ bs[:, k - 1]):
            k += 1
        else:
            b[:, [k, k - 1]] = b[:, [k - 1, k]]
            V[:, [k, k - 1]] = V[:, [k - 1, k]]
            bs, mu = gso(b)
            k = max(k - 1, 1)
    return V


# --------------------------------------------------------------------------- approximant

@dataclass
class Approximant:
    lattice: HyperLattice
    L: np.ndarray          # (n, d) int, requested (conventional) cell vectors
    S: np.ndarray          # (n, d) int, saturated primitive basis, L = S H
    H: np.ndarray          # (d, d) int
    M: np.ndarray          # (n, n-d) int, [S M] unimodular
    A: np.ndarray          # (n-d, d) phason strain
    label: str = ""

    @classmethod
    def from_vectors(cls, lattice: HyperLattice, L: Sequence[Sequence[int]], label: str = "") -> "Approximant":
        L = np.asarray(L, int)
        if L.ndim == 1:
            L = L[:, None]
        if L.shape != (lattice.n, lattice.d):
            raise ValueError(f"need {lattice.d} vectors of length {lattice.n}, got shape {L.shape}")
        _, Ui, H = row_reduce_with_transform(L)
        Ui = np.array(Ui, int)
        S, M, H = Ui[:, :lattice.d], Ui[:, lattice.d:], np.array(H, int)
        assert np.array_equal(S @ H, L)
        B = lattice.basis
        par_L = lattice.E_par @ B @ L
        perp_L = lattice.E_perp @ B @ L
        A = perp_L @ np.linalg.inv(par_L)
        # LLL-reduce the perpendicular period lattice Q = perp'(M): any unimodular
        # change M -> M V keeps [S M] unimodular, and a reduced Q keeps the
        # integer search box around the window tight.
        perp_map = (lattice.E_perp - A @ lattice.E_par) @ B
        V = lll_transform(perp_map @ M)
        M = M @ V
        return cls(lattice, L, S, H, M, A, label)

    # maps acting on fractional n-D coordinates
    @property
    def par_map(self) -> np.ndarray:            # (d, n)
        return self.lattice.E_par @ self.lattice.basis

    @property
    def perp_map(self) -> np.ndarray:           # (n-d, n), strained
        return (self.lattice.E_perp - self.A @ self.lattice.E_par) @ self.lattice.basis

    @property
    def Q(self) -> np.ndarray:                  # (n-d, n-d)
        return self.perp_map @ self.M

    @property
    def primitive_cell(self) -> np.ndarray:     # rows = cell vectors (Å)
        return (self.par_map @ self.S).T

    @property
    def conventional_cell(self) -> np.ndarray:  # rows = requested L vectors (Å)
        return (self.par_map @ self.L).T

    @property
    def index(self) -> int:
        """Number of primitive cells in the requested (conventional) cell."""
        return int(round(abs(np.linalg.det(self.H))))

    @property
    def strain_norm(self) -> float:
        """Size of the phason strain (→ 0 as the order grows)."""
        return float(np.linalg.norm(self.A, 2))


# --------------------------------------------------------------------------- orders / presets

def parse_order(order) -> Tuple[int, int]:
    """'2/1' -> (2, 1); also accepts (p, q)."""
    if isinstance(order, (tuple, list)):
        p, q = order
    else:
        f = str(order).split("/")
        if len(f) != 2:
            raise ValueError(f"order {order!r} must look like 'p/q'")
        p, q = f
    p, q = int(p), int(q)
    if q <= 0 or p <= 0:
        raise ValueError(f"order {order!r}: p, q must be positive")
    return p, q


def convergents(x: float, n: int) -> List[Tuple[int, int]]:
    """First n continued-fraction convergents p/q of x."""
    out, a = [], []
    y = x
    for _ in range(n):
        a.append(int(np.floor(y)))
        f = Fraction(a[-1])
        for ai in reversed(a[:-1]):
            f = ai + 1 / f
        out.append((f.numerator, f.denominator))
        frac = y - a[-1]
        if frac < 1e-12:
            break
        y = 1 / frac
    return out


def icosahedral_cubic_vectors(p: int, q: int) -> np.ndarray:
    """Cubic p/q approximant (p/q ≈ τ: 1/1, 2/1, 3/2, 5/3, …) along the 2-fold axes x, y, z.

    Along x, the projected integer vectors e1−e2 and e5−e6 have physical lengths in
    the ratio 1 : τ and perpendicular lengths in the ratio 1 : −1/τ. q·short +
    p·long therefore has a perpendicular part ∝ q − p/τ, which → 0 as p/q → τ.
    Cell edge ∝ q + pτ (1/1 → τ², 2/1 → τ³, …).
    """
    e = np.eye(6, dtype=int)
    Lx = q * (e[0] - e[1]) + p * (e[4] - e[5])
    Ly = q * (e[2] - e[3]) + p * (e[0] + e[1])
    Lz = q * (e[4] + e[5]) + p * (e[2] + e[3])
    return np.stack([Lx, Ly, Lz], axis=1)


def fibonacci_vectors(p: int, q: int) -> np.ndarray:
    """Period (p, q) with p/q ≈ τ: p long + q short segments."""
    return np.array([[p], [q]], int)


def octagonal_square_vectors(p: int, q: int) -> np.ndarray:
    """Square p/q approximant of the Ammann–Beenker tiling (p/q ≈ √2: 1/1, 3/2, 7/5, …)."""
    e = np.eye(4, dtype=int)
    Lx = p * e[0] + q * (e[1] - e[3])
    Ly = p * e[2] + q * (e[1] + e[3])
    return np.stack([Lx, Ly], axis=1)


PRESET_VECTORS = {
    "icosahedral": icosahedral_cubic_vectors,
    "fibonacci": fibonacci_vectors,
    "octagonal": octagonal_square_vectors,
}


def preset_approximant(lattice: HyperLattice, preset: str, order) -> Approximant:
    p, q = parse_order(order)
    if preset not in PRESET_VECTORS:
        raise ValueError(f"no approximant vectors for preset {preset!r}; give 'vectors' explicitly")
    return Approximant.from_vectors(lattice, PRESET_VECTORS[preset](p, q), label=f"{p}/{q}")


# --------------------------------------------------------------------------- generic search

def search_approximant_vectors(lattice: HyperLattice, direction: Sequence[float], max_coeff: int = 3,
                               tol: float = 1e-8, n_best: int = 6):
    """Integer vectors whose physical projection lies along ``direction``, as best
    approximations (decreasing |perp|/|par|, increasing |par|).

    A brute-force helper for generic n-D lattices, to find cell vectors for
    ``Approximant.from_vectors``. The cost is (2·max_coeff+1)^n.
    """
    u = np.asarray(direction, float)
    u = u / np.linalg.norm(u)
    n = lattice.n
    rng = range(-max_coeff, max_coeff + 1)
    best = []
    P, Pp = lattice.E_par @ lattice.basis, lattice.E_perp @ lattice.basis
    for v in itertools.product(rng, repeat=n):
        v = np.array(v)
        if not v.any() or np.gcd.reduce(np.abs(v)) != 1:
            continue
        x = P @ v
        par = float(x @ u)
        if par <= tol or np.linalg.norm(x - par * u) > tol * max(1.0, par):
            continue
        best.append((par, float(np.linalg.norm(Pp @ v)) / par, v))
    best.sort(key=lambda t: t[0])
    out, ratio = [], np.inf
    for par, r, v in best:          # keep only improving approximations
        if r < ratio - 1e-12:
            out.append((v, par, r))
            ratio = r
    return out[:n_best]
