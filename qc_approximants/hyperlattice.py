"""n-D hyperlattice and its split into physical (parallel) and perpendicular space.

Conventions
-----------
* A hyperlattice point is ``x = B @ (n + s)``: ``n`` is an integer vector, ``s`` a
  fractional site position and ``B`` the n×n basis (columns) in Å.
* ``E_par`` (d×n) and ``E_perp`` ((n-d)×n) have orthonormal rows and together
  span R^n. Physical positions are ``E_par @ x``; perpendicular-space positions
  are ``E_perp @ x``.
* For the hypercubic presets ``B = a_nd * I``. Each projected basis vector then
  has physical length ``a_nd/√2``; for icosahedral this is the quasilattice
  (rhombohedron edge) constant.
* Centering (F, I) is stored as extra fractional translations. generate.py
  copies every site class onto each translation.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import List

import numpy as np

TAU = (1 + 5 ** 0.5) / 2


@dataclass
class HyperLattice:
    """Lattice ``B Z^n`` plus a parallel/perpendicular split."""

    basis: np.ndarray                 # (n, n), columns are lattice vectors, Å
    E_par: np.ndarray                 # (d, n), orthonormal rows
    E_perp: np.ndarray                # (n-d, n), orthonormal rows
    name: str = "generic"
    centering: List[np.ndarray] = field(default_factory=list)  # extra fractional translations

    def __post_init__(self):
        self.basis = np.asarray(self.basis, float)
        self.E_par = np.atleast_2d(np.asarray(self.E_par, float))
        self.E_perp = np.atleast_2d(np.asarray(self.E_perp, float))
        n = self.basis.shape[0]
        if self.basis.shape != (n, n):
            raise ValueError("basis must be square (n×n)")
        if self.E_par.shape[1] != n or self.E_perp.shape[1] != n:
            raise ValueError("projector widths must equal n")
        if self.E_par.shape[0] + self.E_perp.shape[0] != n:
            raise ValueError("d + (n-d) must equal n")
        check_projectors(self.E_par, self.E_perp)
        self.centering = [np.asarray(c, float) for c in self.centering]

    @property
    def n(self) -> int:
        return self.basis.shape[0]

    @property
    def d(self) -> int:
        return self.E_par.shape[0]

    @property
    def cell_volume(self) -> float:
        """n-D volume of the primitive (P) hyperlattice cell."""
        return abs(np.linalg.det(self.basis))

    def translations(self) -> List[np.ndarray]:
        """Zero plus the centering vectors (fractional)."""
        return [np.zeros(self.n)] + list(self.centering)


def check_projectors(E_par: np.ndarray, E_perp: np.ndarray, tol: float = 1e-9) -> None:
    E = np.vstack([E_par, E_perp])
    if not np.allclose(E @ E.T, np.eye(E.shape[0]), atol=tol):
        raise ValueError("E_par/E_perp rows must be orthonormal and mutually orthogonal")


# --------------------------------------------------------------------------- presets

def icosahedral(a_nd: float = 1.0, centering: str = "P") -> HyperLattice:
    """6D hypercubic lattice projected to 3D with icosahedral symmetry.

    The projected basis vectors point along the six 5-fold axes, (±1, τ, 0) and
    its cyclic permutations. The perpendicular projector is the Galois conjugate
    (τ → −1/τ). centering: "P", "F" or "I".
    """
    def five_fold(t):
        v = np.array([[1, t, 0], [-1, t, 0], [0, 1, t], [0, -1, t], [t, 0, 1], [-t, 0, 1]], float).T
        return v / np.sqrt(1 + t * t)

    E_par = five_fold(TAU) / np.sqrt(2)
    E_perp = five_fold(-1 / TAU) / np.sqrt(2)
    return HyperLattice(a_nd * np.eye(6), E_par, E_perp, name=f"icosahedral-{centering.upper()}",
                        centering=centering_vectors(6, centering))


def fibonacci(a_nd: float = 1.0) -> HyperLattice:
    """Square lattice projected onto a line of slope 1/τ (Fibonacci chain)."""
    th = np.arctan(1 / TAU)
    E_par = np.array([[np.cos(th), np.sin(th)]])
    E_perp = np.array([[-np.sin(th), np.cos(th)]])
    return HyperLattice(a_nd * np.eye(2), E_par, E_perp, name="fibonacci")


def octagonal(a_nd: float = 1.0) -> HyperLattice:
    """4D hypercubic lattice → 2D Ammann–Beenker (octagonal) tiling; perp space is 2D."""
    k = np.arange(4)
    E_par = np.vstack([np.cos(k * np.pi / 4), np.sin(k * np.pi / 4)]) / np.sqrt(2)
    E_perp = np.vstack([np.cos(3 * k * np.pi / 4), np.sin(3 * k * np.pi / 4)]) / np.sqrt(2)
    return HyperLattice(a_nd * np.eye(4), E_par, E_perp, name="octagonal")


def centering_vectors(n: int, centering: str) -> List[np.ndarray]:
    """Fractional centering translations of the n-D hypercubic lattice.

    P: none.
    I: the body centre (½,…,½).
    F: every vector of {0, ½}^n with an even, non-zero number of ½ entries
       (all-face centring; 31 cosets for n = 6).
    """
    c = centering.upper()
    if c == "P":
        return []
    if c == "I":
        return [np.full(n, 0.5)]
    if c == "F":
        out = []
        for bits in itertools.product((0, 1), repeat=n):
            k = sum(bits)
            if k and k % 2 == 0:
                out.append(0.5 * np.array(bits, float))
        return out
    raise ValueError(f"unknown centering {centering!r} (P, F or I)")


PRESETS = {"icosahedral": icosahedral, "fibonacci": fibonacci, "octagonal": octagonal}


def from_spec(spec: dict) -> HyperLattice:
    """Build from a spec dict: {preset, a_nd, centering} or {basis, E_par, E_perp, centering}."""
    if "preset" in spec:
        name = spec["preset"]
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
        kw = {"a_nd": float(spec.get("a_nd", 1.0))}
        if name == "icosahedral":
            kw["centering"] = spec.get("centering", "P")
        return PRESETS[name](**kw)
    return HyperLattice(np.asarray(spec["basis"]), np.asarray(spec["E_par"]), np.asarray(spec["E_perp"]),
                        name=spec.get("name", "generic"),
                        centering=[np.asarray(c) for c in spec.get("centering", [])])
