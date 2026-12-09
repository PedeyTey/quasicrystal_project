"""Point symmetry of a hypercubic hyperlattice, orbits, and the shell census.

For a hypercubic lattice (basis ∝ identity) the n-D point symmetries that are
also symmetries of the quasicrystal are the signed permutation matrices R that
map the physical subspace onto itself (``E_perp R E_par^T = 0``). They act on
physical space as ``E_par R E_par^T`` and on perpendicular space as
``E_perp R E_perp^T``. For the icosahedral preset this gives the 120 elements
of m-3-5 (I_h); for the octagonal preset the 16 of 8mm; for Fibonacci {±1}.

Everything here is derived from the hyperlattice alone, so it can be used to
expand site types into their symmetry-equivalent copies and to list the
shells of hyperlattice points around a position (``shells``), which is how
cluster decorations are defined without structural data.
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Dict, List, Sequence

import numpy as np

from .hyperlattice import HyperLattice


def is_hypercubic(lattice: HyperLattice) -> bool:
    B = lattice.basis
    return np.allclose(B, B[0, 0] * np.eye(lattice.n))


def point_group(lattice: HyperLattice, tol: float = 1e-8) -> np.ndarray:
    """Signed permutation matrices (g, n, n) that preserve the physical subspace."""
    if not is_hypercubic(lattice):
        raise NotImplementedError("point_group needs a hypercubic lattice (basis ∝ identity)")
    return _point_group(lattice.n, lattice.E_par.tobytes(), lattice.E_perp.tobytes(), tol)


@lru_cache(maxsize=16)
def _point_group(n, par_bytes, perp_bytes, tol):
    E_par = np.frombuffer(par_bytes).reshape(-1, n)
    E_perp = np.frombuffer(perp_bytes).reshape(-1, n)
    out = []
    signs = np.array(list(itertools.product((1, -1), repeat=n)), float)
    for perm in itertools.permutations(range(n)):
        P = np.eye(n)[list(perm)]
        # R = diag(s) P for all sign vectors at once; test E_perp R E_par^T = 0
        X = E_perp[:, None, :] * signs[None, :, :]                   # (n-d, 2^n, n): E_perp diag(s)
        Y = np.einsum("asn,nm,bm->sab", X, P, E_par)                   # (2^n, n-d, d)
        ok = np.all(np.abs(Y) < tol, axis=(1, 2))
        for s in signs[ok]:
            out.append(np.diag(s) @ P)
    return np.array(out)


def stabilizer(group: np.ndarray, position: Sequence[float]) -> np.ndarray:
    """Elements R with R p ≡ p (mod the integer lattice)."""
    p = np.asarray(position, float)
    d = np.einsum("gij,j->gi", group, p) - p
    return group[np.all(np.abs(d - np.round(d)) < 1e-9, axis=1)]


def orbit(group: np.ndarray, vector: Sequence[float]) -> np.ndarray:
    """Distinct images R v (rows), in a deterministic order."""
    v = np.asarray(vector, float)
    imgs = np.einsum("gij,j->gi", group, v)
    return np.unique(np.round(imgs, 9), axis=0)


def face_set(position: Sequence[float]) -> tuple:
    """Indices i where the position is half-integral: the k-face of the n-cube it is the centre of.

    Returns None when the position is not a face centre (a coordinate is not 0 or ½ mod 1).
    """
    f = np.mod(np.asarray(position, float), 1.0)
    half = np.isclose(f, 0.5, atol=1e-9)
    whole = np.isclose(f, 0.0, atol=1e-9) | np.isclose(f, 1.0, atol=1e-9)
    if not np.all(half | whole):
        return None
    return tuple(int(i) for i in np.where(half)[0])


def shells(lattice: HyperLattice, centre: Sequence[float], r_max: float,
           coefficients=(-1.0, -0.5, 0.0, 0.5, 1.0), r_min: float = 0.5, perp_max: float = 1.0,
           tiling_only: bool = False) -> List[Dict]:
    """Shells of hyperlattice points around ``centre``, grouped into symmetry orbits.

    Offsets v have entries from ``coefficients``; centre + v must be a face
    centre of the n-cube (k = number of half-integral coordinates; k ≤ d are
    tiling points with a dual-face window, ``tiling_only`` keeps only those).
    Only offsets with |perp v| ≤ perp_max × (inradius of the canonical window)
    are listed: points with a longer perpendicular offset rarely or never
    coexist with the centre. Each orbit (under the
    stabilizer of the centre) is reported with its physical radius |par v|,
    its perpendicular length |perp v| relative to the inradius of the canonical
    window (small = the point coexists with the centre for most centre
    positions), the face dimension k of the target, the multiplicity and one
    representative offset. This is the hyperlattice-only way to find where
    cluster shells can sit.
    """
    from .window import canonical_window
    G = stabilizer(point_group(lattice), centre)
    Pp = lattice.E_par @ lattice.basis
    Pq = lattice.E_perp @ lattice.basis
    W = canonical_window(Pq)
    r_in = float(-W.halfspaces()[:, -1].max()) if W.dim > 1 else float(W.size / 2)
    c = np.asarray(centre, float)
    seen, out = set(), []
    for v in itertools.product(coefficients, repeat=lattice.n):
        v = np.array(v)
        rp = float(np.linalg.norm(Pp @ v))
        if not (r_min <= rp <= r_max):
            continue
        key = tuple(np.round(v, 9))
        if key in seen:
            continue
        I = face_set(c + v)
        if I is None or (tiling_only and len(I) > lattice.d):
            continue
        if np.linalg.norm(Pq @ v) > perp_max * r_in:
            continue
        orb = orbit(G, v)
        for o in orb:
            seen.add(tuple(o))
        out.append(dict(radius=round(rp, 4), k=len(I), multiplicity=len(orb),
                        perp_rel=round(float(np.linalg.norm(Pq @ v)) / r_in, 4),
                        representative=v.tolist()))
    out.sort(key=lambda r: (r["radius"], r["perp_rel"]))
    return out
