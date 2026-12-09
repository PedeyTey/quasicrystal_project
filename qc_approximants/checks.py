"""Structure checks: distances, density, composition, symmetry, duplicates."""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list


def periodic_dim(atoms: Atoms) -> int:
    return int(sum(atoms.pbc))


def min_distances(atoms: Atoms) -> Dict[str, float]:
    """Minimum distance per species pair ('A-B', sorted) and overall ('all'), with PBC.

    The cutoff starts at the mean interatomic spacing and is doubled until every
    pair type present has a neighbour (or the cutoff exceeds the cell size).
    """
    if len(atoms) < 1:
        return {}
    d = periodic_dim(atoms)
    vol = abs(np.linalg.det(atoms.cell[:d, :d])) if d else 1.0
    cutoff = 1.2 * (vol / len(atoms)) ** (1.0 / max(d, 1))
    symbols = atoms.get_chemical_symbols()
    species = sorted(set(symbols))
    wanted = {f"{a}-{b}" for i, a in enumerate(species) for b in species[i:]}
    maxcut = 2.0 * float(np.max(atoms.cell.lengths()[:max(d, 1)]))
    out: Dict[str, float] = {}
    while True:
        i, j, dist = neighbor_list("ijd", atoms, cutoff, self_interaction=False)
        out = {}
        for a, b, x in zip(i, j, dist):
            key = "-".join(sorted((symbols[a], symbols[b])))
            if x < out.get(key, np.inf):
                out[key] = float(x)
        if (wanted <= set(out)) or cutoff > maxcut:
            break
        cutoff *= 2
    if out:
        out["all"] = min(out.values())
    return out


def distance_violations(dmins: Dict[str, float], limits: Dict[str, float]) -> List[str]:
    """Pairs closer than allowed. limits: {'default': x, 'A-B': y, ...} (order-insensitive)."""
    norm = {("-".join(sorted(k.split("-"))) if "-" in k else k): v for k, v in limits.items()}
    bad = []
    for pair, dist in dmins.items():
        if pair == "all":
            continue
        lim = norm.get(pair, norm.get("default"))
        if lim is not None and dist < lim - 1e-9:
            bad.append(f"{pair}: {dist:.3f} < {lim}")
    return bad


def composition(atoms: Atoms) -> Dict[str, float]:
    c = Counter(atoms.get_chemical_symbols())
    n = len(atoms)
    return {k: v / n for k, v in sorted(c.items())} if n else {}


def density(atoms: Atoms) -> float:
    d = periodic_dim(atoms)
    vol = abs(np.linalg.det(atoms.cell[:d, :d]))
    return len(atoms) / vol if vol else 0.0


def spacegroup(atoms: Atoms, symprec: float = 1e-3) -> Optional[str]:
    if periodic_dim(atoms) != 3 or not len(atoms):
        return None
    try:
        import spglib
    except ImportError:
        return None
    cell = (np.array(atoms.cell), atoms.get_scaled_positions(), atoms.numbers)
    return spglib.get_spacegroup(cell, symprec=symprec)


def group_duplicates(structures: Sequence[Atoms], ltol=0.05, stol=0.05, angle_tol=2.0) -> List[int]:
    """For each structure, the index of the first structure it duplicates (itself if unique).

    Uses pymatgen's StructureMatcher on 3D-periodic structures with the same
    formula and atom count. Otherwise only exact formula + sorted-position
    fingerprints are compared.
    """
    rep = list(range(len(structures)))
    try:
        from pymatgen.analysis.structure_matcher import StructureMatcher
        from pymatgen.io.ase import AseAtomsAdaptor
        sm = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol, primitive_cell=False,
                              scale=False, attempt_supercell=False)
        conv = AseAtomsAdaptor()
    except ImportError:
        sm = None

    keys = [(a.get_chemical_formula(), len(a)) for a in structures]
    for i in range(len(structures)):
        for j in range(i):
            if rep[j] != j or keys[i] != keys[j]:
                continue
            a, b = structures[i], structures[j]
            if len(a) == 0:
                same = len(b) == 0
            elif sm is not None and periodic_dim(a) == 3:
                same = sm.fit(conv.get_structure(a), conv.get_structure(b))
            else:
                fa = np.sort(np.round(a.get_scaled_positions() % 1.0, 4), axis=0)
                fb = np.sort(np.round(b.get_scaled_positions() % 1.0, 4), axis=0)
                same = np.allclose(fa, fb)
            if same:
                rep[i] = j
                break
    return rep
