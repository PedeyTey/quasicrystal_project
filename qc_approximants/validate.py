"""Validation against published structures (CIFs and quasicrystal coordinate patches).

Nothing here feeds back into generation: reference structures are used only to
score generated ones (the benchmark must not be circular).

* ``load_reference(cif)``: the expanded sites of a CIF with species, occupancy
  and Wyckoff label (partial occupancies kept).
* ``compare_to_reference(atoms, ref)``: finds the best cubic setting (any of the
  48 signed axis permutations, which covers the two Im-3/Pa-3 orientations of
  an icosahedral approximant) and origin by superposing a chosen anchor species,
  then reports, per reference label, how many reference sites are matched and
  per generated class how many atoms have no reference partner.
* ``cluster_statistics`` / ``shell_profile``: quasicrystal-limit observables
  (cluster-centre density, centre–centre linkages, radial shells) for the
  published R–Cd quasicrystal patches and for generated high-order approximants.
"""
from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class Reference:
    cell: np.ndarray            # (3, 3) rows, Å
    frac: np.ndarray            # (N, 3)
    species: np.ndarray         # (N,) majority species of the site
    occupancy: np.ndarray       # (N,) total occupancy
    label: np.ndarray           # (N,) CIF site label (e.g. Cd3)

    @property
    def positions(self) -> np.ndarray:
        return self.frac @ self.cell


def load_reference(path: str) -> Reference:
    """Expanded sites of a CIF (pymatgen), keeping labels and partial occupancies."""
    import warnings

    from pymatgen.io.cif import CifParser
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = CifParser(path, occupancy_tolerance=1.05).parse_structures(primitive=False)[0]
    sp, occ, lab = [], [], []
    for site in s:
        items = site.species.as_dict()
        el = max(items, key=items.get)
        sp.append("".join(c for c in el if c.isalpha()))
        occ.append(sum(items.values()))
        lab.append(getattr(site, "label", None) or el)
    return Reference(np.array(s.lattice.matrix), np.array(s.frac_coords) % 1.0, np.array(sp),
                     np.array(occ), np.array(lab))


def _cubic_ops() -> List[np.ndarray]:
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            ops.append(np.diag(signs) @ np.eye(3)[list(perm)])
    return ops


def _nn(A: np.ndarray, B: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Distance (Å) from each fractional point of A to the nearest of B (periodic)."""
    if not len(A):
        return np.zeros(0)
    if not len(B):
        return np.full(len(A), np.inf)
    out = np.empty(len(A))
    for i in range(0, len(A), 256):
        d = (A[i:i + 256, None, :] - B[None, :, :] + 0.5) % 1.0 - 0.5
        out[i:i + 256] = np.linalg.norm(d @ cell, axis=2).min(1)
    return out


def align(gen_frac: np.ndarray, gen_species: np.ndarray, ref: Reference, anchor: str,
          species_map: Optional[Dict[str, str]] = None, min_occupancy: float = 0.5):
    """(op, shift) mapping generated fractional coordinates onto the reference: f' = op f + shift.

    Tries the 48 cubic signed permutations and every anchor-to-anchor translation;
    scores by the mean nearest-neighbour distance of the anchor species.
    """
    m = species_map or {}
    gsp = np.array([m.get(s, s) for s in gen_species])
    G = gen_frac[gsp == anchor]
    R = ref.frac[(ref.species == anchor) & (ref.occupancy >= min_occupancy)]
    if not len(G) or not len(R):
        raise ValueError(f"anchor species {anchor!r} missing in generated or reference structure")
    best = (np.inf, None, None)
    for op in _cubic_ops():
        Gp = G @ op.T
        # candidate shifts: map the first generated anchor onto each reference anchor
        for r in R:
            t = r - Gp[0]
            score = _nn((Gp + t) % 1.0, R, ref.cell).mean()
            if score < best[0]:
                best = (score, op, t)
    return best[1], best[2], best[0]


def compare_to_reference(atoms, ref: Reference, anchor: str, species_map: Optional[Dict[str, str]] = None,
                         tol: float = 0.5, min_occupancy: float = 0.5, rescale: bool = True) -> dict:
    """Site-by-site comparison of a generated structure with a reference CIF.

    The generated cell must be the same lattice (same cubic setting up to the
    48 axis operations); with ``rescale`` its fractional coordinates are used
    directly in the reference cell (removes a small lattice-constant mismatch).
    Reference sites with occupancy < ``min_occupancy`` (disordered, e.g. the
    Tsai tetrahedron) are reported separately and not required.

    Returns {per_label: {label: (n_ref, n_matched, max_dev)}, extra: {class: n},
    n_ordered, n_matched, n_extra, max_dev, rms_dev, op, shift, lattice_ratio}.
    """
    m = species_map or {}
    gsp = np.array([m.get(s, s) for s in atoms.get_chemical_symbols()])
    gcell = np.array(atoms.cell)
    ratio = float(np.cbrt(abs(np.linalg.det(ref.cell) / np.linalg.det(gcell))))
    frac = atoms.get_scaled_positions() if rescale else (atoms.positions @ np.linalg.inv(ref.cell))
    op, t, _ = align(frac, gsp, ref, anchor, None, min_occupancy)
    F = (frac @ op.T + t) % 1.0
    classes = np.asarray(atoms.arrays.get("site_class", np.array(["?"] * len(atoms))))
    group = np.array([c.split("[")[0] for c in classes])

    ordered = ref.occupancy >= min_occupancy
    per_label, devs, matched_total = {}, [], 0
    for lab in sorted(set(ref.label[ordered]), key=lambda s: (len(s), s)):
        sel = ordered & (ref.label == lab)
        el = ref.species[sel][0]
        d = _nn(ref.frac[sel], F[gsp == el], ref.cell)
        ok = d < tol
        per_label[lab] = (int(sel.sum()), int(ok.sum()), float(d.max()) if len(d) else 0.0)
        devs += list(d[ok])
        matched_total += int(ok.sum())
    disordered = {}
    for lab in sorted(set(ref.label[~ordered])):
        sel = ~ordered & (ref.label == lab)
        d = _nn(ref.frac[sel], F[gsp == ref.species[sel][0]], ref.cell)
        disordered[lab] = (int(sel.sum()), float(ref.occupancy[sel][0]), int((d < tol).sum()))

    # one-to-one: generated atoms sharing the same nearest reference site within tol are duplicates
    dup = 0
    for el in set(gsp):
        sel = np.where(gsp == el)[0]
        R = ref.frac[ref.species == el]
        if not len(R) or not len(sel):
            continue
        dd = (F[sel][:, None, :] - R[None] + 0.5) % 1.0 - 0.5
        dist = np.linalg.norm(dd @ ref.cell, axis=2)
        near = dist.argmin(1)
        ok = dist.min(1) < tol
        _, cnt = np.unique(near[ok], return_counts=True)
        dup += int((cnt - 1).sum())
    from .checks import min_distances
    dmin = min_distances(atoms).get("all", float("nan")) if len(atoms) > 1 else float("nan")

    extra = Counter()
    for el in set(gsp):
        sel = gsp == el
        refs = ref.frac[(ref.species == el)]            # any occupancy counts as a partner
        d = _nn(F[sel], refs, ref.cell)
        for g in group[sel][d >= tol]:
            extra[g] += 1
    return dict(per_label=per_label, disordered=disordered, extra=dict(extra), n_duplicates=dup,
                min_distance=float(dmin),
                n_ordered=int(ordered.sum()), n_matched=matched_total, n_extra=int(sum(extra.values())),
                n_generated=len(atoms), max_dev=float(max(devs)) if devs else float("nan"),
                rms_dev=float(np.sqrt(np.mean(np.square(devs)))) if devs else float("nan"),
                op=op.tolist(), shift=t.tolist(), lattice_ratio=ratio)


def format_report(rep: dict) -> str:
    lines = [f"matched {rep['n_matched']}/{rep['n_ordered']} ordered reference sites "
             f"(max {rep['max_dev']:.2f} Å, rms {rep['rms_dev']:.2f} Å); "
             f"{rep['n_extra']} extra, {rep['n_duplicates']} duplicates of {rep['n_generated']} generated; "
             f"shortest distance {rep['min_distance']:.2f} Å; a_ref/a_gen = {rep['lattice_ratio']:.4f}"]
    for lab, (n, k, dmax) in rep["per_label"].items():
        flag = "" if k == n else "  <-- missing"
        lines.append(f"  {lab:6s} {k:4d}/{n:<4d} max {dmax:5.2f} Å{flag}")
    for lab, (n, occ, k) in rep["disordered"].items():
        lines.append(f"  {lab:6s} disordered (occ {occ:.2f}): {k}/{n} generated nearby")
    for g, k in sorted(rep["extra"].items()):
        lines.append(f"  extra: {g} {k}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- quasicrystal patches

def read_patch(path: str):
    """Atoms of a P1 CIF patch (Yamada et al. 2016 supplement): (positions Å, labels, species, occupancy)."""
    rows = []
    cell = None
    for line in open(path):
        p = line.split()
        if p and p[0] == "_cell_length_a":
            cell = float(p[1])
        if len(p) == 6:
            try:
                rows.append((p[0], float(p[1]), float(p[2]), float(p[3]), float(p[4]), p[5]))
            except ValueError:
                pass
    X = np.array([r[2:5] for r in rows]) * cell
    lab = np.array([r[0].rsplit("-", 1)[0] for r in rows])
    sp = np.array([r[5] for r in rows])
    occ = np.array([r[1] for r in rows])
    return X, lab, sp, occ


def cluster_statistics(centres: np.ndarray, box: Optional[np.ndarray] = None, margin: float = 8.0,
                       r_max: float = 20.0, cell=None) -> dict:
    """Centre density and centre–centre distance histogram (counts per centre, 0.1 Å bins).

    For a finite patch pass ``box`` = (lo, hi) corners: the density is counted
    in the box shrunk by ``margin`` and the histogram over interior centres.
    For a periodic approximant pass ``cell`` (3×3) instead.
    """
    from scipy.spatial import cKDTree
    if cell is not None:
        from ase import Atoms
        from ase.neighborlist import neighbor_list
        a = Atoms("X" * len(centres), positions=centres, cell=cell, pbc=True)
        d = neighbor_list("d", a, r_max)
        dens = len(centres) / abs(np.linalg.det(cell))
        n_int = len(centres)
    else:
        lo, hi = np.asarray(box[0]) + margin, np.asarray(box[1]) - margin
        inside = np.all((centres > lo) & (centres < hi), axis=1)
        dens = inside.sum() / np.prod(hi - lo)
        deep = np.all((centres > lo + r_max) & (centres < hi - r_max), axis=1) if np.all(hi - lo > 2 * r_max) \
            else inside
        T = cKDTree(centres)
        d = np.concatenate([np.array(T.query(c, k=40, distance_upper_bound=r_max)[0][1:]) for c in centres[deep]])
        d = d[np.isfinite(d)]
        n_int = int(deep.sum())
    u, c = np.unique(np.round(d, 1), return_counts=True)
    return dict(density=float(dens), n_used=int(n_int),
                linkages={float(k): round(float(v) / max(n_int, 1), 3) for k, v in zip(u, c)})


def shell_profile(positions: np.ndarray, centres: np.ndarray, weights: Optional[np.ndarray] = None,
                  r_max: float = 8.6, bin_width: float = 0.1, cell=None) -> Dict[float, float]:
    """Average number of atoms (occupancy-weighted) per cluster in radial bins around the centres."""
    w = np.ones(len(positions)) if weights is None else np.asarray(weights)
    hist = defaultdict(float)
    for c in centres:
        d = positions - c
        if cell is not None:
            f = d @ np.linalg.inv(cell)
            d = (f - np.round(f)) @ cell
        r = np.linalg.norm(d, axis=1)
        sel = r < r_max
        for rr, ww in zip(np.round(r[sel] / bin_width) * bin_width, w[sel]):
            hist[round(float(rr), 3)] += ww
    n = max(len(centres), 1)
    return {k: v / n for k, v in sorted(hist.items())}
