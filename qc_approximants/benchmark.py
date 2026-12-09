"""Tsai-type (Yb–Cd / Ca–Cd) benchmark: CIF-free decoration and validation against literature.

The decoration (``tsai_spec``) uses only the hyperlattice, the quasilattice
constant and two radial parameters of off-lattice shells, given in units of the
quasilattice constant a_R = a_nd/√2 and set once from the Au–Al–Yb 1/1
(Ishimasa et al. 2011): they then transfer unchanged to YbCd6 and Ca13Cd76.

Building blocks (Takakura et al., Nat. Mater. 6, 58 (2007)):
  * RTH (Tsai) cluster at B = (½,…,½): centre OD = triacontahedron/τ² with the
    five-fold tips cut (``min_separation``: only b- and c-linkages remain);
    shells: Yb icosahedron (B ± e_i), Cd dodecahedron (off-lattice, 3-fold),
    Cd icosidodecahedron (lattice part + off-lattice 2-fold part), Cd RTH
    (vertices on 3- and 5-fold axes, edge midpoints).
  * glue between clusters: Cd on tile vertices (V) and edge midpoints (E)
    outside the clusters (``clear_radius``) and a Yb pair on the long diagonal
    of every prolate rhombohedron (the AR unit; the Yb–Yb distance is a parameter).
  * the Cd4 tetrahedron is disordered and not generated (reported separately).

``REFERENCES`` lists the bundled literature data (benchmarks/data). They are
read only by the validation functions, never by the generator.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

H = 0.5
TAU = (1 + 5 ** 0.5) / 2

DATA = Path(__file__).resolve().parent.parent / "benchmarks" / "data"
REFERENCES = {
    "YbCd6": dict(file="YbCd6.cif", order="1/1", anchor="Yb", species_map={},
                  source="ICSD 416810, Im-3, a = 15.567 Å"),
    "Ca13Cd76": dict(file="Ca13Cd76.cif", order="2/1", anchor="Ca", species_map={"Yb": "Ca"},
                     source="ICSD 411887 (Gómez & Lidin), Pa-3, a = 25.34 Å"),
}
PATCHES = {   # Yamada et al., PRB 94, 060103 (2016), supplement: 80 Å patches of i-R–Cd (same 6D model as i-YbCd)
    "DyCd": dict(atoms="rcd/dycd.cif", centres="rcd/dycd-centers.cif", a_ico=5.592),
    "GdCd": dict(atoms="rcd/gdcd.cif", centres="rcd/gdcd-centers.cif", a_ico=5.609),
    "TmCd": dict(atoms="rcd/tmcd.cif", centres="rcd/tmcd-centers.cif", a_ico=5.577),
}

# radial parameters of the off-lattice shells (units of a_R), from the Au–Al–Yb 1/1
R_DODECAHEDRON = 0.7266        # 3.83 Å at a_R = 5.271 Å
R_ICOSIDODECA_2F = 1.0947      # 5.77 Å
YB_PAIR = 0.627                # AR Yb–Yb distance / a_R (3.57 Å in Ca13Cd76)

# sub-orbit choices (T_h sub-orbits, see decoration.suborbits) that the
# approximants occupy; enumerated by `suborbits: enumerate` in screening runs
SUBORBITS_1_1 = {"M1": [[2]], "rth3": [[1]], "ido2": [[1]]}

# Environment rules of the shared Tsai cluster sites, found by recall checks against YbCd6 and
# Ca13Cd76 (both reproduced exactly with this one set). They are ONE option of the enumerated
# link conditions (`link: enumerate`), never imposed by default (recall first):
#   M1   displaced icosidodecahedron vertex: present iff c-linked neighbour on its 2nd-nearest 3-fold axis
#   rth3 RTH vertex on a 3-fold axis:        present iff NO c-linked neighbour along that axis
#   ido2 on-axis icosidodecahedron vertex:   present unless a displaced M1 vertex occupies that 2-fold axis
TSAI_RULES = dict(links={"M1": {"type": "c", "when": "present", "axis": 1},
                         "rth3": {"type": "c", "when": "absent"}},
                  yields={"ido2": ["M1"]})
RECALL_LINKS = {"M1": "enumerate", "rth3": "enumerate"}     # default: enumerate all conditions


def a_nd_from_cubic(a_cell: float, order: str) -> float:
    """a_nd giving a cubic p/q approximant of edge a_cell (edge ∝ q + pτ; 1/1 edge = 1.94656 a_nd)."""
    from .approximant import parse_order
    p, q = parse_order(order)
    return a_cell / (14.498 / 7.448) / ((q + p * TAU) / (1 + TAU))


def tsai_spec(a_nd: float, small: str = "Yb", large: str = "Cd", suborbits: Optional[Dict] = None,
              links: Optional[Dict] = RECALL_LINKS, yields: Optional[Dict] = TSAI_RULES["yields"],
              glue: bool = True, min_separation="recall", clear_radius: Optional[float] = None,
              orders: Sequence[str] = ("1/1",), variant_sampling: Optional[dict] = None,
              inner="recall") -> dict:
    """Recall-first Tsai decoration spec (defaults enumerate link conditions of M1/rth3 and both an
    uncut and a five-fold-cut centre OD). ``min_separation``: "recall" = [None, 1.8 a_R], a number,
    None (uncut) or a list."""
    a_R = a_nd / np.sqrt(2)
    if isinstance(min_separation, str) and min_separation == "recall":
        min_separation = [None, float(round(1.8 * a_R, 4))]
    sub = suborbits or {}
    shells = [
        dict(name="ico", offset=[0, 0, 0, 1, 0, 0], species=small),
        dict(name="M1", offset=[H, -H, H, -H, H, 0], species=large),
        dict(name="rthE", offset=[H, -H, 0, H, H, -H], species=large),
        dict(name="rth3", offset=[H, -H, H, H, H, H], species=large),
        dict(name="rth5", offset=[H, -H, H, H, H, -H], species=large),
        dict(name="dod", direction=[-H] * 5 + [H], radius=float(round(R_DODECAHEDRON * a_R, 4)), species=large),
        dict(name="ido2", direction=[1, -1, 0, 0, 0, 0], radius=float(round(R_ICOSIDODECA_2F * a_R, 4)), species=large),
    ]
    for sh in shells:
        if sh["name"] in sub and sub[sh["name"]] is not None:
            sh["suborbits"] = sub[sh["name"]]
        if links and sh["name"] in links and links[sh["name"]] is not None:
            sh["link"] = links[sh["name"]]
        if yields and sh["name"] in yields:
            sh["yields_to"] = yields[sh["name"]]
    types = {}
    if glue:
        types = {"V": {"species": large}, "E": {"species": large},
                 "C_prolate": {"species": None, "points": [
                     {"along": "long", "t": None, "species": small, "name": "AR_pair"}]}}
    if isinstance(inner, str) and inner == "recall":
        inner = dict(kind="tetrahedron", species=large, radius=[1.75], n_random=8,
                     orientations=["dodecahedral", "random"], patterns=["uniform", "independent"])
    cluster = dict(name="tsai", centre=[H] * 6, od="qc", requires=[[-H] * 5 + [H], [-H] * 6], species=None,
                   min_separation=min_separation,
                   clear_radius=float(clear_radius if clear_radius is not None else 1.25 * a_R), shells=shells)
    if inner:
        cluster["inner"] = inner
    dec = dict(mode="dual", types=types, clusters=[cluster])
    if variant_sampling:
        dec["variant_sampling"] = variant_sampling
    spec = dict(hyperlattice=dict(preset="icosahedral", centering="P", a_nd=float(a_nd)),
                decoration=dec,
                windows=dict(boundary="auto"), orders=list(orders))
    if glue:   # t is a fraction of the n-D long-diagonal vector: fix it from the physical pair distance
        from .hyperlattice import from_spec
        from .decoration import _diagonals, face_types
        lat = from_spec(spec["hyperlattice"])
        Pp = lat.E_par @ lat.basis
        I = face_types(lat)["C1"]["faces"][0]
        L = float(np.linalg.norm(Pp @ _diagonals(Pp, I, "long")[0]))
        types["C_prolate"]["points"][0]["t"] = float(round(YB_PAIR * a_R / 2 / L, 6))
    return spec


def build(spec: dict, order: str, shift: Optional[Sequence[float]] = None, cell: str = "conventional"):
    """Generate one approximant from the first decoration variant of ``spec``. Without ``shift`` the
    most symmetric non-singular shift (grid 1/4) with the most cluster centres is used (no data)."""
    from .io import load_spec
    S = load_spec(spec)
    return build_variant(S, S.groups, order, shift, cell)


def validate_reference(name: str, tol: float = 0.6, variants: str = "rules", **kw) -> dict:
    """Recall check against a bundled reference CIF (a_nd from its cell).

    variants="rules": only the TSAI_RULES variant (cut centre OD); "all": every variant of the
    recall-first spec (``tsai_spec`` defaults, overridable by **kw) is generated and the best match
    is returned together with the number of candidates. Returns the report of the best candidate
    (fewest missing + extra + duplicates) with ``n_candidates`` and ``variant``.
    """
    from .io import load_spec
    from .validate import compare_to_reference, load_reference
    r = REFERENCES[name]
    ref = load_reference(str(DATA / r["file"]))
    a_cell = float(np.cbrt(abs(np.linalg.det(ref.cell))))
    a_nd = a_nd_from_cubic(a_cell, r["order"])
    small = r["anchor"] if r["anchor"] != "Ca" else "Yb"
    if variants == "rules":
        kw = {**dict(links=TSAI_RULES["links"], yields=TSAI_RULES["yields"], inner=None,
                     min_separation=round(1.8 * a_nd / np.sqrt(2), 4)), **kw}
    kw.setdefault("inner", None)       # ordered-site comparison: the disordered tetrahedron is scored separately
    spec = tsai_spec(a_nd, small=small, orders=[r["order"]], **kw)
    S = load_spec(spec)
    best = None
    n = 0
    for label, choice, groups in S.variants:
        sub = {**spec}
        atoms, info = build_variant(S, groups, r["order"])
        n += 1
        rep = compare_to_reference(atoms, ref, anchor=r["anchor"], species_map=r["species_map"], tol=tol)
        rep.update(a_nd=a_nd, info=info, variant=label)
        score = (rep["n_ordered"] - rep["n_matched"]) + rep["n_extra"] + rep["n_duplicates"]
        if best is None or score < best[0]:
            best = (score, rep)
    rep = best[1]
    rep.update(n_candidates=n, n_impossible=len(S.impossible_variants), mismatch=best[0])
    return rep


def build_variant(S, groups, order: str, shift=None, cell: str = "conventional"):
    """``build`` for one decoration variant of an already loaded spec."""
    from .decoration import finalize
    from .generate import generate
    from .io import build_approximant, build_windows
    from .phason import desingularize, symmetric_shifts
    ap = build_approximant(S, order)
    sc = {g.scale_key: 1.0 for g in groups}
    sp = {g.name: g.species[0] for g in groups}
    cls, W, spm = build_windows(groups, ap.perp_map, sc, sp)
    if shift is None:
        cg = [g for g in groups if g.kind == "cluster_centre"]
        ccls, cW, csp = build_windows(cg, ap.perp_map, sc, {g.name: "X" for g in cg})
        cands = symmetric_shifts(ap, ccls, csp, cW, denominator=4) if ccls else []
        best = max(cands, key=lambda f: (f["point_group_order"], f["n_atoms"])) if cands else None
        shift = best["u"] if best is not None else np.zeros(3)
    u, _ = desingularize(ap, cls, spm, W, np.asarray(shift, float))
    atoms, info = generate(ap, cls, spm, W, shift=u, cell=cell)
    atoms, finfo = finalize(atoms, groups)
    info.update(finfo, shift_u=np.asarray(u).tolist())
    return atoms, info


def qc_limit_centres(patch: str = "DyCd", order: str = "5/3", min_separation: Optional[float] = None) -> dict:
    """Cluster-centre density and linkages: generated high-order approximant vs a published QC patch.

    The generated structure uses a_nd = √2 a_ico of the patch, so lengths are
    directly comparable. Only the centre OD is involved (fast).
    """
    from .validate import cluster_statistics, read_patch
    P = PATCHES[patch]
    C, _, _, _ = read_patch(str(DATA / P["centres"]))
    X, _, _, _ = read_patch(str(DATA / P["atoms"]))
    box = (X.min(0), X.max(0))
    ref = cluster_statistics(C, box=box, margin=8.0, r_max=16.0)
    a_nd = np.sqrt(2) * P["a_ico"]
    a_R = P["a_ico"]
    spec = dict(hyperlattice=dict(preset="icosahedral", centering="P", a_nd=a_nd),
                decoration=dict(types={}, clusters=[dict(
                    name="tsai", centre=[H] * 6, od="qc", requires=[[-H] * 5 + [H], [-H] * 6], species="Yb",
                    min_separation=min_separation if min_separation is not None else 1.8 * a_R)]))
    atoms, info = build(spec, order, cell="primitive")
    gen = cluster_statistics(atoms.positions, cell=np.array(atoms.cell), r_max=16.0)
    return dict(reference=ref, generated=gen, order=order, n_generated=len(atoms), shift_u=info["shift_u"])


def inner_recall(name: str, n_random: int = 16, radius: Optional[float] = None, tol: float = 0.8) -> dict:
    """Recall of the inner tetrahedron against the disordered (partially occupied) reference sites.

    Each tetrahedron option (10 dodecahedral + ``n_random`` seeded uniform rotations) is placed at
    every reference cluster centre (centroid of its 12 icosahedron atoms), in the reference frame
    found by aligning the TSAI_RULES structure; the score of an option is the largest distance of a
    vertex to the nearest disordered site. Returns the best score, the share of options within
    ``tol`` and the per-option scores.
    """
    from scipy.spatial.transform import Rotation
    from .decoration import T_UNIT, _dodecahedral_tetrahedra
    from .io import load_spec
    from .validate import compare_to_reference, load_reference
    r = REFERENCES[name]
    ref = load_reference(str(DATA / r["file"]))
    a_cell = float(np.cbrt(abs(np.linalg.det(ref.cell))))
    a_nd = a_nd_from_cubic(a_cell, r["order"])
    spec = tsai_spec(a_nd, small="Yb", orders=[r["order"]], links=TSAI_RULES["links"], yields=TSAI_RULES["yields"],
                     min_separation=float(round(1.8 * a_nd / np.sqrt(2), 4)), inner=None)
    S = load_spec(spec)
    atoms, _ = build_variant(S, S.groups, r["order"])
    op = np.array(compare_to_reference(atoms, ref, anchor=r["anchor"], species_map=r["species_map"])["op"])
    geo = [g for g in S.groups if g.kind == "cluster_centre"][0].info["link_geometry"]
    cell = ref.cell
    big = ref.frac[ref.species == r["anchor"]]
    dis = ref.frac[(ref.occupancy < 0.5) & (ref.species != r["anchor"])]
    # cluster centres: centroids of icosahedra (12 anchor atoms within 5.0-6.2 Å)
    centres = []
    D = lambda A, B: np.linalg.norm(((A[:, None] - B[None] + 0.5) % 1.0 - 0.5) @ cell, axis=2)
    grid = np.stack(np.meshgrid(*[np.arange(0, 1, 1 / 60)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cnt = ((D(grid, big) > 5.0) & (D(grid, big) < 6.2)).sum(1)
    for g in grid[cnt >= 12]:
        d = ((big - g + 0.5) % 1.0 - 0.5)
        idx = np.argsort(np.linalg.norm(d @ cell, axis=1))[:12]
        c = (g + d[idx].mean(0)) % 1.0
        if not centres or D(c[None], np.array(centres)).min() > 1.0:
            centres.append(c)
    centres = np.array(centres)
    rad = radius if radius is not None else float(np.median(D(centres, dis).min(0)[D(centres, dis).min(0) < 2.5]))
    opts = [("d", i, T) for i, T in enumerate(_dodecahedral_tetrahedra(geo["c"]))]
    opts += [("r", s, T_UNIT @ Rotation.random(random_state=s).as_matrix().T) for s in range(n_random)]
    scores = {}
    for kind, i, T in opts:
        Tr = (T @ op.T) * rad                                  # our frame -> reference frame (cubic op)
        worst = 0.0
        for c in centres:
            pts = (c + Tr @ np.linalg.inv(cell)) % 1.0
            worst = max(worst, float(D(pts, dis).min(1).max()))
        scores[f"{kind}{i}"] = round(worst, 3)
    vals = np.array(list(scores.values()))
    return dict(best=float(vals.min()), share_within=float(np.mean(vals < tol)), radius=rad,
                n_centres=len(centres), scores=scores)
