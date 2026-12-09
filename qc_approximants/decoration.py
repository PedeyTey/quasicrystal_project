"""Decorations: which basis positions of the n-D cell are occupied, and their occupation domains.

Two modes build the same internal objects (``SiteGroup``):

``legacy`` (``sites`` + ``windows`` in the spec)
    Each site has a canonical/sphere/custom window with a free scale. Windows
    of different sites are independent, so they can clash.

``dual`` (``decoration`` in the spec): occupation domains from the hyperlattice
    For a hypercubic P lattice, every k-face of the n-cube has a centre
    c_I = ½ Σ_{i∈I} e_i, and its *dual* face is the (n−k)-face spanned by the
    complementary axes. The occupation domain (OD) of c_I is the perpendicular
    projection of the dual face, the zonotope Σ_{j∉I} [−½, ½] perp(e_j). Then
    c_I + n is accepted exactly when the k-face of the canonical tiling with
    that centre exists, so the ODs of all classes describe *one* tiling: tile
    vertices (k = 0), edge midpoints (k = 1), face centres (k = 2), tile centres
    (k = 3) and so on up to k = d. Faces with k > d have flat dual faces and no
    atoms. Faces are grouped into *types* by their physical shape (k and the
    k-volume of the projected face); the symmetry-equivalent copies of a type
    share species and scale.

    Further classes, all derived from these ODs:
      * points: positions inside a tile type, at ±t along a diagonal (or along
        the edge for k = 1). Such a point exists iff its tile exists, so its OD
        is the tile's OD translated by perp(±t·d).
      * clusters: a centre position p plus ``requires`` (offsets whose points
        must all be present in the tiling). The centre OD is the intersection
        ⋂_v (W_{p+v} − perp(v)) (and the centre's own dual OD if p is a tiling
        point). ``shells`` are offsets w (expanded into their symmetry orbit);
        a shell atom at p + w exists iff its centre does, so its OD is the
        centre OD translated by perp(w). ``od: qc`` uses the quasicrystal's
        centre OD (unstrained) in every approximant instead of intersecting the
        approximant's strained ODs (``od: tiling``, default): the phason strain
        of low orders can make the tiling condition impossible (icosahedral
        1/1). ``clear_radius`` (Å) removes the
        tiling atoms (types and points) within that distance of a cluster
        centre, so the cluster's own shells replace the tiling inside it. An
        empty centre (species null) is generated as a ghost atom "X" and
        removed by ``finalize``.

    Scales must be ≤ 1. Shrinking a convex OD towards a point inside it gives a
    subset, and a subset of a clash-free decoration is clash-free (it only
    adds vacancies). Shell ODs follow the scale of their cluster centre.

Coincident atoms from different classes (e.g. a shell atom on a tile vertex)
are merged by ``generate`` keeping the first class: clusters (centres, then
shells), then points, then tile types.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .hyperlattice import HyperLattice
from .sites import SiteClass, sites_from_spec
from .symmetry import face_set, is_hypercubic, orbit, point_group, stabilizer
from .window import PolytopeWindow, Window, cut_slabs, intersect_polytopes, make_window, zonotope

LETTERS = {0: "V", 1: "E", 2: "F", 3: "C"}

# readable aliases for the presets (type names are otherwise V, E, F, C + rank)
ALIASES = {
    "icosahedral": {"C_prolate": "C1", "C_oblate": "C2"},
    "octagonal": {"F_square": "F1", "F_rhombus": "F2"},
    "fibonacci": {"E_long": "E1", "E_short": "E2"},
}


@dataclass
class SiteGroup:
    """One user-level entry: shares species choice and (via ``scale_key``) scale."""
    name: str
    species: List[Optional[str]]
    classes: List[SiteClass]
    build: Callable[[np.ndarray, float], Dict[str, Window]]   # (perp_map, scale) → {class name: OD}
    scale_key: str
    kind: str = "legacy"
    max_scale: Optional[float] = None                           # 1.0 for dual-derived ODs
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- legacy

def legacy_groups(sites_spec, n: int, shape: str) -> List[SiteGroup]:
    groups = []
    for s in sites_from_spec(sites_spec, n):
        def build(P, scale, _s=s):
            return {_s.name: make_window(shape, P, scale)}
        groups.append(SiteGroup(s.name, s.species, [s], build, s.name, "legacy"))
    return groups


# --------------------------------------------------------------------------- dual faces

def dual_od(perp_map: np.ndarray, face: Sequence[int]) -> Optional[PolytopeWindow]:
    """OD of the face centre c_I: Σ_{j∉I} [−½,½] perp(e_j). None if flat."""
    comp = [j for j in range(perp_map.shape[1]) if j not in set(face)]
    return zonotope(perp_map[:, comp]) if comp else None


def face_types(lattice: HyperLattice) -> Dict[str, Dict]:
    """Face types {name: {k, faces, measure, aliases}} for k = 0..d, from the hyperlattice.

    Faces are grouped by k and the k-volume of their physical projection. The
    names are V/E/F/C (k = 0..3; "k4", … beyond) plus a rank 1, 2, … by
    decreasing measure when a k has several types (e.g. icosahedral C1 =
    prolate, C2 = oblate rhombohedra).
    """
    if not is_hypercubic(lattice):
        raise NotImplementedError("dual-face ODs need a hypercubic lattice (basis ∝ identity)")
    if lattice.translations() and len(lattice.translations()) > 1:
        raise NotImplementedError("dual-face ODs are implemented for primitive (P) lattices only")
    Pp = lattice.E_par @ lattice.basis
    Pq = lattice.E_perp @ lattice.basis
    out: Dict[str, Dict] = {}
    for k in range(lattice.d + 1):
        groups: Dict[float, List[tuple]] = {}
        for I in itertools.combinations(range(lattice.n), k):
            if k and dual_od(Pq, I) is None:
                continue
            G = Pp[:, list(I)]
            meas = float(np.sqrt(abs(np.linalg.det(G.T @ G)))) if k else 1.0
            key = round(meas / lattice.basis[0, 0] ** k, 6)
            groups.setdefault(key, []).append(I)
        letter = LETTERS.get(k, f"k{k}")
        for rank, key in enumerate(sorted(groups, reverse=True), 1):
            name = letter if len(groups) == 1 else f"{letter}{rank}"
            out[name] = dict(k=k, faces=groups[key], measure=key * lattice.basis[0, 0] ** k)
    al = ALIASES.get(lattice.name.split("-")[0], {})
    for a, t in al.items():
        if t in out:
            out[t].setdefault("aliases", []).append(a)
    return out


def _resolve_type(name: str, types: Dict[str, Dict]) -> str:
    if name in types:
        return name
    for t, d in types.items():
        if name in d.get("aliases", []):
            return t
    raise ValueError(f"unknown face type {name!r}; available: "
                     + ", ".join(f"{t} ({'/'.join(d.get('aliases', []))})" if d.get("aliases") else t
                                 for t, d in types.items()))


def _face_pos(n: int, I) -> np.ndarray:
    p = np.zeros(n)
    p[list(I)] = 0.5
    return p


def _species_list(x) -> List[Optional[str]]:
    if x is None:
        return [None]
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _diagonals(Pp: np.ndarray, I, which: str) -> List[np.ndarray]:
    """n-D direction vectors of the chosen diagonal(s) of face I (signed sums of its axes)."""
    I = list(I)
    n = Pp.shape[1]
    if which == "edge":
        if len(I) != 1:
            raise ValueError("'along: edge' is for edge types (k = 1)")
    cands = []
    for signs in itertools.product((1, -1), repeat=len(I) - 1):
        v = np.zeros(n)
        v[I[0]] = 1
        for s, i in zip(signs, I[1:]):
            v[i] = s
        cands.append(v)
    if which == "edge":
        return cands
    L = np.array([np.linalg.norm(Pp @ v) for v in cands])
    pick = L.max() if which == "long" else L.min()
    if which not in ("long", "short"):
        raise ValueError(f"along must be long, short or edge, got {which!r}")
    return [v for v, l in zip(cands, L) if np.isclose(l, pick, rtol=1e-9)]


def dual_groups(lattice: HyperLattice, dec: dict, variant: Optional[dict] = None) -> List[SiteGroup]:
    """SiteGroups for ``decoration: {mode: dual, types: …, clusters: …}``."""
    tk = (lattice.E_par.tobytes(), lattice.E_perp.tobytes(), lattice.basis.tobytes())
    if tk not in _TYPES_CACHE:
        _TYPES_CACHE[tk] = face_types(lattice)
    types = _TYPES_CACHE[tk]
    n = lattice.n
    Pp = lattice.E_par @ lattice.basis
    type_groups, point_groups, cluster_groups = [], [], []

    for raw_name, entry in (dec.get("types") or {}).items():
        entry = entry if isinstance(entry, dict) else {"species": entry}
        t = _resolve_type(raw_name, types)
        faces = types[t]["faces"]
        tag = raw_name
        # the tile/face centres themselves
        classes = [SiteClass(f"{tag}[{''.join(map(str, I)) or '-'}]", _face_pos(n, I), "X") for I in faces]

        def build(P, scale, _faces=faces, _classes=classes):
            out = {}
            for I, c in zip(_faces, _classes):
                w = dual_od(P, I) if I else zonotope(P)
                if w is not None:
                    out[c.name] = w.scaled(scale)
            return out
        sp = _species_list(entry.get("species"))
        type_groups.append(SiteGroup(tag, sp, classes, build, tag, "type", 1.0,
                                     dict(type=t, k=types[t]["k"], copies=len(faces))))

        for j, pt in enumerate(entry.get("points") or []):
            along = pt.get("along", "edge" if types[t]["k"] == 1 else "long")
            tt = float(pt["t"])
            pclasses, specs = [], []
            for I in faces:
                for d in _diagonals(Pp, I, along):
                    for sgn in (1, -1):
                        delta = sgn * tt * d
                        name = f"{tag}.{j}[{''.join(map(str, I))}{'+' if sgn > 0 else '-'}{len(pclasses)}]"
                        pclasses.append(SiteClass(name, _face_pos(n, I) + delta, "X"))
                        specs.append((I, delta))

            def pbuild(P, scale, _specs=specs, _classes=pclasses):
                out = {}
                for (I, delta), c in zip(_specs, _classes):
                    w = dual_od(P, I)
                    if w is not None:
                        out[c.name] = w.scaled(scale).translated(P @ delta)
                return out
            key = pt.get("name", f"{tag}.{j}")
            point_groups.append(SiteGroup(key, _species_list(pt.get("species")), pclasses, pbuild, key,
                                          "point", 1.0, dict(type=t, along=along, t=tt)))

    for ci, cl in enumerate(dec.get("clusters") or []):
        cname = cl.get("name", f"cluster{ci}")
        H = _subgroup_from_spec(dec, lattice) if variant else None
        cluster_groups += cluster_site_groups(lattice, cl, types, ci, (variant or {}).get(cname), H)
    return cluster_groups + point_groups + type_groups


# --------------------------------------------------------------------------- clusters

def cluster_centre_od(P: np.ndarray, centre: np.ndarray, required: np.ndarray) -> PolytopeWindow:
    """⋂_v (W_{centre+v} − perp(v)) ∩ W_centre (if the centre is a tiling point)."""
    wins, offs = [], []
    I0 = face_set(centre)
    d = P.shape[1] - P.shape[0]
    if I0 is not None and len(I0) <= d:
        w0 = dual_od(P, I0) if I0 else zonotope(P)
        if w0 is not None:
            wins.append(w0)
            offs.append(np.zeros(P.shape[0]))
    for v in required:
        I = face_set(centre + v)
        if I is None or len(I) > d:
            raise ValueError(f"required offset {v.tolist()} does not land on a tiling point (k ≤ {d})")
        w = dual_od(P, I) if I else zonotope(P)
        if w is None:
            return None                                   # that tile type is absent in this approximant
        wins.append(w)
        offs.append(-(P @ v))
    if not wins:
        raise ValueError("a cluster needs 'requires' offsets or a centre on a tiling point")
    W = intersect_polytopes(wins, offs)
    if W is None:
        return None
    W.center = W.vertices.mean(0)
    return W


def cubic_subgroup(lattice: HyperLattice, axes: Optional[np.ndarray] = None) -> np.ndarray:
    """Elements of the n-D point group whose physical action maps the set {±a_i} to itself.

    ``axes`` are the physical cell vectors of an approximant (rows); default:
    the icosahedral cubic approximant axes (the 2-fold axes x, y, z), which all
    cubic orders share. For the icosahedral preset this is T_h (m-3, order 24).
    """
    key = (lattice.E_par.tobytes(), lattice.basis.tobytes(), None if axes is None else np.asarray(axes).tobytes())
    if key in _H_CACHE:
        return _H_CACHE[key]
    G = point_group(lattice)
    Pp = lattice.E_par @ lattice.basis
    if axes is None:
        from .approximant import icosahedral_cubic_vectors
        axes = (Pp @ icosahedral_cubic_vectors(1, 1)).T
    a = np.asarray(axes, float)
    a = a / np.linalg.norm(a, axis=1)[:, None]
    A = np.vstack([a, -a])
    keep = []
    for R in G:
        Rp = Pp @ R @ np.linalg.pinv(Pp)                 # physical rotation
        img = A @ Rp.T
        keep.append(all(np.min(np.linalg.norm(A - x, axis=1)) < 1e-6 for x in img))
    _H_CACHE[key] = G[np.array(keep)]
    return _H_CACHE[key]


_H_CACHE: dict = {}
_OD_CACHE: dict = {}
_CUT_CACHE: dict = {}
_TYPES_CACHE: dict = {}


def suborbits(orbit_vectors: np.ndarray, H: np.ndarray) -> List[np.ndarray]:
    """Split a G-orbit (rows) into H-orbits; returns index arrays (deterministic order)."""
    key = {tuple(np.round(v, 9)): i for i, v in enumerate(orbit_vectors)}
    left, out = set(range(len(orbit_vectors))), []
    while left:
        i = min(left)
        imgs = np.einsum("gij,j->gi", H, orbit_vectors[i])
        idx = sorted({key[tuple(np.round(x, 9))] for x in imgs})
        out.append(np.array(idx))
        left -= set(idx)
    return out


def _shell_offset(lattice: HyperLattice, sh: dict, radius: Optional[float]) -> np.ndarray:
    """n-D offset of a shell: a lattice ``offset``, or ``direction`` (n-D axis) rescaled to ``radius`` (Å).

    Only the physical part of a shell offset matters: its perpendicular part
    translates the shell OD by the same amount it moves the acceptance test, so
    an off-lattice offset t·v (any real t) is as valid as a lattice one. A
    ``radius`` with an ``offset`` rescales that lattice offset (off-lattice
    shell on the same axis).
    """
    Pp = lattice.E_par @ lattice.basis
    v = np.asarray(sh.get("offset", sh.get("direction")), float)
    if radius is None:
        if "offset" not in sh:
            raise ValueError("a shell with 'direction' needs a 'radius' (Å)")
        return v
    r0 = float(np.linalg.norm(Pp @ v))
    if r0 < 1e-12:
        raise ValueError(f"shell direction {v.tolist()} has no physical component")
    return v * (float(radius) / r0)


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def shell_choices(lattice: HyperLattice, cl: dict, H: Optional[np.ndarray] = None) -> List[Dict[str, tuple]]:
    """All variant choices of one cluster: {shell name: (radius, sub-orbit indices, link condition)}.

    Per shell: ``link`` (None, {type: b|c, when: present|absent}, a list, or
    ``enumerate`` = always/b±/c±; see ``apply_link_conditions``), ``radius``
    (scalar or list → enumerated) and ``suborbits``:
    ``all`` (default; the full orbit under the centre's stabilizer),
    ``enumerate`` (every union of 1 … ``max_suborbits`` sub-orbits under the
    approximant subgroup H, plus ``all`` unless ``include_all: false``), or an
    explicit list of index lists. Joint choices related by an element of G
    that normalises H (which permutes the sub-orbits of all shells at once)
    give the same structure up to rotation and are kept once.
    """
    names, per_shell, canon = _cluster_axes(lattice, cl, H)
    seen, out = set(), []
    for choice in itertools.product(*per_shell):
        c = canon(choice)
        if c in seen:
            continue
        seen.add(c)
        out.append(dict(zip(names, choice)))
    return out


def _radii(x) -> list:
    """Shell radius option(s): None, a number, a list, or {range: [lo, hi], n: k} (k evenly spaced)."""
    if x is None:
        return [None]
    if isinstance(x, dict):
        lo, hi = x["range"]
        return [round(float(r), 4) for r in np.linspace(float(lo), float(hi), int(x.get("n", 3)))]
    return [float(r) for r in _as_list(x)]


def _cluster_axes(lattice: HyperLattice, cl: dict, H: Optional[np.ndarray] = None):
    """(shell names, option list per shell, canon) for one cluster; canon maps a joint choice to a
    representative under the normaliser of H (choices related by it give rotated copies)."""
    p = np.asarray(cl["centre"], float)
    G = stabilizer(point_group(lattice), p)
    if H is None:
        H = cubic_subgroup(lattice)
    Hs = _intersect(G, H)
    names, per_shell, orbs, subs = [], [], [], []
    for j, sh in enumerate(cl.get("shells") or []):
        nm = str(sh.get("name", j))
        radii = _radii(sh.get("radius"))
        mode = sh.get("suborbits", "all")
        w = _shell_offset(lattice, sh, radii[0])
        O = orbit(G, w)
        so = suborbits(O, Hs) if mode != "all" else [np.arange(len(O))]
        if mode == "all":
            sets = [None]
        elif mode == "enumerate":
            m = int(sh.get("max_suborbits", 1))
            sets = [tuple(c) for k in range(1, min(m, len(so)) + 1)
                    for c in itertools.combinations(range(len(so)), k)]
            if sh.get("include_all", True) and len(so) > 1:
                sets.append(None)
        else:
            sets = [tuple(int(i) for i in c) for c in mode]
        links = _link_options(sh.get("link"))
        names.append(nm)
        per_shell.append([(r, s, l) for r in radii for s in sets for l in links])
        orbs.append(O)
        subs.append(so)

    # normaliser of H in G: permutes the sub-orbits of every shell simultaneously
    norm = [R for R in G if _normalises(R, Hs)]
    perms = []
    for R in norm:
        pr = []
        for O, so in zip(orbs, subs):
            key = {tuple(np.round(v, 9)): i for i, v in enumerate(O)}
            where = {i: k for k, idx in enumerate(so) for i in idx}
            pr.append({k: where[key[tuple(np.round(R @ O[idx[0]], 9))]] for k, idx in enumerate(so)})
        perms.append(pr)

    def canon(choice):
        best = None
        for pr in perms:
            img = tuple((r, None if s is None else tuple(sorted(pm[i] for i in s)), l)
                        for (r, s, l), pm in zip(choice, pr))
            best = img if best is None or str(img) < str(best) else best
        return best

    def canon_or_self(choice):
        return canon(tuple(choice)) if perms else tuple(choice)
    return names, per_shell, canon_or_self


def _intersect(G, H):
    hk = {R.tobytes() for R in H}
    return np.array([R for R in G if R.tobytes() in hk])


def _normalises(R, H):
    hk = {np.round(h, 9).tobytes() for h in H}
    Ri = R.T                                              # signed permutation: inverse = transpose
    return all(np.round(R @ h @ Ri, 9).tobytes() in hk for h in H)


def separation_cut(W: PolytopeWindow, perp_map: np.ndarray, par_map: np.ndarray, min_separation: float,
                   max_coeff: int = 2) -> Optional[PolytopeWindow]:
    """Cut a cluster-centre OD so that no two centres are closer than ``min_separation`` (Å).

    Two centres p + n and p + n + v (v integer) coexist iff both perp
    coordinates lie in W, i.e. W ∩ (W − perp v) ≠ ∅. For every such v with
    |par v| < min_separation the OD is cut by the slab |n·(y − c)| ≤ |perp v|/2
    (n = perp v/|perp v|, c = the OD centre): a pair separated by perp v cannot
    lie strictly inside such a slab, and this is the smallest cut that keeps
    the OD's point symmetry. For the icosahedral Tsai centre OD (RT/τ²) and
    min_separation between a_R and the 3-fold c-linkage, only the 12 five-fold
    vectors (|par v| = a_R) are cut: these are the "five-fold tips cut away"
    of Henley's 12-fold sphere-packing OD used by Takakura et al. (2007).
    """
    k = (perp_map.tobytes(), W.vertices.tobytes(), float(min_separation))
    if k in _CUT_CACHE:
        return _CUT_CACHE[k]
    diam = float(np.max(np.linalg.norm(W.vertices[:, None] - W.vertices[None], axis=2)))
    normals, widths, cut = [], [], []
    n = perp_map.shape[1]
    for v in itertools.product(range(-max_coeff, max_coeff + 1), repeat=n):
        v = np.array(v, float)
        r = float(np.linalg.norm(par_map @ v))
        if not (1e-9 < r < min_separation):
            continue
        q = perp_map @ v
        lq = float(np.linalg.norm(q))
        if lq >= diam:
            continue
        if intersect_polytopes([W, W], [np.zeros(len(q)), q]) is None:
            continue
        normals.append(q)
        widths.append(lq / 2)
        cut.append(round(r, 3))
    out = cut_slabs(W, normals, widths) if normals else W
    if out is not None:
        out.center = W.center
        out.info_cut = sorted(set(cut))
    _CUT_CACHE[k] = out
    return out


def cluster_site_groups(lattice: HyperLattice, cl: dict, types, index: int,
                        choice: Optional[Dict[str, tuple]] = None, H: Optional[np.ndarray] = None) -> List[SiteGroup]:
    n = lattice.n
    name = cl.get("name", f"cluster{index}")
    p = np.asarray(cl["centre"], float)
    G = stabilizer(point_group(lattice), p)
    req = [orbit(G, r) for r in (cl.get("requires") or [])]
    required = np.vstack(req) if req else np.zeros((0, n))

    mode = cl.get("od", "tiling")
    if mode not in ("tiling", "qc"):
        raise ValueError(f"cluster od must be 'tiling' or 'qc', got {mode!r}")
    ms = cl.get("min_separation", 0.0)
    if choice is not None and MIN_SEP_KEY in choice:
        ms = choice[MIN_SEP_KEY]
    elif isinstance(ms, (list, tuple)):
        ms = ms[0]
    min_sep = float(ms or 0.0)
    Pp_all = lattice.E_par @ lattice.basis
    W_qc = None
    if mode == "qc":
        k = ((lattice.E_perp @ lattice.basis).tobytes(), p.tobytes(), required.tobytes())
        if k not in _OD_CACHE:
            _OD_CACHE[k] = cluster_centre_od(lattice.E_perp @ lattice.basis, p, required)
        W_qc = _OD_CACHE[k]

    def centre_od(P, scale):
        # tiling: intersection with this approximant's (strained) ODs → every
        #         required tiling point is present (exact, but rare in low orders)
        # qc:     the quasicrystal's centre OD used unchanged → QC cluster density
        #         in every approximant; required points are then not guaranteed,
        #         so the cluster's own shells should contain them
        W = cluster_centre_od(P, p, required) if mode == "tiling" else W_qc
        if W is not None and min_sep:
            W = separation_cut(W, P, Pp_all, min_sep)
        return None if W is None else W.scaled(scale)

    groups = []
    cc = SiteClass(f"{name}.centre", p, "X")
    groups.append(SiteGroup(f"{name}.centre", _species_list(cl.get("species")), [cc],
                            lambda P, s: ({cc.name: w} if (w := centre_od(P, s)) is not None else {}),
                            name, "cluster_centre", 1.0,
                            dict(n_required=len(required), centre=p.tolist(), cluster=name, od=mode,
                                 min_separation=min_sep, link_geometry=_link_geometry(lattice, G),
                                 inner=(choice or {}).get(INNER_KEY, (_inner_options(cl) or [None])[0]),
                                 inner_species=(cl.get("inner") or {}).get("species", "Cd"),
                                 clear_radius=float(cl.get("clear_radius", 0.0)),
                                 centre_od=centre_od)))
    Hs = None
    Pp = lattice.E_par @ lattice.basis
    for j, sh in enumerate(cl.get("shells") or []):
        sname = str(sh.get("name", j))
        ch = tuple((choice or {}).get(sname, (None, None, None)))
        radius, subset, link = (ch + (None,))[:3]
        if link is None and sh.get("link") not in (None, "enumerate"):
            link = _link_options(sh["link"])[0]
        if radius is None and sh.get("radius") is not None:
            radius = _radii(sh["radius"])[0]
        w0 = _shell_offset(lattice, sh, radius)
        offs = orbit(G, w0)
        if subset is not None:
            if Hs is None:
                Hs = _intersect(G, cubic_subgroup(lattice) if H is None else H)
            so = suborbits(offs, Hs)
            offs = offs[np.sort(np.concatenate([so[i] for i in subset]))]
        classes = [SiteClass(f"{name}.{sname}[{m}]", p + w, "X") for m, w in enumerate(offs)]

        restrict = bool(sh.get("tiling", False))

        def sbuild(P, scale, _offs=offs, _classes=classes, _restrict=restrict):
            W = centre_od(P, scale)
            if W is None:
                return {}
            out = {}
            for w, c in zip(_offs, _classes):
                Ws = W.translated(P @ w)
                if _restrict:
                    # the shell atom must also be a point of the tiling: ∩ dual OD of its face type
                    I = face_set(p + w)
                    d = P.shape[1] - P.shape[0]
                    if I is None or len(I) > d:
                        raise ValueError(f"shell offset {w.tolist()} is not a tiling point; drop 'tiling: true'")
                    Wt = dual_od(P, I) if I else zonotope(P)
                    Ws = None if Wt is None else intersect_polytopes([Ws, Wt], center=Ws.center)
                if Ws is not None:
                    out[c.name] = Ws
            return out
        # composition axis: species chosen independently per T_h sub-orbit (ordered chemical decoration)
        parts = [np.arange(len(offs))]
        if sh.get("species_by_suborbit"):
            if Hs is None:
                Hs = _intersect(G, cubic_subgroup(lattice) if H is None else H)
            parts = suborbits(offs, Hs)
        for k, idx in enumerate(parts):
            gname = f"{name}.{sname}" + (f"#{k}" if len(parts) > 1 else "")
            sub_offs = offs[idx]
            sub_cls = [classes[i] for i in idx]

            def pbuild(P, scale, _full=sbuild, _names={c.name for c in sub_cls}):
                return {n: w for n, w in _full(P, scale).items() if n in _names}
            groups.append(SiteGroup(gname, _species_list(sh.get("species")), sub_cls,
                                    pbuild if len(parts) > 1 else sbuild, name, "cluster_shell", 1.0,
                                    dict(multiplicity=len(sub_offs), radius=float(np.linalg.norm(Pp @ offs[0])),
                                         suborbits=None if subset is None else list(subset),
                                         off_lattice=face_set(p + w0) is None, link=link, cluster=name,
                                         shell_label=f"{name}.{sname}",
                                         yields_to=[f"{name}.{y}" for y in _as_list(sh.get("yields_to") or [])],
                                         yield_radius=float(sh.get("yield_radius", 1.5)),
                                         par_offsets=sub_offs @ Pp.T)))
    return groups


LINK_OPTIONS = [None, ("b", "present"), ("b", "absent"), ("c", "present"), ("c", "absent"),
                ("c", "present", 1), ("c", "absent", 1)]
B_LINK, C_LINK = 2.7528, 2.3840          # b- (2-fold) and c- (3-fold) cluster linkages in units of a_R


def _link_options(spec) -> list:
    """Shell link conditions: None (always), "enumerate" (all five), {type, when} or a list of them."""
    if spec is None:
        return [None]
    if spec == "enumerate":
        return list(LINK_OPTIONS)
    items = spec if isinstance(spec, list) else [spec]
    out = []
    for it in items:
        if it in (None, "always"):
            out.append(None)
            continue
        t, w, k = it["type"], it.get("when", "present"), int(it.get("axis", 0))
        if t not in ("b", "c") or w not in ("present", "absent"):
            raise ValueError(f"link must be {{type: b|c, when: present|absent, axis: 0|1}}, got {it!r}")
        out.append((t, w) if k == 0 else (t, w, k))
    return out


def _link_geometry(lattice: HyperLattice, G: np.ndarray) -> dict:
    """Physical unit vectors of the 2-fold (b) and 3-fold (c) axes and the linkage lengths (Å)."""
    Pp = lattice.E_par @ lattice.basis
    a_R = float(np.linalg.norm(Pp[:, 0]))
    def axes(v):
        X = orbit(G, v) @ Pp.T
        return X / np.linalg.norm(X, axis=1)[:, None]
    if lattice.n != 6:
        return {}
    return dict(b=axes([1, -1, 0, 0, 0, 0]), c=axes([-0.5] * 5 + [0.5]), len_b=B_LINK * a_R, len_c=C_LINK * a_R)


def _centre_neighbours(atoms, ci, cutoff: float) -> dict:
    """{centre index: vectors (all periodic images) to the other centres within cutoff}.

    Built on a structure holding only the centres, so a long cutoff stays cheap (the full
    structure with a 17 Å cutoff dominated ``finalize``)."""
    from ase import Atoms
    from ase.neighborlist import neighbor_list
    if not len(ci):
        return {}
    sub = Atoms(["X"] * len(ci), positions=atoms.positions[ci], cell=atoms.cell, pbc=atoms.pbc)
    I, D = neighbor_list("iD", sub, cutoff)
    return {int(c): D[I == k] for k, c in enumerate(ci)}


def _within_of(atoms, ci, r: float) -> np.ndarray:
    """Mask of atoms within r (periodic) of any of the atoms ``ci``."""
    from scipy.spatial import cKDTree
    out = np.zeros(len(atoms), bool)
    if not len(ci) or not len(atoms):
        return out
    frac = atoms.get_scaled_positions() % 1.0
    cell = np.array(atoms.cell)
    # periodic images of the centres that can reach the cell
    reps = [np.ceil(r / (abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3]))))
            for k in range(3)]
    shifts = np.array(np.meshgrid(*[np.arange(-int(n), int(n) + 1) for n in reps], indexing="ij")).reshape(3, -1).T
    C = ((frac[ci][:, None, :] + shifts[None]) .reshape(-1, 3)) @ cell
    tree = cKDTree(C)
    d, _ = tree.query(frac @ cell, distance_upper_bound=r)
    return d < r


def apply_link_conditions(atoms, groups: List[SiteGroup], tol_len: float = 0.06, tol_deg: float = 12.0,
                          tol_pos: float = 0.05):
    """Remove conditioned shell atoms that no cluster claims.

    A shell atom with condition (type t ∈ {b, c}, when, axis rank k) is kept
    for a cluster iff that cluster has (when = present) or lacks (absent) a
    t-linked neighbour centre along its k-th nearest t-axis (2-fold for b,
    3-fold for c) as seen from the atom's direction. This is equivalent to
    intersecting the shell OD with the centre OD translated by the link vector
    (present) or removing that intersection (absent).

    Claims are found in physical space: every centre (ghost atom) + every
    shell offset par(w) of every shell of the cluster is matched to an atom
    (periodic, all images). An atom is kept if *any* claim keeps it (an
    unconditioned shell always does), so sites shared by several clusters or
    shells (merged by ``generate``) are handled correctly. Returns (remove
    mask, removed count per shell group).
    """
    from ase.neighborlist import neighbor_list
    from scipy.spatial import cKDTree
    labels = np.asarray(atoms.arrays["site_class"])
    cell = np.array(atoms.cell)
    inv = np.linalg.inv(cell)
    frac = atoms.get_scaled_positions() % 1.0
    tree = cKDTree(frac, boxsize=1.0 + 1e-12)
    tol_f = tol_pos / float(np.min(atoms.cell.lengths()))
    remove = np.zeros(len(atoms), bool)
    counts = {}
    for gc in groups:
        if gc.kind != "cluster_centre":
            continue
        name = gc.info["cluster"]
        geo = gc.info.get("link_geometry") or {}
        shells = [g for g in groups if g.kind == "cluster_shell" and g.info.get("cluster") == name
                  and any(s is not None for s in g.species)]
        if not geo or not any(g.info.get("link") is not None for g in shells):
            continue
        ci = np.where(labels == f"{name}.centre")[0]
        nbr = _centre_neighbours(atoms, ci, 1.08 * geo["len_b"])

        def linked(c, u, cond):
            t, when, rank = (tuple(cond) + (0,))[:3]
            L, axes = geo[f"len_{t}"], geo[t]
            ax = axes[np.argsort(-(axes @ u))[rank]]
            V = nbr[c]
            if not len(V):
                return when == "absent"
            r = np.linalg.norm(V, axis=1)
            hit = (np.abs(r - L) < tol_len * L) & ((V @ ax) / np.maximum(r, 1e-9) > np.cos(np.radians(tol_deg)))
            return bool(hit.any()) == (when == "present")

        keep_claim = np.zeros(len(atoms), bool)
        claimed = np.zeros(len(atoms), bool)
        for g in shells:
            cond = g.info.get("link")
            par = g.info.get("par_offsets")
            if par is None:
                continue
            for c in ci:
                pts = (atoms.positions[c] + par) @ inv % 1.0
                dist, idx = tree.query(pts, distance_upper_bound=tol_f)
                for u, dd, a in zip(par, dist, idx):
                    if not np.isfinite(dd):
                        continue
                    claimed[a] = True
                    if not keep_claim[a] and (cond is None or linked(c, u / np.linalg.norm(u), cond)):
                        keep_claim[a] = True
        conditioned = np.zeros(len(atoms), bool)
        for g in shells:
            if g.info.get("link") is not None:
                m = np.isin(labels, [c.name for c in g.classes])
                conditioned |= m
        drop = conditioned & claimed & ~keep_claim
        for g in shells:
            if g.info.get("link") is not None:
                counts[g.name] = int((drop & np.isin(labels, [c.name for c in g.classes])).sum())
        remove |= drop
    return remove, counts


def apply_yields(atoms, groups: List[SiteGroup]):
    """Shell priority: an atom of a shell with ``yields_to: [other shells]`` is removed when a
    (kept) atom of one of those shells lies within ``yield_radius`` (Å). Used for alternative
    positions of one site, e.g. an icosidodecahedron vertex either on its 2-fold axis
    (yields) or displaced by a c-linkage (M1); exactly one of them then exists."""
    from ase.neighborlist import neighbor_list
    labels = np.asarray(atoms.arrays["site_class"])
    group_of = np.array([s.split("[")[0] for s in labels])
    remove = np.zeros(len(atoms), bool)
    counts = {}
    for g in groups:
        ys = g.info.get("yields_to") if g.kind == "cluster_shell" else None
        if not ys:
            continue
        r = g.info.get("yield_radius", 1.5)
        mine = group_of == g.info.get("shell_label", g.name)
        strong = np.isin(group_of, ys)
        i, j = neighbor_list("ij", atoms, r)
        hit = mine[i] & strong[j]
        remove[i[hit]] = True
        counts[g.name] = int(len(np.unique(i[hit])))
    return remove, counts


MIN_SEP_KEY = "__min_separation"
INNER_KEY = "__inner"
T_UNIT = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)


def _inner_options(cl: dict) -> list:
    """Options of the inner (symmetry-breaking) unit of a cluster, e.g. the Tsai Cd4 tetrahedron.

    ``inner: {kind: tetrahedron, species, radius (number | list | {range, n}),
    orientations: [dodecahedral, random], n_random: 8, patterns: [uniform, independent],
    include_empty: true}``. Options: None (empty cluster centre), ("dodecahedral", i) for the
    10 regular tetrahedra inscribed in the 3-fold (dodecahedron) directions (the two
    cube-aligned ones included), and ("random", seed, pattern): a seeded uniform rotation,
    the same for every cluster (uniform) or drawn per cluster (independent). The real unit is
    orientationally disordered and off the symmetry axes (YbCd6: 12 refined sites at 1.73 Å,
    11–15° from 5-fold axes), so random orientations are part of the recall set.
    """
    spec = cl.get("inner")
    if not spec:
        return []
    if spec.get("kind", "tetrahedron") != "tetrahedron":
        raise ValueError("inner.kind must be 'tetrahedron'")
    radii = _radii(spec.get("radius", 1.75))
    kinds = spec.get("orientations", ["dodecahedral", "random"])
    pats = spec.get("patterns", ["uniform", "independent"])
    out = [None] if spec.get("include_empty", True) else []
    for r in radii:
        if "dodecahedral" in kinds:
            out += [(r, "dodecahedral", i) for i in range(10)]
        if "random" in kinds:
            out += [(r, "random", s, p) for p in pats for s in range(int(spec.get("n_random", 8)))]
    return out


def _dodecahedral_tetrahedra(axes3: np.ndarray) -> List[np.ndarray]:
    ang = axes3 @ axes3.T
    out = []
    for q in itertools.combinations(range(len(axes3)), 4):
        if all(abs(ang[a, b] + 1 / 3) < 1e-6 for a, b in itertools.combinations(q, 2)):
            out.append(axes3[list(q)])
    return out


def add_inner_units(atoms, groups: List[SiteGroup]):
    """Insert the inner unit (tetrahedron) of every cluster at its (ghost) centre. Returns (atoms, n)."""
    from ase import Atoms
    from scipy.spatial.transform import Rotation
    labels = np.asarray(atoms.arrays["site_class"])
    added = 0
    for g in groups:
        opt = g.info.get("inner") if g.kind == "cluster_centre" else None
        if not opt:
            continue
        name, sp = g.info["cluster"], g.info["inner_species"]
        ci = np.where(labels == f"{name}.centre")[0]
        if not len(ci):
            continue
        # deterministic cluster order (by position) for independent random patterns
        ci = ci[np.lexsort(np.round(atoms.positions[ci], 3).T[::-1])]
        r, mode = opt[0], opt[1]
        if mode == "dodecahedral":
            T = _dodecahedral_tetrahedra(g.info["link_geometry"]["c"])[opt[2]]
            dirs = [T] * len(ci)
        else:
            seed, pattern = opt[2], opt[3]
            if pattern == "uniform":
                R = Rotation.random(random_state=seed).as_matrix()
                dirs = [T_UNIT @ R.T] * len(ci)
            else:
                Rs = Rotation.random(len(ci), random_state=seed).as_matrix()
                dirs = [T_UNIT @ R.T for R in np.atleast_3d(Rs).reshape(-1, 3, 3)]
        pos = np.vstack([atoms.positions[c] + r * T for c, T in zip(ci, dirs)])
        new = Atoms([sp] * len(pos), positions=pos, cell=atoms.cell, pbc=atoms.pbc)
        new.new_array("site_class", np.array([f"{name}.inner[{k}]" for k in range(len(pos))], dtype="<U48"))
        if "nd_coords" in atoms.arrays:
            new.new_array("nd_coords", np.full((len(pos), atoms.arrays["nd_coords"].shape[1]), np.nan))
        atoms = atoms + new
        added += len(pos)
    return atoms, added


def variants_from_spec(raw: dict, lattice: HyperLattice) -> List[Dict[str, Dict[str, tuple]]]:
    """Decoration variants: list of {cluster: {shell: (radius, suborbits, link), MIN_SEP_KEY: value}}.

    Variant axes (recall first: every uncertain choice, including the permissive option):
    per shell its radius / sub-orbit / link options (``_cluster_axes``) and per cluster
    ``min_separation`` (a number or a list; null = uncut centre OD).

    ``decoration.variant_sampling: {max, method: exhaustive|stratified, seed, min_per_option}``
    caps the count: the full product is used when it has ≤ max members (or method is
    exhaustive); otherwise a stratified sample in which every option of every axis
    appears at least ``min_per_option`` times (coverage first), filled up randomly to max.
    """
    dec = raw.get("decoration") or {}
    cls = dec.get("clusters") or []
    if not cls:
        return [{}]
    H = _subgroup_from_spec(dec, lattice)
    axes, canons, names = [], [], []        # axes: (cluster index, key, options)
    for i, cl in enumerate(cls):
        cname = cl.get("name", f"cluster{i}")
        names.append(cname)
        snames, per_shell, canon = _cluster_axes(lattice, cl, H)
        canons.append((snames, canon))
        for sn, opts in zip(snames, per_shell):
            axes.append((i, sn, opts))
        inner = _inner_options(cl)
        if inner:
            axes.append((i, INNER_KEY, inner))
        ms = cl.get("min_separation")
        if isinstance(ms, (list, tuple)):
            axes.append((i, MIN_SEP_KEY, [None if m is None else float(m) for m in ms]))

    def build(idx):
        v = {n: {} for n in names}
        for (i, key, opts), k in zip(axes, idx):
            v[names[i]][key] = opts[k]
        return v

    def key_of(v):
        parts = []
        for (snames, canon), n in zip(canons, names):
            parts.append(canon([v[n][s] for s in snames]))
            parts.append(v[n].get(MIN_SEP_KEY, "-"))
            parts.append(v[n].get(INNER_KEY, "-"))
        return str(parts)

    sizes = [len(o) for _, _, o in axes]
    total = int(np.prod(sizes)) if sizes else 1
    vs = dec.get("variant_sampling") or {}
    cap = int(vs.get("max", 0)) or total
    method = vs.get("method", "stratified")
    seen, out = set(), []

    def add(idx):
        v = build(idx)
        k = key_of(v)
        if k not in seen:
            seen.add(k)
            out.append(v)

    if method == "exhaustive" or total <= cap:
        for idx in itertools.product(*[range(s) for s in sizes]):
            add(idx)
        return out
    rng = np.random.default_rng(int(vs.get("seed", 0)))
    m = int(vs.get("min_per_option", 1))
    # coverage, all axes at once: variant j takes option perm_a[j mod size_a] of every axis a, so every
    # option appears ≥ m times after max(sizes)·m variants (not sum(sizes)·m); max stays a hard cap
    perms = [rng.permutation(s) for s in sizes]
    n_cov = max(sizes) * m
    if n_cov > cap:
        import warnings
        warnings.warn(f"variant_sampling.max = {cap} < {n_cov} needed to cover every option "
                      f"{m}× (largest axis has {max(sizes)} options); coverage is incomplete")
    for j in range(min(n_cov, cap)):
        add([int(p[j % len(p)]) for p in perms])
    tries = 0
    while len(out) < cap and tries < 50 * cap:
        add([int(rng.integers(n)) for n in sizes])
        tries += 1
    return out


def _subgroup_from_spec(dec: dict, lattice: HyperLattice):
    sg = dec.get("subgroup", "cubic")
    if sg == "cubic":
        return cubic_subgroup(lattice) if is_hypercubic(lattice) and lattice.n == 6 else None
    if isinstance(sg, dict) and "axes" in sg:
        return cubic_subgroup(lattice, np.asarray(sg["axes"], float))
    raise ValueError(f"decoration.subgroup must be 'cubic' or {{axes: [[...], ...]}}, got {sg!r}")


def variant_label(v: Dict[str, Dict[str, tuple]]) -> str:
    parts = []
    for cl, ch in v.items():
        for sh, c in ch.items():
            if sh == MIN_SEP_KEY:
                parts.append("uncut" if not c else f"cut{c:g}")
                continue
            if sh == INNER_KEY:
                parts.append("tet:none" if c is None else
                             f"tet@{c[0]:g}:" + (f"d{c[2]}" if c[1] == "dodecahedral" else f"r{c[2]}{c[3][0]}"))
                continue
            r, s, l = (tuple(c) + (None,))[:3]
            if r is None and s is None and l is None:
                continue
            t = sh
            if r is not None:
                t += f"@{r:g}"
            if s is not None:
                t += "{" + ",".join(map(str, s)) + "}"
            if l is not None:
                t += f"|{l[0]}{'+' if l[1] == 'present' else '-'}" + (f"{l[2]}" if len(l) > 2 else "")
            parts.append(t)
    return ";".join(parts) or "base"


def groups_from_spec(raw: dict, lattice: HyperLattice, variant: Optional[dict] = None) -> List[SiteGroup]:
    if "decoration" in raw:
        dec = raw["decoration"]
        if dec.get("mode", "dual") != "dual":
            raise ValueError("decoration.mode must be 'dual' (or use sites + windows)")
        return dual_groups(lattice, dec, variant)
    win = raw.get("windows", {})
    return legacy_groups(raw["sites"], lattice.n, win.get("shape", "canonical"))


def scale_ranges(raw: dict, groups: List[SiteGroup]) -> Dict[str, object]:
    """Scale (fixed or [min, max]) per scale key."""
    if "decoration" not in raw:
        return dict(raw.get("windows", {}).get("scale", {}))
    dec = raw["decoration"]
    out = {}
    for name, e in (dec.get("types") or {}).items():
        e = e if isinstance(e, dict) else {}
        out[name] = e.get("scale", 1.0)
        for j, pt in enumerate(e.get("points") or []):
            out[pt.get("name", f"{name}.{j}")] = pt.get("scale", 1.0)
    for i, cl in enumerate(dec.get("clusters") or []):
        out[cl.get("name", f"cluster{i}")] = cl.get("scale", 1.0)
    return out


def describe(lattice: HyperLattice) -> List[str]:
    """Human-readable table of the face types of a lattice."""
    lines = []
    for t, d in face_types(lattice).items():
        al = f" ({', '.join(d['aliases'])})" if d.get("aliases") else ""
        Pq = lattice.E_perp @ lattice.basis
        I = d["faces"][0]
        w = dual_od(Pq, I) if I else zonotope(Pq)
        rho = len(d["faces"]) * w.volume / lattice.cell_volume
        lines.append(f"{t:4s}{al:22s} k={d['k']}  copies={len(d['faces']):3d}  "
                     f"measure={d['measure']:.4g}  density={rho:.5g}")
    return lines


GHOST = "X"


def finalize(atoms, groups: List[SiteGroup]):
    """Apply cluster clearing and remove ghost centre atoms. Returns (atoms, info)."""
    from ase.neighborlist import neighbor_list
    labels = atoms.arrays.get("site_class")
    info = dict(n_cleared=0, n_clusters={})
    if labels is None or not len(atoms):
        return atoms, info
    labels = np.asarray(labels)
    if any(g.kind == "cluster_shell" and g.info.get("link") is not None for g in groups):
        drop, info["n_link_removed"] = apply_link_conditions(atoms, groups)
        if drop.any():
            atoms = atoms[~drop]
            labels = labels[~drop]
    if any(g.kind == "cluster_centre" and g.info.get("inner") for g in groups):
        atoms, info["n_inner"] = add_inner_units(atoms, groups)
        labels = np.asarray(atoms.arrays["site_class"])
    if any(g.kind == "cluster_shell" and g.info.get("yields_to") for g in groups):
        drop, info["n_yielded"] = apply_yields(atoms, groups)
        if drop.any():
            atoms = atoms[~drop]
            labels = labels[~drop]
    cluster_names = [g.info["cluster"] for g in groups if g.kind == "cluster_centre"]
    in_cluster = np.zeros(len(atoms), bool)
    for c in cluster_names:
        in_cluster |= np.char.startswith(labels, c + ".")
    remove = np.zeros(len(atoms), bool)
    for g in groups:
        if g.kind != "cluster_centre":
            continue
        name, r = g.info["cluster"], g.info["clear_radius"]
        centres = labels == f"{name}.centre"
        info["n_clusters"][name] = int(centres.sum())
        geo = g.info.get("link_geometry") or {}
        if geo and centres.sum():
            # cluster linkage counts per centre: a (5-fold, a_R), c (3-fold), b (2-fold)
            a_R = geo["len_c"] / C_LINK
            ci = np.where(centres)[0]
            nb = _centre_neighbours(atoms, ci, 1.08 * geo["len_b"])
            dd = np.concatenate([np.linalg.norm(v, axis=1) for v in nb.values()]) if nb else np.zeros(0)
            links = {}
            for t, L in (("a", a_R), ("c", geo["len_c"]), ("b", geo["len_b"])):
                links[t] = round(float(np.sum(np.abs(dd - L) < 0.06 * L)) / len(ci), 3)
            short = float(np.sum(dd < 0.94 * geo["len_c"])) / len(ci)
            links["short"] = round(short - links["a"], 3)
            info.setdefault("cluster_links", {})[name] = links
            info.setdefault("cluster_density", {})[name] = float(len(ci) / abs(atoms.cell.volume))
        if r > 0 and centres.any():
            remove |= _within_of(atoms, np.where(centres)[0], r) & ~in_cluster
    syms = np.array(atoms.get_chemical_symbols())
    remove |= syms == GHOST
    info["n_cleared"] = int((remove & (syms != GHOST)).sum())
    if remove.any():
        atoms = atoms[~remove]
    return atoms, info


def cluster_centred_shifts(approx, groups: List[SiteGroup], scales: Dict[str, float]) -> List[np.ndarray]:
    """Phason shifts u that put a cluster centre (of each cluster) at the centre of its OD.

    The cluster at the origin of the primitive cell then has the largest
    possible margin, and the shift is a symmetric point of the shift torus
    whenever the centre position is.
    """
    out = []
    P = approx.perp_map
    for g in groups:
        if g.kind != "cluster_centre":
            continue
        W = g.info["centre_od"](P, float(scales[g.scale_key]))
        if W is None:
            continue
        gamma = P @ np.asarray(g.info["centre"]) - W.center
        u = np.linalg.solve(approx.Q, gamma)
        out.append(u - np.floor(u + 1e-9))
    return out
