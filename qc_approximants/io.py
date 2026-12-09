"""Spec loading and the full generation run (sampling → generate → check → dedupe → write)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from ase.io import write

from . import checks
from .approximant import Approximant, preset_approximant
from .decoration import (GHOST, SiteGroup, cluster_centred_shifts, finalize, groups_from_spec, scale_ranges,
                         variant_label, variants_from_spec)
from .density import qc_composition, qc_density
from .generate import expected_count, generate
from .phason import desingularize, symmetric_shifts
from .hyperlattice import HyperLattice, from_spec as lattice_from_spec
from .sampling import phason_shifts, sample_scales, species_choices, within
from .sites import SiteClass
from .window import Window


@dataclass
class Spec:
    lattice: HyperLattice
    preset: Optional[str]
    groups: List[SiteGroup]              # decoration (legacy sites or dual-face types/points/clusters)
    window_scales: Dict[str, object]     # scale (fixed or [min, max]) per scale key
    window_boundary: str                 # auto | generic | open | closed
    orders: List[object]                 # 'p/q' strings or {'label', 'vectors'}
    cell: str = "primitive"
    phason: dict = field(default_factory=dict)
    constraints: dict = field(default_factory=dict)
    sampling: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    variants: List[Tuple[str, dict, List[SiteGroup]]] = field(default_factory=list)  # (label, choice, groups)
    impossible_variants: List[dict] = field(default_factory=list)   # dropped: overlapping shells

    @property
    def sites(self) -> List[SiteClass]:
        return [c for g in self.groups for c in g.classes]


def load_spec(path_or_dict) -> Spec:
    raw = path_or_dict if isinstance(path_or_dict, dict) else yaml.safe_load(open(path_or_dict))
    lat = lattice_from_spec(raw["hyperlattice"])
    choices = variants_from_spec(raw, lat)
    hard, _ = split_constraints(raw.get("constraints", {}))
    d_hard = float(hard["min_distance"].get("default", HARD_MIN_DISTANCE))
    variants, impossible = [], []
    from .bounds import shell_overlap
    for v in choices:
        g = groups_from_spec(raw, lat, v or None)
        dmin, pair = shell_overlap(lat, g, d_hard)
        if dmin < d_hard:                    # hard impossibility: atoms of one cluster overlap at any scale
            impossible.append(dict(variant=variant_label(v), shortest=round(dmin, 3), pair=pair))
            continue
        variants.append((variant_label(v), v, g))
    if not variants:
        raise ValueError(f"every decoration variant has overlapping shell atoms (< {d_hard} Å), "
                         f"e.g. {impossible[:3]}")
    groups = variants[0][2]
    win = raw.get("windows", {})
    scales = resolve_scale_ranges(scale_ranges(raw, groups), lat, groups, hard["min_distance"])
    return Spec(variants=variants, impossible_variants=impossible,
        lattice=lat, preset=raw["hyperlattice"].get("preset"), groups=groups,
        window_scales=scales, window_boundary=win.get("boundary", "auto"),
        orders=raw.get("orders", ["1/1"]), cell=raw.get("cell", "primitive"),
        phason=raw.get("phason", {}), constraints=raw.get("constraints", {}),
        sampling=raw.get("sampling", {}), raw=raw,
    )


_POOL_SPEC = None          # inherited by forked workers (SiteGroups hold closures: not picklable)


def _variant_job(vi: int):
    label, choice, groups = _POOL_SPEC.variants[vi]
    t = time.time()
    sub = Spec(**{**_POOL_SPEC.__dict__, "groups": groups, "variants": []})
    recs, structs = _run_one(sub, False)
    return vi, recs, structs, time.time() - t


def n_jobs_default(spec: "Spec") -> int:
    """Worker processes: spec ``parallel.n_jobs``, else $SLURM_CPUS_PER_TASK, else 1."""
    import os
    n = (spec.raw.get("parallel") or {}).get("n_jobs") or os.environ.get("SLURM_CPUS_PER_TASK") or 1
    return max(1, int(n))


def run(spec: Spec, out_dir=None, dry_run: bool = False, verbose: bool = True, return_structures: bool = False,
        n_jobs: Optional[int] = None):
    """Generate all candidates of all decoration variants; dedupe across variants.

    Variants run in ``n_jobs`` worker processes (default: ``n_jobs_default``). Each finished
    variant prints one progress line and, with ``out_dir``, its accepted structures are
    written immediately (``structures/``) and its records appended to
    ``candidates.partial.jsonl``, so a job that is killed keeps what it produced. At the
    end duplicates across variants are removed (their files deleted, records kept with
    ``duplicate_of``) and ``candidates.json`` / ``series.json`` are written.

    Returns the index records, or (records, structures) with ``return_structures``.
    """
    global _POOL_SPEC
    t0 = time.time()
    variants = spec.variants or [("base", {}, spec.groups)]
    nv = len(variants)
    n_jobs = n_jobs_default(spec) if n_jobs is None else max(1, int(n_jobs))
    out = Path(out_dir) if (out_dir is not None and not dry_run) else None
    if out is not None:
        (out / "structures").mkdir(parents=True, exist_ok=True)
        partial = out / "candidates.partial.jsonl"
        partial.unlink(missing_ok=True)
    if verbose:
        print(f"[qc_approximants] {nv} decoration variant(s), {len(spec.orders)} order(s), "
              f"{n_jobs} worker(s)", flush=True)

    per_variant = {}

    def collect(vi, recs, structs, sec):
        label = variants[vi][0]
        for r in recs:
            r["variant"] = label
            r["variant_index"] = vi
            r["series_id"] = series_id(label + (f"|{r['substitution']}" if r.get("substitution") else ""),
                                       r.get("scales", {}), r.get("species", {}))
            if nv > 1:
                r["id"] = r.get("id", "") + f"_v{vi:03d}"
        if out is not None:
            with open(out / "candidates.partial.jsonl", "a") as f:
                for rec, atoms in zip(recs, structs):
                    if rec.get("accepted"):
                        pth = out / "structures" / f"{rec['id']}.extxyz"
                        atoms.info.update({k: v for k, v in rec.items() if isinstance(v, (str, int, float))})
                        write(pth, atoms, format="extxyz")
                        rec["path"] = str(pth.resolve())
                    f.write(json.dumps(rec, default=_json_default) + "\n")
        per_variant[vi] = (recs, structs)
        if verbose:
            acc = sum(bool(r.get("accepted")) for r in recs)
            print(f"[qc_approximants] {len(per_variant)}/{nv} v{vi:03d} {label}: {len(recs)} generated, "
                  f"{acc} accepted ({sec:.0f} s; {time.time() - t0:.0f} s total)", flush=True)

    if dry_run or n_jobs == 1 or nv == 1:
        for vi, (label, choice, groups) in enumerate(variants):
            t = time.time()
            sub = Spec(**{**spec.__dict__, "groups": groups, "variants": []})
            recs, structs = _run_one(sub, dry_run)
            collect(vi, recs, structs, time.time() - t)
    else:
        import multiprocessing as mp
        _POOL_SPEC = spec
        try:
            ctx = mp.get_context("fork")
            with ctx.Pool(min(n_jobs, nv)) as pool:
                for vi, recs, structs, sec in pool.imap_unordered(_variant_job, range(nv)):
                    collect(vi, recs, structs, sec)
        finally:
            _POOL_SPEC = None

    records, structures = [], []
    for vi in range(nv):
        r, st = per_variant[vi]
        records += r
        structures += st

    if not dry_run:
        ok = [i for i, r in enumerate(records) if r["accepted"]]
        reps = checks.group_duplicates([structures[i] for i in ok])
        for k, i in enumerate(ok):
            j = ok[reps[k]]
            if j != i:
                records[i]["accepted"] = False
                records[i]["duplicate_of"] = records[j]["id"]
                records[i]["reasons"].append("duplicate")
                if records[i].get("path"):
                    Path(records[i].pop("path")).unlink(missing_ok=True)
    n_gen = len(structures)

    if out is not None:
        with open(out / "series.json", "w") as f:
            json.dump(series_index(records), f, indent=1, default=_json_default)
        with open(out / "candidates.json", "w") as f:
            json.dump(dict(spec=spec.raw, n_variants=nv, n_generated=n_gen,
                           n_accepted=sum(r.get("accepted", False) for r in records),
                           seconds=round(time.time() - t0, 2), n_jobs=n_jobs, candidates=records), f, indent=1,
                      default=_json_default)
        (out / "candidates.partial.jsonl").unlink(missing_ok=True)
    if verbose:
        acc = sum(r.get("accepted", False) for r in records)
        print(f"[qc_approximants] {nv} decoration variant(s); {n_gen} generated, {acc} accepted "
              f"({time.time() - t0:.1f} s)", flush=True)
    return (records, structures) if return_structures else records


@dataclass
class _Key:
    name: str
    species: list


def build_windows(groups: List[SiteGroup], perp_map, scales: Dict[str, float], species: Dict[str, object],
                  boundary: str = "generic") -> Tuple[List[SiteClass], Dict[str, Window], Dict[str, str]]:
    """Active classes, their ODs and species for one scale set and species choice.

    Groups whose species is None (empty) are skipped; classes whose OD is flat
    or empty in this approximant are dropped.
    """
    classes, W, sp = [], {}, {}
    for g in groups:
        el = species[g.name]
        if el is None and g.kind == "cluster_centre":
            el = GHOST                       # empty centre: needed for clearing, removed by finalize
        if el is None:
            continue
        built = g.build(perp_map, float(scales[g.scale_key]))
        for c in g.classes:
            w = built.get(c.name)
            if w is None:
                continue
            w.boundary = boundary
            classes.append(c)
            W[c.name] = w
            sp[c.name] = el
    return classes, W, sp


def build_approximant(spec: Spec, order) -> Approximant:
    if isinstance(order, dict):
        return Approximant.from_vectors(spec.lattice, np.asarray(order["vectors"], int).T,
                                        label=str(order.get("label", "custom")))
    if spec.preset is None:
        raise ValueError("generic lattices need explicit approximant vectors: orders: [{label, vectors}]")
    return preset_approximant(spec.lattice, spec.preset, order)


def _run_one(spec: Spec, dry_run: bool = False):
    """Generate the candidates of one decoration variant. Returns (records, structures)."""
    t0 = time.time()
    HARD, SOFT = split_constraints(spec.constraints)
    S = spec.sampling
    P = spec.phason
    keys = sorted({g.scale_key for g in spec.groups})
    scale_sets = sample_scales([_Key(k, []) for k in keys], spec.window_scales, int(S.get("n", 1)),
                               S.get("method", "lhs"), int(S.get("seed", 0)))
    choices = species_choices([_Key(g.name, g.species) for g in spec.groups])
    approximants = [build_approximant(spec, o) for o in spec.orders]
    n_sym = int(P.get("symmetric", 4 if P.get("special") else 0))   # `special: true` = legacy alias
    random_shifts = phason_shifts(spec.lattice.n - spec.lattice.d, int(P.get("n_shifts", 0)),
                                  P.get("mode", "random"), int(P.get("seed", 0)))
    auto = spec.window_boundary == "auto"
    wmode = "generic" if auto else spec.window_boundary
    perp0 = spec.lattice.E_perp @ spec.lattice.basis

    substitutions = substitution_options(spec.raw.get("substitution"))
    records: List[dict] = []
    sym_cache: Dict[tuple, list] = {}
    structures = []
    n_pref = n_gen = 0
    for si, scales in enumerate(scale_sets):
        for ci, species in enumerate(choices):
            cls0, W0, sp0 = build_windows(spec.groups, perp0, scales, species)
            cls0 = [c for c in cls0 if sp0[c.name] != GHOST]   # ghost cluster centres carry no atoms
            rho_qc = qc_density(spec.lattice, cls0, W0)
            comp_qc = qc_composition(spec.lattice, cls0, W0, sp0)
            pre_flags = []                       # soft: recorded, never a reason to skip (recall first)
            if not within(rho_qc, SOFT.get("density")):
                pre_flags.append(f"qc_density {rho_qc:.4f} outside {SOFT.get('density')}")
            if not _composition_ok(comp_qc, SOFT.get("composition")):
                pre_flags.append("qc_composition outside bounds")
            n_pref += 1
            occupied = tuple(g.name for g in spec.groups if species[g.name] is not None)
            for ap in approximants:
                cls, W, sp = build_windows(spec.groups, ap.perp_map, scales, species, wmode)
                if not cls:
                    continue
                n_exp = expected_count(ap, cls, W) * (ap.index if spec.cell == "conventional" else 1)
                if HARD.get("max_atoms") and n_exp > 1.05 * HARD["max_atoms"]:
                    continue                     # hard: over the atom budget of this campaign
                shifts = [("zero", random_shifts[0])]
                if P.get("cluster_centred", True) and not dry_run:
                    shifts += [("cluster", u) for u in cluster_centred_shifts(ap, spec.groups, scales)]
                if n_sym and not dry_run:
                    ck = (si, ap.label, occupied)   # geometry only: species choices relabel whole classes
                    if ck not in sym_cache:
                        sym_cache[ck] = symmetric_shifts(ap, cls, sp, W, int(P.get("symmetric_denominator", 4)))
                    shifts += [("symmetric", f["u"]) for f in sym_cache[ck][:n_sym] if np.any(f["u"])]
                shifts += [("random", u) for u in random_shifts[1:]]
                for ki, (kind, u) in enumerate(shifts):
                    if dry_run:
                        records.append(dict(order=ap.label, scales=scales, species=species, shift_kind=kind,
                                            shift_u=u.tolist(), expected_atoms=n_exp, qc_density=rho_qc))
                        continue
                    dinfo = {}
                    if auto:
                        u, dinfo = desingularize(ap, cls, sp, W, u, seed=int(P.get("seed", 0)) + ki)
                    atoms0, info0 = generate(ap, cls, sp, W, shift=u, cell=spec.cell)
                    atoms0, finfo = finalize(atoms0, spec.groups)
                    for xi, sub in enumerate(substitutions):
                        atoms, sinfo = substitute(atoms0, sub, ki)
                        if sub is not None and not sinfo.get("n_substituted"):
                            continue                 # nothing to substitute: identical to the pristine one
                        info = dict(info0, **finfo, n_atoms=len(atoms), **sinfo)
                        n_gen += 1
                        rec = _check(atoms, info, HARD, SOFT)
                        rec["flags"] = pre_flags + rec["flags"]
                        rec.update(dict(scales=scales, species=species, qc_density=rho_qc,
                                        qc_composition=comp_qc, sample=si, species_choice=ci, shift_index=ki,
                                        shift_kind=kind, lattice=spec.lattice.name,
                                        phason_strain=ap.strain_norm, order_index=ap.index))
                        if dinfo.get("desingularized"):
                            rec.update(desingularized=True, shift_requested=dinfo["shift_requested"],
                                       desingularize_direction=dinfo["direction"],
                                       n_boundary_before=dinfo["n_boundary_before"])
                        rec["id"] = f"{ap.label.replace('/', '-')}_s{si:03d}_c{ci:02d}_p{ki:02d}" + \
                            (f"_x{xi:02d}" if len(substitutions) > 1 else "")
                        records.append(rec)
                        structures.append(atoms)

    return records, structures


def substitution_options(spec) -> list:
    """Random partial substitution (composition axis): None plus one option per rule, fraction and seed.

    ``substitution: [{from: Cd, to: Mg, fraction: [0.05, 0.1] | {range: [lo, hi], n}, n_random: 2,
    seed: 0, sites: [class-label prefixes, e.g. tsai.M1, V] (optional), include_pristine: true}]``
    Each option gives one structure per generated base structure. ``fraction`` is the share of the
    eligible ``from`` atoms replaced; the seed (plus the shift index) fixes which ones.
    """
    if not spec:
        return [None]
    rules = spec if isinstance(spec, list) else [spec]
    out = [None] if all(r.get("include_pristine", True) for r in rules) else []
    for ri, r in enumerate(rules):
        fr = r.get("fraction", 0.1)
        if isinstance(fr, dict):
            fr = list(np.linspace(*fr["range"], int(fr.get("n", 3))))
        for f in (fr if isinstance(fr, (list, tuple)) else [fr]):
            for k in range(int(r.get("n_random", 1))):
                out.append(dict(rule=ri, frm=r["from"], to=r["to"], fraction=float(f),
                                seed=int(r.get("seed", 0)) + k, sites=r.get("sites")))
    return out


def substitute(atoms, opt, salt: int = 0):
    """Apply one substitution option (see ``substitution_options``). Returns (atoms, info)."""
    if opt is None:
        return atoms, {}
    a = atoms.copy()
    sym = np.array(a.get_chemical_symbols(), dtype=object)
    ok = sym == opt["frm"]
    if opt.get("sites"):
        lab = np.asarray(a.arrays.get("site_class", np.array([""] * len(a))))
        ok &= np.any([np.char.startswith(lab, p) for p in opt["sites"]], axis=0)
    idx = np.where(ok)[0]
    n = int(round(opt["fraction"] * len(idx)))
    if n:
        pick = np.random.default_rng(1000 * opt["seed"] + salt).choice(idx, size=n, replace=False)
        sym[pick] = opt["to"]
        a.set_chemical_symbols(sym.tolist())
    key = f"{opt['frm']}->{opt['to']}@{opt['fraction']:.3g}" + (f"[{','.join(opt['sites'])}]" if opt.get("sites") else "")
    return a, dict(substitution=key, substitution_seed=opt["seed"], n_substituted=int(n))


S_LOW_DEFAULT = 0.5           # lower end of `scale: auto` (soft: low density is only flagged)
S_CAP = 2.0                   # upper end of `scale: auto` when no overlap bound is found below it


def resolve_scale_ranges(ranges: dict, lattice, groups, d_hard) -> dict:
    """Replace 'auto' in scale ranges by the hyperlattice bound s_max(d_hard) (``bounds.scale_bounds``).

    Accepted forms per scale key: a number, [lo, hi], "auto" (= [0.5, s_max]),
    [lo, "auto"]. A numeric hi above s_max is kept (recall first) but every
    structure is still checked against the hard distance.
    """
    need = {k for k, v in ranges.items() if v == "auto" or (isinstance(v, (list, tuple)) and "auto" in v)}
    if not need:
        return ranges
    from .bounds import scale_bounds
    b = scale_bounds(lattice, groups, d_hard=d_hard, keys=sorted(need))
    out = dict(ranges)
    for k in need:
        smax = min(b.get(k, {}).get("s_max", S_CAP), S_CAP)
        v = ranges[k]
        lo = S_LOW_DEFAULT if v == "auto" else float(v[0])
        out[k] = [min(lo, smax), smax] if smax > 0 else 0.0
    return out


HARD_MIN_DISTANCE = 1.5      # Å: atoms closer than this overlap physically for any metal pair


def split_constraints(C: dict):
    """(hard, soft) constraints.

    Recall first: only ``hard`` constraints reject a structure (overlapping atoms,
    empty cell, atom budget, explicit ``reject_singular``). ``soft`` constraints
    (min_distance per pair, density, composition) only add ``flags``. The flat
    legacy keys are soft, except max_atoms (hard) and reject_singular (hard).
    """
    C = dict(C or {})
    hard = dict(C.pop("hard", {}) or {})
    soft = dict(C.pop("soft", {}) or {})
    for k in ("max_atoms", "reject_singular"):
        if k in C:
            hard.setdefault(k, C.pop(k))
    soft.update({k: v for k, v in C.items() if k not in soft})
    hard.setdefault("min_distance", {"default": HARD_MIN_DISTANCE})
    if not isinstance(hard["min_distance"], dict):
        hard["min_distance"] = {"default": float(hard["min_distance"])}
    if "min_distance" in soft and not isinstance(soft["min_distance"], dict):
        soft["min_distance"] = {"default": float(soft["min_distance"])}
    return hard, soft


def series_id(variant: str, scales: dict, species: dict) -> str:
    """Identifier of a decoration hypothesis (variant + window scales + species), shared by all orders
    and phason shifts generated from it, so descriptors can be followed across approximant orders."""
    import hashlib
    key = json.dumps([variant, {k: round(float(v), 6) for k, v in sorted(scales.items())},
                      {k: v for k, v in sorted(species.items())}], sort_keys=True, default=str)
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def series_index(records: List[dict]) -> dict:
    """{series_id: {variant, scales, species, members: {order: [candidate ids (accepted)]}}}."""
    out = {}
    for r in records:
        sid = r.get("series_id")
        if sid is None:
            continue
        e = out.setdefault(sid, dict(variant=r.get("variant"), scales=r.get("scales"),
                                     species=r.get("species"), members={}, rejected={}))
        (e["members"] if r.get("accepted") else e["rejected"]).setdefault(r["order"], []).append(r["id"])
    return out


def _check(atoms, info, HARD, SOFT=None) -> dict:
    """Hard failures → ``reasons`` (not accepted); soft failures → ``flags`` (still accepted)."""
    SOFT = SOFT or {}
    rec = dict(info)
    reasons, flags = [], []
    if len(atoms) == 0:
        reasons.append("empty")
    if info.get("singular"):
        (reasons if HARD.get("reject_singular") else flags).append(
            f"singular window ({info['n_boundary_points']} boundary points)")
    if HARD.get("max_atoms") and len(atoms) > HARD["max_atoms"]:
        reasons.append(f"n_atoms {len(atoms)} > {HARD['max_atoms']}")
    dm = checks.min_distances(atoms) if len(atoms) > 1 else {}
    reasons += [f"overlap {v}" for v in checks.distance_violations(dm, HARD["min_distance"])]
    if SOFT.get("min_distance"):
        flags += checks.distance_violations(dm, SOFT["min_distance"])
    rho = checks.density(atoms)
    if not within(rho, SOFT.get("density")):
        flags.append(f"density {rho:.4f} outside {SOFT.get('density')}")
    comp = checks.composition(atoms)
    if not _composition_ok(comp, SOFT.get("composition")):
        flags.append("composition outside bounds")
    rec.update(dict(min_distances=dm, density=rho, composition=comp,
                    formula=atoms.get_chemical_formula(), spacegroup=checks.spacegroup(atoms),
                    cell_lengths=atoms.cell.lengths().tolist(), accepted=not reasons, reasons=reasons,
                    flags=flags))
    return rec


def _composition_ok(comp, bounds) -> bool:
    if not bounds:
        return True
    return all(within(comp.get(el, 0.0), b) for el, b in bounds.items())


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def run_and_screen(spec: Spec, out_dir, verbose: bool = True) -> List[dict]:
    """``run`` followed by ``screen.screen`` with the spec's ``screening`` block.

    Writes relaxed structures of the accepted candidates to structures_relaxed/
    and adds energy_per_atom, formation_energy, e_above_hull, screen_rank, max_force and
    prescreen_ok to candidates.json (descriptors only; nothing is dropped for its energy).
    """
    try:
        from mlip_learning.prescreen import screen
    except ImportError as e:
        raise ImportError("screening needs the separate mlip_learning package (MLIP relaxation); generation works without it") from e
    records, structures = run(spec, out_dir, verbose=verbose, return_structures=True)
    relaxed, refs = screen(records, structures, spec.raw.get("screening"), verbose=verbose)
    out = Path(out_dir)
    (out / "structures_relaxed").mkdir(parents=True, exist_ok=True)
    for rec, a in zip(records, relaxed):
        if a is not None:
            p = out / "structures_relaxed" / f"{rec['id']}.extxyz"
            a.calc = None
            a.info.update({k: v for k, v in rec.items() if isinstance(v, (str, int, float, bool))})
            write(p, a, format="extxyz")
            rec["path_relaxed"] = str(p.resolve())
    path = out / "candidates.json"
    doc = json.load(open(path))
    doc.update(candidates=records, references=refs,
               n_prescreen_ok=sum(bool(r.get("prescreen_ok")) for r in records))
    json.dump(doc, open(path, "w"), indent=1, default=_json_default)
    return records
