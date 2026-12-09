"""Command line.

  qcgen spec.yaml --out DIR [--dry-run]        generate candidates
  qcgen spec.yaml --out DIR --screen           generate, relax and rank (spec: screening)
  qcgen spec.yaml --variants                   list decoration variants (sub-orbits, radii)
  qcgen spec.yaml --types                      list the dual-face types of the spec's hyperlattice
  qcgen spec.yaml --shells 0.5,0.5,0.5,0.5,0.5,0.5 [--rmax 9.5] [--perp-max 1.0]
                                               shell census around an n-D position (for clusters)
"""
import argparse

import numpy as np
import yaml

from .io import load_spec, run, run_and_screen


def main(argv=None):
    p = argparse.ArgumentParser(description="Cut-and-project approximant generator")
    p.add_argument("spec", help="YAML spec")
    p.add_argument("--out", default="qcgen_out", help="output directory")
    p.add_argument("--dry-run", action="store_true",
                   help="only sample and prefilter; print expected atom counts")
    p.add_argument("--jobs", type=int, default=None,
                   help="worker processes for decoration variants (default: spec parallel.n_jobs, "
                        "else $SLURM_CPUS_PER_TASK, else 1)")
    p.add_argument("--screen", action="store_true",
                   help="relax and rank the candidates with the spec's screening calculator")
    p.add_argument("--variants", action="store_true", help="list the decoration variants and exit")
    p.add_argument("--types", action="store_true", help="list dual-face types (V, E, F, C…) and exit")
    p.add_argument("--shells", metavar="POS", help="comma-separated n-D centre; list point shells around it")
    p.add_argument("--rmax", type=float, default=9.5, help="max shell radius in Å (with --shells)")
    p.add_argument("--perp-max", type=float, default=1.0,
                   help="max |perp| relative to the canonical window inradius (with --shells)")
    a = p.parse_args(argv)

    if a.types or a.shells:
        from .hyperlattice import from_spec
        raw = yaml.safe_load(open(a.spec))
        lat = from_spec(raw["hyperlattice"])
        if a.types:
            from .decoration import describe
            print("\n".join(describe(lat)))
        if a.shells:
            from .symmetry import shells
            c = np.array([float(x) for x in a.shells.split(",")])
            print(f"{'r (Å)':>8s} {'k':>2s} {'mult':>5s} {'|perp|/r_in':>11s}  representative offset")
            for r in shells(lat, c, a.rmax, perp_max=a.perp_max):
                print(f"{r['radius']:8.3f} {r['k']:2d} {r['multiplicity']:5d} {r['perp_rel']:11.3f}  "
                      f"{r['representative']}")
        return

    spec = load_spec(a.spec)
    if a.variants:
        print(f"{len(spec.variants)} variants ({len(spec.impossible_variants)} impossible: overlapping shells); "
              f"scale ranges {spec.window_scales}")
        for i, (label, _, groups) in enumerate(spec.variants):
            mult = {g.name: len(g.classes) for g in groups if g.kind == "cluster_shell"}
            print(f"v{i:03d}  {label:40s} {mult}")
        return
    if a.screen and not a.dry_run:
        recs = run_and_screen(spec, a.out)
        for r in sorted((r for r in recs if r.get("prescreen_ok")), key=lambda r: (r["order"], r["screen_rank"])):
            print(f"{r['id']:34s} {r['formula']:>16s} E_f={r['formation_energy']:8.4f} "
                  f"E_hull={r['e_above_hull']:7.4f} {r['variant']}")
        print(f"→ {a.out}/candidates.json")
        return
    recs = run(spec, None if a.dry_run else a.out, dry_run=a.dry_run, n_jobs=a.jobs)
    if a.dry_run:
        for r in recs[:50]:
            print(f"{r['order']:>5s}  scales={ {k: round(v, 3) for k, v in r['scales'].items()} }  "
                  f"species={r['species']}  shift={[round(x, 3) for x in r['shift_u']]}  "
                  f"atoms≈{r['expected_atoms']:.0f}  ρ_QC={r['qc_density']:.4f}")
    else:
        for r in recs:
            if r["accepted"]:
                print(f"{r['id']:28s} {r['formula']:>14s} n={r['n_atoms']:5d} ρ={r['density']:.4f} "
                      f"dmin={r['min_distances'].get('all', float('nan')):.3f} sg={r['spacegroup']}")
        print(f"→ {a.out}/candidates.json")


if __name__ == "__main__":
    main()
