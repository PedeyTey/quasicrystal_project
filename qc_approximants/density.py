"""Analytic quasicrystal-limit density and composition from the window volumes.

For a lattice ``B Z^n`` (plus centering translations), site class s with an
(unstrained) window W_s contributes ``n_translations · vol(W_s) / |det B|``
points per unit physical volume (Å^-d). This holds exactly for the QC, and for
approximants up to the small phason-strain change of the window. It lets
window scales be screened against density/composition bounds before anything
is generated.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Sequence

import numpy as np

from .hyperlattice import HyperLattice
from .sites import SiteClass
from .window import Window, make_window


def unstrained_windows(lattice: HyperLattice, sites: Sequence[SiteClass], shape: str,
                       scales: Dict[str, float]) -> Dict[str, Window]:
    perp = lattice.E_perp @ lattice.basis
    return {s.name: make_window(shape, perp, scales[s.name]) for s in sites}


def class_densities(lattice: HyperLattice, sites: Sequence[SiteClass],
                    windows: Dict[str, Window]) -> Dict[str, float]:
    ntr = len(lattice.translations())
    return {s.name: ntr * windows[s.name].volume / lattice.cell_volume for s in sites}


def qc_density(lattice, sites, windows) -> float:
    return float(sum(class_densities(lattice, sites, windows).values()))


def qc_composition(lattice, sites, windows, species: Dict[str, str]) -> Dict[str, float]:
    rho = class_densities(lattice, sites, windows)
    tot = sum(rho.values())
    comp = defaultdict(float)
    for name, r in rho.items():
        comp[species[name]] += r / tot if tot else 0.0
    return dict(comp)


def scale_for_density(lattice, site: SiteClass, shape: str, target_density: float) -> float:
    """Window scale that gives one site class a target partial density (Å^-d)."""
    w1 = make_window(shape, lattice.E_perp @ lattice.basis, 1.0)
    ntr = len(lattice.translations())
    rho1 = ntr * w1.volume / lattice.cell_volume
    return float((target_density / rho1) ** (1.0 / w1.dim))
