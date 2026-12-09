"""Sampling of window scales, species choices and phason shifts."""
from __future__ import annotations

import itertools
from typing import Dict, Iterator, List, Sequence, Tuple, Union

import numpy as np

from .sites import SiteClass

Range = Union[float, Sequence[float]]


def species_choices(sites: Sequence[SiteClass]) -> List[Dict[str, str]]:
    """All combinations of the per-site species choices."""
    names = [s.name for s in sites]
    return [dict(zip(names, combo)) for combo in itertools.product(*[list(s.species) for s in sites])]


def sample_scales(sites: Sequence[SiteClass], ranges: Dict[str, Range], n: int,
                  method: str = "lhs", seed: int = 0) -> List[Dict[str, float]]:
    """Window scales per site class.

    ranges[name] is a fixed float or [min, max]. method: "lhs" (Latin hypercube),
    "random" or "grid" (n points per varied axis).
    """
    fixed = {s.name: float(ranges[s.name]) for s in sites if np.isscalar(ranges.get(s.name, 1.0))
             and s.name in ranges}
    for s in sites:
        if s.name not in ranges:
            fixed[s.name] = 1.0
    varied = [s.name for s in sites if s.name not in fixed]
    if not varied:
        return [dict(fixed)]
    lo = np.array([float(ranges[v][0]) for v in varied])
    hi = np.array([float(ranges[v][1]) for v in varied])
    rng = np.random.default_rng(seed)
    if method == "lhs":
        from scipy.stats import qmc
        u = qmc.LatinHypercube(d=len(varied), seed=rng).random(n)
    elif method == "random":
        u = rng.random((n, len(varied)))
    elif method == "grid":
        axes = [np.linspace(0, 1, n) for _ in varied]
        u = np.array(list(itertools.product(*axes)))
    else:
        raise ValueError(f"unknown sampling method {method!r} (lhs, random, grid)")
    vals = lo + u * (hi - lo)
    return [{**fixed, **dict(zip(varied, row))} for row in vals]


def phason_shifts(dim: int, n_shifts: int, mode: str = "random", seed: int = 0,
                  special: bool = False) -> List[np.ndarray]:
    """Shifts u in fractional coordinates of the perpendicular period lattice.

    u = 0 (the unshifted window) always comes first. "random": uniform in
    [0,1)^dim. "grid": a regular grid with about n_shifts points.
    special=True adds {0, ½}^dim. These are symmetric points only when the
    (LLL-reduced) period lattice Q is aligned with the symmetry axes, which is
    not the case for the body-centred icosahedral 1/1. ``io.run`` therefore
    uses ``phason.symmetric_shifts`` (a ranked scan) instead.
    """
    out = [np.zeros(dim)]
    if special:
        out += [np.array(p, float) for p in itertools.product((0.0, 0.5), repeat=dim) if any(p)]
    if n_shifts <= 0:
        return out
    if mode == "random":
        rng = np.random.default_rng(seed)
        out += list(rng.random((n_shifts, dim)))
    elif mode == "grid":
        k = max(2, int(round(n_shifts ** (1 / dim))) + 1)
        g = np.linspace(0, 1, k, endpoint=False)
        pts = [np.array(p) for p in itertools.product(g, repeat=dim) if any(p)]
        out += pts[:n_shifts]
    else:
        raise ValueError(f"unknown phason mode {mode!r} (random, grid)")
    return out


def within(value: float, bounds) -> bool:
    if bounds is None:
        return True
    lo, hi = bounds
    return (lo is None or value >= lo) and (hi is None or value <= hi)
