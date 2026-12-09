"""Site classes: n-D fractional positions in the hyperlattice cell, with species choices."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Union

import numpy as np


@dataclass
class SiteClass:
    name: str
    position: np.ndarray                 # fractional n-D coordinates
    species: List[str]                   # one or more choices

    def __post_init__(self):
        self.position = np.asarray(self.position, float)
        if isinstance(self.species, str):
            self.species = [self.species]
        self.species = list(self.species)
        if not self.species:
            raise ValueError(f"site {self.name!r} needs at least one species")


def sites_from_spec(spec: Sequence[dict], n: int) -> List[SiteClass]:
    out = []
    names = set()
    for i, s in enumerate(spec):
        name = s.get("name", f"s{i}")
        if name in names:
            raise ValueError(f"duplicate site name {name!r}")
        names.add(name)
        pos = np.asarray(s.get("position", np.zeros(n)), float)
        if pos.shape != (n,):
            raise ValueError(f"site {name!r}: position must have {n} components")
        out.append(SiteClass(name, pos, s["species"]))
    return out
