"""Cut-and-project generator for quasicrystal approximants (generic n-D, icosahedral first)."""
from .hyperlattice import HyperLattice, icosahedral, fibonacci, octagonal, TAU
from .approximant import Approximant, preset_approximant, search_approximant_vectors, parse_order, convergents
from .window import make_window, canonical_window, PolytopeWindow, SphereWindow
from .sites import SiteClass
from .generate import generate, expected_count
from .density import qc_density, qc_composition, scale_for_density
from .io import load_spec, run, run_and_screen
from .decoration import face_types, finalize, cubic_subgroup, suborbits, shell_choices, variants_from_spec
from .symmetry import point_group, orbit, shells
from .phason import desingularize, symmetric_shifts

__version__ = "0.5.0"
from .validate import load_reference, compare_to_reference, format_report
