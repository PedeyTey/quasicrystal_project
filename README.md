# qc_approximants

A cut-and-project generator for quasicrystal (QC) **rational approximants**, their **phason variants**, and their **atomic decorations**. The decorations are derived from the higher-dimensional lattice alone.

- **Scope:** generic in n-D. The main target is icosahedral (6D → 3D); Fibonacci (2D → 1D) and octagonal (4D → 2D) serve as test cases.
- **Role:** the structure-generation library of a closed quasicrystal discovery loop. It generates the candidate structures that downstream workflows evaluate with DFT, MLIPs (MACE) and ML Hamiltonians (Hamster). This repository is self-contained: it needs no other part of that loop.
- **Design goal:** as little input as possible. You give the hyperlattice, a_nd and which positions carry which species. Occupation-domain shapes, sizes, symmetry copies, cluster regions and symmetric phason shifts all follow from the hyperlattice. CIF files are needed only to validate the result, never as input.

## Guiding principles (recall first)
The generator produces **many plausible approximants around a target quasicrystal**. They serve three purposes:
1. Fine-tune an MLIP (MACE) and a Hamiltonian model (Hamster) on DFT of the small members.
2. Let those models evaluate higher orders.
3. Supply the descriptors whose convergence across orders (1/1 → 2/1 → 3/2 → …) characterises the quasicrystal for the synthesis decision.

**Generating an unstable approximant is better than missing a stable one.** This is enforced as follows:

- **P1. Reject only hard impossibilities:**
  - atoms overlapping (`constraints.hard.min_distance`, default 1.5 Å);
  - an empty cell;
  - a cell over the atom budget;
  - decoration variants whose own cluster shells overlap at every scale.

  Everything else is recorded in `flags` (soft minimum distances, density, composition, singular windows) or as a descriptor.
- **P2. Every uncertain choice is a variant axis that includes the permissive option:**
  - window scale (the acceptance cutoff) up to the hyperlattice bound s_max;
  - species, including empty;
  - sub-orbits;
  - link conditions;
  - an uncut and a cut cluster-centre OD;
  - off-lattice radii;
  - phason chambers.

  `decoration.variant_sampling` caps the count, with every option of every axis guaranteed to appear.
- **P3. Series:** a decoration hypothesis has one `series_id` across all orders and shifts (`series.json`).
- **P4. No energetic pruning in the generator.** MLIP energies are descriptors. DFT selection happens downstream (outside this package) and is diversity-first with a configurable budget.
- **P5. Literature structures are recall tests only.** The known YbCd6 and Ca13Cd76 must be *contained in* the generated set. They never prune or seed it.

The rest of the document has two parts. **Part I** explains the concepts. **Part II** is the practical reference: install, spec format, CLI, outputs, examples, tests and limitations.

---

# Part I: Concepts

## 1. A higher-dimensional crystal is a lattice with a basis

An ordinary crystal is a lattice plus a basis: atoms at a few positions in the unit cell, each occupied by some species or left empty. A quasicrystal is described in the same way, one dimension count up:

- **Lattice:** an n-D lattice `B Zⁿ`. For icosahedral QCs this is the 6D hypercubic lattice with constant `a_nd`, optionally F- or I-centred.
- **Space split:** Rⁿ is split into physical space `E_par` (d = 3) and perpendicular, or "internal", space `E_perp` (n − d = 3). For a QC the physical space has an irrational orientation (the golden ratio τ for icosahedral).
- **Basis:** a few positions `s` in the n-D unit cell, such as the corner V = 0, the body centre B = (½,…,½), or the edge centres ½eᵢ.
- **Occupation domains:** each occupied basis position carries an **occupation domain (OD)**, a 3D object extending along the perpendicular directions. The literature also calls it the window, acceptance domain or atomic surface.
  - Its shape and size decide which copies `n + s` (n an integer vector) of that position become atoms.
  - One OD can be divided into regions carrying different elements.

**Making a structure.** Take one physical-space section through the whole decorated n-D crystal at a shared phason shift γ. A point `n + s` is an atom at physical position `par(n + s)` exactly when

```
perp(n + s) − γ ∈ W_s
```

All ODs are cut by the **same** section, with the same γ, and all accepted points together form one crystal. One structure is therefore never "one window". It is one cut through all occupied ODs at once.

**Example:** with only the triacontahedral OD at V, the accepted points are the vertices of the 3D Penrose (Ammann–Kramer–Neri, AKN) tiling. With ODs at V (Yb) and B (Cd), the structure contains both families.

## 2. Approximants: tilting the cut to a rational slope

A p/q approximant replaces the irrational slope by a nearby rational one. In this package:

- **Approximant vectors.** We choose d integer n-D vectors `L` (for icosahedral cubic p/q: `Lx = q(e1−e2) + p(e5−e6)` and cyclic variants). We then apply a **linear phason strain** `E_perp' = E_perp − A E_par` with `A = perp(L) par(L)⁻¹`, so that `perp'(L) = 0`. The vectors L are then lattice periods of the physical structure.
- **Primitive cell.** Exact integer reduction gives the saturated primitive period lattice `S` (`L = S H`) and a unimodular completion `M` (`[S M]` unimodular, LLL-reduced).
  - Every hyperlattice point is `S a + M b`, and the S-part is a pure period.
  - One primitive cell is therefore fully generated by enumerating integer `b` with `perp'(M b + s) − γ ∈ W_s`. The images `Q b`, with `Q = perp'(M)`, form a lattice in perpendicular space, the **perpendicular period lattice**.
- **Cell sizes.** Cubic orders p/q are the convergents of τ (1/1, 2/1, 3/2, 5/3, …), with edge ∝ q + pτ: 15.57 / 25.20 / 40.77 Å at a_nd = 8 Å.
  - The icosahedral 1/1 period lattice is **body-centred**: its primitive cell holds half the cube, which helps keep DFT cells small.
  - The 1/1 cube edge at a_nd = 8 Å (15.57 Å) is close to YbCd₆ (15.64 Å).
- **Strain decreases with order.** The phason strain `‖A‖` is 0.236 (1/1), 0.090 (2/1), 0.034 (3/2) and 0.013 (5/3). Low orders are therefore strongly strained, which matters for clusters (§7).

## 3. Phason shifts, chambers and singular windows

Because of the phason strain, **the shift γ never moves atoms**; it only decides *which* points are accepted. The window boundaries cut shift space (the perpendicular torus `R³ / Q Z³`) into **chambers**: every γ inside one chamber gives exactly the same structure, and crossing a wall flips some atoms (a phason flip).

- **Phason variants.** The distinct chambers *are* the phason variants of an approximant. The canonical 1/1 has only **two** distinct structures over all shifts: R3 (66 % of shift space) and I2₁3 (34 %). The 2/1 has hundreds.
- **Singular windows.** A shift on a wall is singular: some points lie exactly on a window boundary, and the structure depends on a tie-break.
  - The unshifted canonical window (u = 0) is singular for every cubic order. So are "round" window scales.
  - Each structure records `window_margin`: the smallest distance of any point to its window boundary, relative to the window size. Below 1e-8 the structure is singular.
- **Why a "small increment" is not a fix by itself.** A tiny step off a singular shift simply selects a neighbouring chamber. Its size is irrelevant, so it is unrelated to spglib's `symprec`; only the direction matters. The result keeps just the symmetries that fix that direction. For the canonical 2/1 at u = 0, a step along a 3-fold axis gives R3, and every other direction gives P1.

**What the code does:**
- **`windows.boundary: auto` (default).** A singular shift is moved into the most symmetric neighbouring chamber (`phason.desingularize`):
  - Candidate directions are the vertices, facet normals and edge midpoints of the largest OD (they contain every rotation axis), the short vectors of the period lattice Q, and a few random directions.
  - Chambers are ranked by point-group order, then by atom count closest to the expected count.
  - The final shift lies halfway across the chosen chamber along that direction. The record keeps `shift_requested`, the direction and `n_boundary_before`.
- **`phason.symmetric: N`.** Scans u ∈ {0, 1/m, …}³ (default m = 4) and keeps the N most symmetric distinct non-singular structures (`phason.symmetric_shifts`). This needs no group theory and does not depend on the LLL basis of Q. Results for the canonical window:

| Order | Best shift | Space group | Atoms |
|---|---|---|---|
| 2/1 | (½,½,½) | Pa-3 | 136 |
| 3/2 | (½,½,½) | Pa-3 | 576 |
| 1/1 | (½,¼,¾) | I2₁3 | 16 |
| 1/1, scaled windows | u = 0 | Im-3 | — |

  Pa-3 is the space group of the Tsai 2/1 approximants. The canonical 1/1 has no non-singular Im-3 structure at all.
- **`phason.cluster_centred` (default true when clusters are defined)** adds the shift that puts one cluster centre at the centre of its OD (§7).
- **Other boundary modes.** `generic` is a fixed tie-break offset. `open` and `closed` exclude or include all boundary points, which keeps the symmetry but adds vacancies or extra atoms.

## 4. Occupation domains from the hyperlattice: the dual-face construction

The legacy mode gives each basis position an independently sized canonical or sphere window. Independently sized windows effectively describe *different* tilings laid on top of each other, which produces close pairs. In the example run, most rejections were vertex–body-centre clashes. The dual mode instead derives every OD from **one** tiling.

### 1D walkthrough (Fibonacci)
Take the square lattice, a cut line of slope 1/τ, and the vertex OD `W_V = perp([−½,½]²)`, an interval. The accepted points are the vertices of the Fibonacci chain, separated by long (L) and short (S) segments.

- **Segment midpoints.** To put atoms at the L midpoints, occupy the edge centre (½, 0). Its OD must be *exactly* the set of perpendicular positions for which both endpoints x and x + e₁ exist:

  `W_V ∩ (W_V − perp e₁)`, an interval of length `|perp e₂|`.

  That is the perpendicular projection of the **dual** edge, the one orthogonal to e₁. Likewise (0, ½) gets the projection of the e₁ edge and decorates the S midpoints.
- **Square centre.** The centre (½, ½) has a point as its dual face, so its OD has zero length. A 1D chain has no 2D tiles to put centres in.
- **Effect of the size.** All three ODs, cut at the same γ, give one chain decorated at vertices plus L and S midpoints. A larger midpoint OD would put midpoint atoms where no segment exists (clashes). A smaller one only leaves some midpoints empty.

### General rule
For a hypercubic P lattice, every k-face of the n-cube has a centre `c_I = ½ Σ_{i∈I} e_i`. Its dual face is the (n−k)-face spanned by the complementary axes. Its OD is

```
W_I = Σ_{j∉I} [−½, ½] perp(e_j)          (a zonotope)
```

and `c_I + n` is accepted **exactly when the k-face of the canonical tiling with that centre exists**. All ODs therefore describe one tiling: vertices (k = 0), edge midpoints (k = 1), face centres (k = 2), tile centres (k = 3), and so on up to k = d. For k > d the dual face has fewer than n − d dimensions, its OD is flat, and it gives no atoms.

### Icosahedral (6D → 3D)

| Type | k | Copies | OD (projection of dual face) | Atoms | Density at a_nd = 8 Å (Å⁻³) |
|---|---|---|---|---|---|
| `V` | 0 | 1 | 6-cube → rhombic triacontahedron | tile vertices | 0.00850 |
| `E` | 1 | 6 | 5-cube → rhombic icosahedron (5-fold site symmetry) | edge midpoints | 0.02550 |
| `F` | 2 | 15 | 4-cube → rhombic dodecahedron | golden-rhombus centres | 0.02550 |
| `C_prolate` (`C1`) | 3 | 10 | 3-cube → rhombohedron | prolate tile centres | 0.00525 |
| `C_oblate` (`C2`) | 3 | 10 | 3-cube → rhombohedron | oblate tile centres | 0.00325 |
| 4-, 5-, 6-face centres (incl. B) | 4–6 | 15/6/1 | flat | none | 0 |

- **Grouping into types.** Faces are grouped by k and by the k-volume of their physical shape, all from the hyperlattice. Symmetry-equivalent copies share species and scale, so the icosahedral symmetry is kept.
- **Densities.** V : E : F : C = 1 : 3 : 3 : 1, and prolate : oblate = τ : 1, exactly as in the AKN tiling.
- **Clashes.** Oblate centres sit 1.59 Å from vertices and should never be occupied together with V.
- **Low-order approximants.** Some faces are flat after the 1/1 strain (only 16 of the 20 tile orientations occur); the code drops them automatically.
- **Validation:**
  - In the 1/1, 2/1 and 3/2 the Euler characteristic V − E + F − C = 0 (that of the 3-torus).
  - The tiles fill the cell exactly (Σ tile volumes = cell volume).
  - The octagonal tilings (V − E + F = 0) and the Fibonacci chain (5 L + 3 S midpoints for 5/3) pass the same checks.

## 5. The acceptance cutoff (window scale) and other free parameters

- **The window scale is the acceptance cutoff.** A hyperlattice point is projected into 3D iff its perpendicular coordinate lies in the OD.
  - For a spherical OD the cutoff is the radius.
  - For a polyhedral OD it is direction-dependent: the distance to the boundary along each direction.
  - `scale` multiplies every directional cutoff about the OD centre, so varying the cutoff and scaling the OD are the same operation.
- **Below 1:** a shrunken dual OD gives a subset of the tiling decoration. It only adds vacancies and never adds contacts.
- **Above 1** (allowed; recall first): more points are accepted, giving denser variants. Eventually two atoms come too close.
- **Hard upper bound from the hyperlattice** (`bounds.scale_bounds`):
  - Two points of classes i and j separated by the lattice vector v coexist iff W_i ∩ (W_j − perp(p_j − p_i + v)) ≠ ∅.
  - For every v with |par(p_j − p_i + v)| < d_hard, one linear programme gives the smallest scale at which this happens. The minimum over all of them is **s_max(d_hard)**.
  - `scale: auto` samples [0.5, s_max]; `[lo, auto]` sets the lower end.
  - Example, icosahedral V at a_nd = 8.045 Å: s_max(1.5 Å) = 1.31, limited by 1.34 Å V–V pairs.
  - The lower end is soft: low density is only flagged.
  - Pairs between cluster and tiling classes are skipped when the clusters clear their interior (`clear_radius`). Each generated structure is still checked against the hard distance.
- **Species choices** per type, including `null` for empty.
- **Points inside tiles (`points`).** Positions at ±t along a diagonal of a tile type, or along the edge for E. A point exists exactly when its tile exists, so its OD is the tile's OD translated by `perp(±t·d)`. Its shrink centre moves with it, so shrinking it stays safe.
  - `along: long` / `short` pick the longest or shortest signed diagonal; for prolate rhombohedra `long` is the 3-fold axis.
  - Positions are symmetric by construction (±t, all copies).

## 6. Splitting ODs by environment, and clusters

A point's perpendicular coordinate decides its whole neighbourhood. *Requiring* that certain neighbours exist is therefore an intersection of translated ODs, which is again a convex polytope computed from the hyperlattice:

```
W_centre = ⋂_{v ∈ required}  ( W_{type(p+v)} − perp(v) )      (∩ own dual OD if p is a tiling point)
```

A **cluster** is a centre position p, its `requires` offsets and `shells`:
- **`requires`** are offset representatives, expanded into their orbit under the site-symmetry group of p (`symmetry.point_group` gives the 120 signed 6×6 permutations of m-3-5).
- **`shells`** are offsets w, also orbit-expanded. A shell atom at p + w exists exactly when its centre does, so its OD is `W_centre + perp(w)`. Shells follow the centre's scale.
- **Example: Tsai-type clusters.** With p = B and `requires` = the 32 vertices of the rhombic triacontahedron (RTH, edge a_R = a_nd/√2), the centre OD is **exactly the triacontahedron scaled by 1/τ²** (volume τ⁻⁶). That gives 4.8·10⁻⁴ clusters/Å³ at a_nd = 8 Å, against 5.2·10⁻⁴ in YbCd₆ 1/1.
- **The shell census** (`qcgen spec.yaml --shells 0.5,0.5,0.5,0.5,0.5,0.5`) lists the orbits of hyperlattice points around a position. For each it gives the radius, multiplicity, face dimension k of the target and |perp| relative to the window inradius (small = present for most centres). Around B at a_nd = 8 Å, for example:

| Radius (Å) | Mult. | Target | Meaning |
|---|---|---|---|
| 5.657 | 12 | B ± eᵢ (k = 6) | icosahedron (Yb₁₂ in Tsai clusters) |
| 8.335 / 9.153 | 20 / 12 | V (k = 0) | RTH vertices (3-fold / 5-fold) |
| 8.284 | 60 | E (k = 1) | RTH edge midpoints |
| 7.786 | 30 | k = 2 | RTH face centres (2-fold) |
| 6.743 | 20 | k = 3 | prolate-tile centres along the 3-fold axes |

- **`clear_radius`** (Å) removes tiling atoms (types and points) within that distance of a cluster centre, so the cluster's own shells replace the tiling inside it.
- **Empty centres** (`species: null`) are generated as ghost atoms "X" (needed for clearing and symmetry ranking) and removed afterwards (`decoration.finalize`).
- **Merging.** Coincident atoms from different classes (e.g. a shell atom on a tile vertex) are merged, with priority clusters → points → tile types.

## 7. Phason strain and clusters: `od: tiling` vs `od: qc`

| | `od: tiling` (default) | `od: qc` |
|---|---|---|
| Centre OD | intersection of *this approximant's* strained ODs | the quasicrystal's centre OD, used unchanged in every approximant |
| Required tiling points | all present, exactly | not guaranteed; list them as shells so each cluster is complete by construction |
| Approximants that get clusters | 2/1 and higher (ratio to RT: 2/1 0.024, 3/2 0.039, 5/3 0.050, QC 0.0557) | all orders, at QC cluster density |
| Icosahedral 1/1 | **impossible**: the strain makes the complete-RTH condition empty | works |

Real 1/1 phases contain clusters on a bcc lattice whose RTH shells interpenetrate, so `od: qc` is the mode that describes them. With the example cluster (Yb₁₂ icosahedron + RTH vertices + RTH edge midpoints):
- **1/1:** **Im-3**, one cluster per primitive cell (two per cube, bcc), **Yb₂₄** per cube as in YbCd₆, shortest distance 2.83 Å.
- **2/1:** **Pa-3** with 8 clusters.

### Partial shells: a strain-aware middle ground
`requires` can list any subset of the shell. Under icosahedral symmetry only two cases occur:

- **Any orbit on the shell's surface** (20 three-fold vertices, 30 face centres or 60 edge midpoints): each imposes the same window, RT/τ² (volume τ⁻⁶). The 12 five-fold vertices add nothing, and the 1/1 stays empty.
- **The 12 five-fold apices alone:** the window is exactly **RT/τ** (volume τ⁻³), about 4× the cluster density. This is still possible in the 1/1 (ratio 0.208), the 2/1 (0.192) and the 3/2 (0.228).

Interior orbits give empty windows, because the interior of the shell can be tiled in mutually exclusive ways.

**Hybrid: `od: tiling`, `requires: [[-0.5]*6]`, `scale: 0.618` (1/τ).**
- At the QC limit this window is exactly the `od: qc` window (RT/τ² = τ⁻¹ · RT/τ).
- In each approximant it is the strained window that guarantees the 12 five-fold apices exist in the tiling. The other shell atoms come from `shells`.
- With the Yb₁₂ + RTH skeleton:

| Mode | 1/1 | 2/1 clash-free shifts | 2/1 clusters per cell over shifts |
|---|---|---|---|
| `od: qc` | Im-3 Cd₅₀Yb₁₂ | 4 of 10 | 7–10 |
| hybrid | Im-3 Cd₅₀Yb₁₂ | 8 of 10 | 4–8 (Pa-3 with 8, plus Pbcm, R3, P1 variants) |

- **Why it helps:** the strain-aware window avoids crowded cluster arrangements.
- **Drawbacks:**
  - Only the 12 apices are tiling-guaranteed.
  - The scale 1/τ is fixed by matching the QC limit, so it is not a free parameter: smaller values just remove clusters.
  - Low-cluster 2/1 variants (4–5 clusters) appear that may be less realistic. Energies decide.

## 8. What a decoration needs and what is still open

- **Inputs:**
  - the lattice type and a_nd, which can come from the QC's own diffraction (quasilattice constant);
  - species per type, point and shell;
  - optional scales, which only shrink.
- **Everything else** is derived from the hyperlattice: OD shapes, sizes and symmetry copies, cluster regions, and symmetric phason shifts.
- **Not on special positions.** Some real cluster shells are not lattice offsets; they are placed along symmetry axes with a radius (§9).
- **Which part of a shell.** Approximants occupy only some sub-orbits of a shell; these choices are enumerated and decided by energy (§9).
- **Checking.** A CIF is used only as a check: compare shells, composition and density.

### Test against a real 1/1 (Au–Al–Yb, Ishimasa et al. 2011, Im-3, a = 14.500 Å)
The generator's 1/1 edge at the quasicrystal's a_6D = 7.448 Å is 14.498 Å. Each site was lifted to the nearest ½-grid 6D offset from the cluster centre B, and that offset's orbit was generated with `od: qc`:

| Site (shell) | Real atoms per cube | Lattice-derived? | Generated with orbit shell |
|---|---|---|---|
| Yb 24g (icosahedron) | 24 | yes, B ± eᵢ | 24, all within 0.17 Å |
| M3 24g (RTH) | 24 | yes, edge-type | 24, within 0.16 Å |
| M5 12e (RTH) | 12 | yes, vertex-type | all 12 present, plus 16 extra |
| M1 48h (icosidodecahedron, 24 per cluster) | 48 | close (0.2 Å) | all 48 present, plus 72 extra |
| M8 8c (glue) | 8 | yes, exactly a prolate-centre type | all 8 present, plus 24 extra |
| M2 + M4 (dodecahedron, 3.84 Å) | 24 + 16 | **no** (nearest lattice points have \|perp\| ≈ 2.9 r_in) | not generated |
| M6 12d (icosidodecahedron, 2-fold part) | 12 | **no** | not generated |
| M7 (disordered tetrahedron) | 8 (occupancy 1/6) | **no** | not generated |

**Lessons:**
1. **Missing shells.** The dodecahedron, the 2-fold part of the icosidodecahedron and the tetrahedron are off-lattice shells. They need positional parameters (e.g. a radial factor along a symmetry axis).
2. **Over-generated shells.** A full Ih orbit of lattice offsets over-generates: the 1/1 occupies only Th sub-orbits. Each shell therefore needs its *own* OD, a sub-region of the cluster OD, rather than "exists when the centre exists".
3. **Restricting to the tiling does not fix it.** `shells[].tiling: true` intersects the shell OD with the dual OD of its target type. This loses half of M1 and all of M8 and still over-generates M5, so the 1/1 does not follow the strained tiling.

Lessons 1 and 2 are resolved by §9; with it, one variant reproduces the table above exactly.

## 9. Off-lattice shells, sub-orbits and energy screening

### Off-lattice shells
A shell atom at p + w exists iff its centre p does, so its OD is the centre OD translated by perp(w). The perpendicular part of w therefore cancels: moving the OD by perp(w) moves the acceptance test by the same amount. **Only the physical part par(w) matters, and w need not be a lattice vector.** An off-lattice shell is given as an n-D symmetry axis (`direction`) plus a `radius` in Å, and w = radius · direction / |par(direction)|. The orbit is expanded as for lattice shells:

| Axis | n-D direction (icosahedral, centre B) | Orbit |
|---|---|---|
| 5-fold | `[1,0,0,0,0,0]` | 12 (icosahedron) |
| 3-fold | `[-½,-½,-½,-½,-½,½]` | 20 (dodecahedron) |
| 2-fold | `[1,-1,0,0,0,0]` | 30 (icosidodecahedron) |

A `radius` together with a lattice `offset` moves that shell radially along the same axis. The radius is one free parameter per shell. Give a list to enumerate several values; relaxation during screening refines it in any case.

### Sub-orbits
The Ih orbit of a shell is one set per *cluster*. A cubic approximant, however, has only T_h (m-3, order 24) symmetry, so its clusters may keep only some of the T_h orbits into which the shell splits:

| Shell | Ih orbit | T_h sub-orbits | Au–Al–Yb 1/1 uses |
|---|---|---|---|
| icosahedron (5-fold) | 12 | 12 | all |
| icosidodecahedron, lattice type `[½,-½,½,-½,½,0]` | 60 | 24 + 12 + 24 | one 24 (M1) |
| 2-fold axes (off-lattice) | 30 | 6 + 24 | 6 (M6) |
| RTH 3-fold vertices `[½,-½,½,½,½,½]` | 20 | 8 + 12 | 12 (M5) |
| glue `[½,0,½,0,½,0]` | 20 | 12 + 8 | 8 (M8) |

The subgroup H is computed from the hyperlattice: the elements of the point group that map the approximant's cell axes onto themselves. All cubic orders share the same axes, so one H serves 1/1, 2/1, 3/2 and higher. `suborbits: enumerate` gives every union of up to `max_suborbits` sub-orbits plus "all". The joint choices over all shells and radii are the **decoration variants**. Choices related by an element that normalises H are kept once, which has no effect for T_h ⊂ Ih because T_h is its own normaliser.

### Energy decides, the CIF validates
The variants are generated like any other candidates (all orders and shifts), deduplicated together, then relaxed and ranked:

- **Screening** (`qcgen --screen`, `mlip_learning.prescreen`):
  - calculator: a MACE foundation model, any ASE calculator factory (e.g. the fine-tuned MACE of the loop), or EMT for tests;
  - optional cell relaxation;
  - formation energy against the elements (computed with the same calculator);
  - energy above the lower hull of the screened set plus the elements, because variants differ in composition (a dropped sub-orbit is a set of vacancies).
- **No selection here:** energies and ranks are descriptors. DFT selection is diversity-first and happens downstream (`select_for_dft.py`, recall first).
- **Validation (`tests/test_variants.py`):**
  - The variant `M1{2};M5{1};M8{1};M6{1}` with dodecahedron radius 3.83 Å and M6 radius 5.77 Å reproduces **all 168 ordered sites** of the Au–Al–Yb 1/1: 168 atoms, no extras or misses, every site within 0.5 Å, using no CIF.
  - In the full 1296-variant search, the best match has zero errors.
  - The CIF is only used to score.
  - Only the disordered M7 tetrahedron (occupancy 1/6) is left out. It could be added as an off-lattice 3-fold shell with `suborbits` choosing 4 of 8, which is a disorder model rather than an ordered decoration.

**Whether energy finds this variant is the open question.** Whether the MACE hull puts the real variant lowest is the actual test of the CIF-free route. It needs MACE, which is not installed in flowOtter_venv, and the real chemistry (mixed Au/Al sites → `species` lists). The screening should run as a Slurm job, not on the login node.

## 10. Benchmark: Yb–Cd and Ca–Cd (literature validation)

The benchmark decoration (`qc_approximants/benchmark.py`, `tsai_spec`) uses only the hyperlattice plus:
- the quasilattice constant;
- two off-lattice radii in units of a_R (dodecahedron 0.727 a_R, 2-fold icosidodecahedron part 1.095 a_R), set once from the Au–Al–Yb 1/1 and transferred unchanged;
- the Yb–Yb distance of the AR pair (0.627 a_R).

Its building blocks follow Takakura et al. (2007):
- an RTH cluster at B with the five-fold-cut centre window;
- Cd glue on tile vertices and edge midpoints outside the clusters;
- a Yb pair on the long diagonal of every prolate rhombohedron (the AR unit).

The phason shift is the most symmetric one with the most clusters, chosen without data. The reference files in `benchmarks/data/` are read only by `validate.py`.

### Five-fold cut of the cluster-centre window (`clusters[].min_separation`)
The RT/τ² centre window lets two clusters sit one a_R apart along a five-fold axis (an "a-linkage"). This linkage never occurs in i-YbCd or i-R–Cd, where clusters are linked only along the 2-fold (b) and 3-fold (c) axes.

`min_separation` cuts the window by the slab |n·(y − c)| ≤ |perp v|/2 for every lattice vector v that is physically shorter than the separation and whose two windows overlap. That is the smallest cut that keeps the window's symmetry, and it is derived from the hyperlattice alone. With min_separation = 1.8 a_R (between a_R and c = 2.38 a_R) only the 12 five-fold vectors are cut. This reproduces Takakura's "triacontahedron τ⁻² with five-fold tips cut away", for which no cut size is published. Phason strain shortens some vectors in low orders (9.5 Å pairs in the 2/1 and 5/3); the cut removes those too.

### Results
| Check | Reference | Result |
|---|---|---|
| G1, 1/1 | YbCd6, ICSD 416810, Im-3 | **160/160** ordered sites, no extras, max 0.51 Å (unrelaxed); 2 clusters |
| G2, 2/1 | Ca13Cd76, ICSD 411887, Pa-3 (Gómez & Lidin) | 8 clusters at the right positions (Pa-3 shift found by the symmetry scan); **680/680** ordered sites generated, including the 8 AR Ca and all glue Cd (max 0.43 Å); **341 extras** from the full M1 (icosidodecahedron) and rth3 (RTH 3-fold vertex) orbits |
| Quasicrystal limit, cluster centres | i-DyCd patch (Yamada et al. 2016) | centre density 4.47 vs 4.61 × 10⁻⁴ Å⁻³; c- and b-links per centre 5.55 / 5.84 vs 5.81 / 6.06; no a-links. Without the cut: 5.70 × 10⁻⁴ and forbidden 5.6 / 9.5 Å links. |
| Tetrahedron | — | disordered, not generated (YbCd6 Cd2; Ca13Cd76 Cd1–6) |

**Environment-dependent shell sites (solved; see below).** The icosidodecahedron and the RTH 3-fold vertices are not fixed per cluster: which sites exist depends on the cluster's neighbours. In the 1/1 every cluster has 8 c-links and 6 b-links, so a fixed T_h sub-orbit works:
- M1: 24 = 8 c-links × 3;
- rth3: 12 = 20 − 8;
- 2-fold sites: 6 = the 6 b-links.

In the 2/1, clusters have different environments, so the 1/1 choice transferred to the 2/1 misses 32 sites and adds 176. Takakura's model handles this with OD segments labelled by environment (sites c, d and e: b- and c-linked). The hyperlattice form of that rule is a shell window equal to the centre window ∩ (centre window − perp v) for the link vector v (neighbour present), or its complement (neighbour absent). This is the next generator feature.

### Link conditions and shell priority (`shells[].link`, `shells[].yields_to`)
A shell atom can be conditioned on the cluster's environment.
- **The condition:** `link: {type: b|c, when: present|absent, axis: 0|1}` keeps the atom for a cluster iff that cluster has (or lacks) a b-linked (2-fold, 2.753 a_R) or c-linked (3-fold, 2.384 a_R) neighbour. The neighbour must lie along the atom's nearest (`axis: 0`) or second-nearest (`axis: 1`) axis of that type.
- **In perpendicular space** this is the shell OD intersected with the centre OD translated by the link vector, or minus that region.
- **How it is evaluated:** in physical space from all cluster centres and all images. An atom is kept if any cluster or shell claims it, so shared sites are handled correctly.
- **Priority:** `yields_to: [shell]` removes an atom when an atom of the named shell lies within `yield_radius` (1.5 Å). This encodes two alternative positions of one site.
- **Enumeration:** `link: enumerate` gives always, b±, c± and c±(second axis) as variants.

**One rule set reproduces both reference structures exactly** (`benchmark.TSAI_RULES`, with the five-fold cut):

| Shell | Rule | Physical meaning |
|---|---|---|
| M1 (displaced icosidodecahedron vertex) | `link: {type: c, when: present, axis: 1}` | the vertex is pushed off its 2-fold axis by a c-linked neighbour |
| rth3 (RTH 3-fold vertex) | `link: {type: c, when: absent}` | c-linked clusters share that region (the OR), so the vertex is absent there |
| ido2 (on-axis icosidodecahedron vertex) | `yields_to: [M1]` | each vertex exists once, either on its axis or displaced |

| Reference | Result with TSAI_RULES (no structural input) |
|---|---|
| YbCd6 (1/1) | 160/160 ordered sites, 0 extra, 0 duplicates, shortest distance 2.62 Å |
| Ca13Cd76 (2/1) | 680/680 ordered sites, 0 extra, 0 duplicates, shortest distance 2.63 Å, 8 clusters |

These rules are not defaults. The recall-first spec (`tsai_spec`) enumerates all link conditions and both centre ODs, and the recall test asserts that the exact structure is among the candidates.

A naive full shell orbit is physically impossible (M1 atoms 1.14 Å apart, ido2 0.58 Å from M1), so such variants are pruned as hard impossibilities.

### Inner tetrahedron (`clusters[].inner`)
The Cd4 tetrahedron at the cluster centre breaks the icosahedral symmetry and is orientationally disordered.
- **YbCd6:** 12 refined sites at 1.73 Å, each 1/3 occupied. They lie 11–15° off the 5-fold axes, and no four of them form a tetrahedron.
- **Ca13Cd76:** 12 sites at 1.75–1.91 Å, 26–37 % occupied.

It is therefore not an OD feature. It is placed in `finalize` at every cluster centre, as a variant axis:

| Option | Meaning |
|---|---|
| none | empty centre |
| `d0`…`d9` | the 10 regular tetrahedra inscribed in the 20 3-fold (dodecahedron) directions; the 2 cube-aligned ones are included |
| `r<seed>u` | a seeded uniform random rotation, the same for every cluster |
| `r<seed>i` | independent random rotations per cluster (cluster order fixed by position) |

`radius` takes a number, a list or `{range, n}`; `n_random` sets the seed count, and `patterns` and `include_empty` select the options.

**Recall check** (`benchmark.inner_recall`, placing each option at the reference cluster centres):
- the best random orientation is within 0.53 Å of the disordered YbCd6 sites;
- the symmetric options are about 1 Å off;
- about 8 % of random orientations fall within 0.8 Å.

The random options are the ones that achieve recall here; MLIP relaxation finds the local minima.

With the tetrahedron, the TSAI_RULES 1/1 is exactly Yb24Cd144 = YbCd6, and the 2/1 exactly Yb104Cd608 = Yb13Cd76. The shortest distance in the 2/1 is 2.38 Å.

### Composition axes
- **Species per shell, type or point:** a species list is enumerated as choices, and `null` means empty.
- **`shells[].species_by_suborbit: true`:** the species is chosen independently per T_h sub-orbit of the shell, giving ordered chemical decorations. For example, a 20-site shell splits into 12 + 8, each with its own species list. The groups are named `<cluster>.<shell>#k`; link conditions and priorities still act on the whole shell.
- **`substitution`** (spec top level, random partial substitution): `[{from, to, fraction (list or {range, n}), n_random, seed, sites (class-label prefixes), include_pristine}]`.
  - Every generated structure also appears with that share of the eligible `from` atoms replaced.
  - The pattern is fixed by the seed and the shift index.
  - The fraction is part of the `series_id`; the seeds are members of the series.
  - No-op substitutions are skipped.
  - Records carry `substitution`, `substitution_seed` and `n_substituted`.
- **Composition window:** `constraints.soft.composition` only adds a flag.
- **Example** (`examples/ybcd_target.yaml`): Yb/Cd on the AR pair sites, plus Yb→Cd substitution there. Yamada et al. 2016 refined mixed R/Cd occupancy on these double-Friauf sites.

---

# Part II: Practical reference

## Install and test
```bash
git clone <gitlab-url>/qc_approximants.git
cd qc_approximants
pip install -e ".[test]"
pytest -q -m "not slow"      # fast tests (~6 min)
pytest -q                    # + slow literature benchmarks (~15 min; need benchmarks/data, see below)
```
- **Dependencies:** numpy, scipy, ase, pyyaml, spglib and pymatgen (StructureMatcher).
- **Python:** ≥ 3.9 (tested with 3.13).
- **Benchmark data:** the literature structures used by the benchmark tests are **not in git**; some are licensed (ICSD). Place them as described in `benchmarks/data/README.md`. Without them, those tests are skipped.
- **Screening:** `qcgen --screen` / `io.run_and_screen` need the separate `mlip_learning` package, which provides the MLIP relaxation. Without it, that call raises a clear ImportError; generation does not need it.

## Command line
```bash
qcgen spec.yaml --out DIR [--jobs N] # generate (N parallel variant workers); writes DIR/structures/*.extxyz and DIR/candidates.json
qcgen spec.yaml --out DIR --screen   # also relax + rank (spec: screening); writes structures_relaxed/
qcgen spec.yaml --variants           # list decoration variants (sub-orbit choices, radii) and shell sizes
qcgen spec.yaml --dry-run            # sample + prefilter only, print expected atom counts
qcgen spec.yaml --types              # list dual-face types (name, aliases, k, copies, measure, QC density)
qcgen spec.yaml --shells 0.5,0.5,0.5,0.5,0.5,0.5 --rmax 9.5 --perp-max 1.0   # shell census around a position
```

## Spec: dual mode (recommended)
```yaml
hyperlattice: {preset: icosahedral, centering: P, a_nd: 8.0}   # dual mode needs a hypercubic P lattice
decoration:
  mode: dual
  variant_sampling: {max: 200, method: stratified, seed: 0, min_per_option: 1}   # cap; every option covered
  types:                                  # names from `qcgen --types` or aliases (C_prolate, C_oblate, …)
    V: {species: [Cd, Zn]}                # species choices are enumerated; null = empty
    E: {species: Cd, scale: auto}         # fixed, [min, max], auto = [0.5, s_max(d_hard)] or [lo, auto]
    C_prolate:
      species: null                       # tile centre empty …
      points:                             # … but ±t along the long diagonal is occupied
        - {along: long, t: 0.19, species: Yb, scale: 1.0, name: pro_diag}   # along: long | short | edge
  clusters:
    - name: tsai
      centre: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
      od: qc                              # tiling (exact, strained) | qc (QC-level OD in all orders)
      requires: [[-0.5,-0.5,-0.5,-0.5,-0.5,0.5], [-0.5,-0.5,-0.5,-0.5,-0.5,-0.5]]   # orbit representatives
      species: null                       # centre atom (null = ghost, removed)
      scale: 1.0                          # shrinks the centre OD; shells follow
      clear_radius: 7.0                   # Å; removes tiling atoms inside the cluster
      min_separation: [null, 10.2]        # variant axis: uncut and five-fold-cut centre OD (Å)
      shells:
        - {name: ico, offset: [1, 0, 0, 0, 0, 0], species: Yb}   # orbit-expanded (12 here)
        - {name: M1, offset: [0.5,-0.5,0.5,-0.5,0.5,0], link: enumerate}   # or {type: c, when: present, axis: 1}
        - {name: ido2, direction: [1,-1,0,0,0,0], radius: {range: [5.9, 6.5], n: 3}, yields_to: [M1]}
        - {name: rthE, offset: [0.5,-0.5,0,0.5,0.5,-0.5], species: [Cd, Mg], species_by_suborbit: true}
      inner: {kind: tetrahedron, species: Cd, radius: 1.75, n_random: 8}   # Cd4: empty / 10 symmetric / random
        - {name: dod, direction: [-0.5,-0.5,-0.5,-0.5,-0.5,0.5], radius: [3.7, 3.85], species: Au}  # off-lattice
        - {name: M1, offset: [0.5,-0.5,0.5,-0.5,0.5,0], suborbits: enumerate, max_suborbits: 1,
           include_all: true, species: Au}                       # or suborbits: [[0], [1, 2]] explicitly
  subgroup: cubic                         # sub-orbit subgroup: cubic (T_h) | {axes: [[x,y,z], …]}
windows: {boundary: auto}                 # auto | generic | open | closed
orders: ["1/1", "2/1"]
cell: primitive                           # primitive | conventional (cubic)
phason: {n_shifts: 2, mode: random, seed: 0, symmetric: 2, symmetric_denominator: 4, cluster_centred: true}
constraints:
  hard:                                   # the only reasons to reject (recall first)
    min_distance: 1.5                     # Å, physical overlap (number or {default, A-B})
    max_atoms: 1200                       # atom budget of the campaign
    reject_singular: false
  soft:                                   # recorded in `flags`, never a rejection
    density: [0.01, 0.08]                 # Å⁻³ (QC-limit estimate and per structure)
    composition: {Yb: [0.1, 0.2]}
    min_distance: {default: 2.5, Yb-Yb: 3.3}
  # legacy flat keys are soft (max_atoms and reject_singular are hard)
sampling: {method: lhs, n: 3, seed: 0}    # lhs | random | grid over the scale ranges
substitution:                             # optional random partial substitution (composition axis)
  - {from: Yb, to: Cd, sites: [C_prolate.0], fraction: [0.25, 0.5], n_random: 2, seed: 0}
screening:                                # used by --screen
  calculator: {kind: mace_mp, model: medium, device: cpu}   # | {kind: emt} | {kind: import, factory: "mod:fn", kwargs: {}}
  relax: {fmax: 0.05, steps: 200, cell: false}
  references: {}                          # optional elemental eV/atom; else computed with the calculator
  group_by: [order]                       # rank within these record fields
```

## Spec: legacy mode
`sites: [{name, position (n-D), species}]` plus `windows: {shape: canonical | sphere | custom, scale: {site: value or [min, max]}, boundary}`. Each site has an independent window, and scales above 1 are allowed. Use it for exploratory or non-hypercubic lattices (generic `{basis, E_par, E_perp, centering}` plus explicit `orders: [{label, vectors}]`).

## What a run does
1. **Sampling.** Sample scale sets (one value per type, point set and cluster) and enumerate species choices.
2. **Prefilter.** Build the unstrained ODs and apply the QC-limit density and composition prefilter (`ρ = Σ vol(W)/|det B|`). This is an overestimate when classes coincide or are cleared; the final checks are exact.
3. **Per approximant:**
   - Build the strained ODs and drop flat ones.
   - Collect the shifts: u = 0, the cluster-centred shifts, the N most symmetric scan shifts, and random shifts.
   - Desingularize each shift (auto mode), generate, merge coincident atoms, apply clearing and ghost removal.
   - Check min distances per pair, density, composition, space group and `max_atoms`.
Steps 1–3 run once per decoration variant.

4. **Deduplication** with StructureMatcher across all variants (rejected as `duplicate_of`).
5. **Screening** (`--screen` only): relax, then formation energy, hull distance and rank as descriptors. Nothing is dropped.

## Running large sets (performance)
- **Parallel variants:** `qcgen spec.yaml --out DIR --jobs N`, or `parallel: {n_jobs: N}` in the spec. The default is `$SLURM_CPUS_PER_TASK`, else 1. Decoration variants run in N worker processes (fork). Set `OMP_NUM_THREADS=1` so NumPy does not oversubscribe the cores.
- **Progress and partial results:**
  - Each finished variant prints one line (variant, generated, accepted, seconds).
  - Its accepted structures are written to `DIR/structures/` immediately, and its records appended to `DIR/candidates.partial.jsonl`. A job killed by a time limit keeps everything finished so far.
  - At the end, duplicates across variants are removed (their files deleted; the records keep `duplicate_of`), then `candidates.json` and `series.json` are written and the partial file is removed.
- **Cost per structure** (i-YbCd, one variant, order and shift):
  - 1/1: about 6 s;
  - 2/1: about 40 s;
  - the main cost is the desingularization chamber search, i.e. building and symmetry-checking each candidate chamber.
  - Window margins and chamber keys come from a cached table of perpendicular coordinates (`generate.PerpTable`); cluster neighbour lists use only the cluster centres.
- **Login nodes** may limit CPU time per process (20 min on our cluster). Run real sets as Slurm jobs with `--cpus-per-task=N` and `qcgen ... --jobs N`.
- **`decoration.variant_sampling.max`** is a hard cap. Coverage of every option needs only (largest axis) × `min_per_option` variants; a warning is printed if `max` is smaller.

## Outputs
`DIR/structures/<order>_s<scale>_c<species>_p<shift>.extxyz`, with per-atom arrays:
- `site_class`: e.g. `V[-]`, `E[3]`, `C_prolate.0[013+4]`, `tsai.ico[7]`;
- `nd_coords`: n-D fractional coordinates.

`DIR/candidates.json` holds the spec, counts, timings and one record per candidate:
- **Structure:** `order`, `scales`, `species`, `formula`, `composition`, `density`, `min_distances`, `spacegroup`, `cell_lengths`.
- **Shift:** `shift_kind` (zero / cluster / symmetric / random), `shift_u`, `gamma`, `window_margin`, `singular`, `n_boundary_points`, plus `desingularized`, `shift_requested` and `desingularize_direction` when the shift was moved.
- **Decoration:** `n_merged`, `n_cleared`, `n_clusters`, `n_link_removed`, `n_yielded`, `cluster_links` (a-/b-/c-linkages per centre and shorter ones), `cluster_density`.
- **Series and convergence:** `series_id` (same decoration hypothesis across orders and shifts), `phason_strain` (‖A‖, → 0 with order), `order_index`.
- **Status:** `accepted` (passes the hard constraints), `reasons` (hard failures), `flags` (soft deviations, recorded only), `duplicate_of`.
- **Variant:** `variant` (e.g. `dod@3.83;M1{2};M6@5.77{1}`; `{…}` = sub-orbit indices, `@` = radius) and `variant_index`; ids get a `_v###` suffix when there are several variants.
- **Screening (descriptors only):** `energy_per_atom`, `formation_energy`, `e_above_hull`, `screen_rank`, `max_force`, `relax_converged`, `max_displacement`, `min_distance_relaxed`, `prescreen_ok` (false only for failed or collapsed relaxations), `path_relaxed`; `references` at the top level.

`DIR/series.json` maps `{series_id: {variant, scales, species, members: {order: [ids]}, rejected: {...}}}`.

### Hand-off to downstream workflows
`candidates.json`, `series.json` and the extxyz files are the whole interface. A downstream workflow typically:
1. relaxes the candidates with an MLIP (descriptors only; nothing is dropped);
2. picks a diverse subset per series for DFT;
3. evaluates the higher orders of each series with the trained models.

## Modules

| Module | Content |
|---|---|
| `hyperlattice.py` | `HyperLattice`, presets (icosahedral P/F/I, Fibonacci, octagonal), centring |
| `approximant.py` | approximant vectors, phason strain, integer reduction (S, H, M), LLL, convergents |
| `window.py` | polytope/sphere ODs, canonical window, `zonotope`, `intersect_polytopes`, shrink about a centre, translation, signed distance, symmetry directions |
| `symmetry.py` | `point_group` (signed permutations preserving E_par), `stabilizer`, `orbit`, `face_set`, `shells` |
| `decoration.py` | `SiteGroup`, dual-face `face_types`, types/points/clusters, off-lattice shells, `cubic_subgroup`, `suborbits`, `shell_choices`/`variants_from_spec`, `finalize` (clearing, ghosts), `cluster_centred_shifts`, `describe` |
| `validate.py` | `load_reference` (CIF with labels/occupancies), `compare_to_reference` (48 cubic settings, per-label match/extra report), `read_patch`, `cluster_statistics`, `shell_profile` |
| `benchmark.py` | Tsai benchmark spec (`tsai_spec`), `build`, `validate_reference` (YbCd6, Ca13Cd76), `qc_limit_centres` (i-R–Cd patches) |
| (external) | MLIP screening and fingerprints/diversity selection live in the separate `mlip_learning` package; `io.run_and_screen` / `qcgen --screen` call it when installed |
| `bounds.py` | `scale_bounds` (s_max of the acceptance cutoff from the hyperlattice), `shell_overlap` (impossible variants) |
| `generate.py` | accepted points, `window_margin`, `selection` (chamber id), `generate` (with merging) |
| `phason.py` | `desingularize`, `symmetric_shifts`, `symmetry_order` |
| `density.py` | QC-limit densities and composition |
| `sampling.py` | scale sampling, species choices, random/grid shifts |
| `checks.py` | distances, density, composition, spglib, duplicates |
| `io.py` | spec loading (variants), `build_windows`, `run`, `run_and_screen` |

## Examples

| File | What it shows | Result |
|---|---|---|
| `examples/icosahedral_dual.yaml` | tiling decoration V (Cd/Zn) + E (Cd, shrunk) + Yb pairs on prolate long diagonals | 2/1 structures around 0.033 Å⁻³, shortest distance 2.59 Å, Pa-3/R3/P1; 88 s |
| `examples/tsai_cluster_skeleton.yaml` | cluster-only Tsai skeleton (`od: qc`) | 1/1 Im-3 Cd₅₀Yb₁₂ (primitive cell), 2/1 Pa-3 Cd₄₀₀Yb₉₆; shortest distance 2.83 Å; 23 s |
| `examples/tsai_variants.yaml` | Tsai cluster with off-lattice dodecahedron and 2-fold shells, sub-orbit enumeration, MACE screening | 216 variants (× 2 species choices); not screened yet (needs MACE) |
| `examples/icosahedral_minimal.yaml` | legacy mode with independent V/B windows | many clash rejections |
| `examples/fibonacci.yaml` | 1D legacy example | — |

## Validated by tests

| Area | Checks |
|---|---|
| Algebra | projector orthonormality, `perp'(L) = 0`, unimodular `[S M]`, edge ratio τ between orders |
| Known tilings | Fibonacci p long + q short; Ammann–Beenker 7 / 41 / 239 vertices; AKN 32 / 136 / 576 vertices; shortest AKN distance 0.5628 a_R; density converges to the QC value |
| Singular windows | margin and boundary count independent of scale; desingularized 2/1 is R3 with 136 atoms; scan finds Pa-3 (2/1), I2₁3 (canonical 1/1) and Im-3 (scaled 1/1); auto runs contain no singular candidates |
| Dual ODs | point-group orders 120/16/2; icosahedral type counts 1/6/15/10/10; Euler characteristic 0 and exact tile volumes (octagonal 3/2, icosahedral 1/1 and 2/1); densities 1:3:3:1 and τ:1; shrinking gives subsets; scale > 1 refused; tile points |
| Clusters | centre OD = RT/τ² (volume τ⁻⁶); strained 1/1 tiling OD is empty; census finds the icosahedron at a_R; Tsai skeleton gives Im-3 / Pa-3; clearing and ghost removal |
| Benchmark | five-fold cut removes a-links; YbCd6 160/160; Ca13Cd76 680/680 sites generated with 8 clusters; 5/3 centre density and linkages match i-DyCd |
| Variants | T_h has order 24; sub-orbit splits 12 / 24+12+24 / 8+12 / 6+24; off-lattice radius exact; variant counts; **Au–Al–Yb 1/1 reproduced site by site (168 atoms)**; EMT screening ranks and selects |

## Limitations
- **Dual mode needs a hypercubic P lattice.** F/I centring (e.g. i-AlPdMn-type F) needs the dual cell of that lattice, which is not implemented yet.
- **Variant counts multiply** (link options × radii × centre ODs × …). Use `decoration.variant_sampling` (stratified; every option covered). A fully enumerated 2/1 is ~1–2 min per variant.
- **Tetrahedron:** it is not part of cut-and-project, so its orientations are sampled. Inter-cluster orientational order (the low-T 1/1 superstructures) is covered only through random independent patterns in larger cells, not by explicit supercell enumeration.
- **Substitution is random at a given fraction.** Ordered substitutions come from `species_by_suborbit` or from species lists per group; the tiling types (V/E) have no per-copy split yet.
- **Sub-orbits under T_h** only apply to cubic approximants. Link conditions are the general, order-independent replacement.
- **`scale_bounds`** uses the unstrained perp map; approximants rely on the per-structure hard check. It takes tens of seconds for large cluster decorations.
- **Speed.** Desingularization and symmetric scans scale with the number of ODs and atoms; a fully decorated 2/1 (~1100 atoms) takes about 10 s per shift.
- **QC-level prefilter densities ignore merging and clearing.**
