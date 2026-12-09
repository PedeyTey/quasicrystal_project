# Benchmark data (not in git)

The recall benchmarks (`tests/test_benchmark_ybcd.py`, `tests/test_inner_composition.py::test_inner_recall_ybcd6`) compare generated structures with published ones. Those files are **not distributed** with this repository: the ICSD files are licensed, and the others are journal supplementary material.

Place them here with exactly these names. Tests that need them are skipped when they are missing. The generator itself never reads them; they are validation only.

| File | Source | Content |
|---|---|---|
| `YbCd6.cif` | ICSD 416810 | 1/1 approximant, Im-3, a = 15.567 Å |
| `Ca13Cd76.cif` | ICSD 411887 (Gómez & Lidin) | 2/1 approximant, Pa-3, a = 25.34 Å |
| `Yb5Cd25_6.cif` | ICSD 129250 (Buganski et al., Acta Cryst. B 80, 84 (2024)) | rhombohedral physical-space model (reference only) |
| `rcd/dycd.cif`, `rcd/gdcd.cif`, `rcd/tmcd.cif` | Yamada et al., PRB 94, 060103 (2016), Supplemental Material | 80 Å patches of the i-R–Cd quasicrystals |
| `rcd/dycd-centers.cif`, `rcd/gdcd-centers.cif`, `rcd/tmcd-centers.cif` | same | cluster centres of those patches |
