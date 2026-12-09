# Higher-Order Graph Representation and Graph-Colouring-Based Sparse Stiffness Reconstruction for a Dragonfly-Inspired Architected Wing Lattice

![LAMMPS](https://img.shields.io/badge/LAMMPS-Force%20Engine-blue?style=for-the-badge)
![Structure](https://img.shields.io/badge/Dragonfly-Forewing%20Lattice-black?style=for-the-badge)
![Hypergraph](https://img.shields.io/badge/Hypergraph-Bonds%20%7C%20Angles%20%7C%20Dihedrals-orange?style=for-the-badge)
![Colouring](https://img.shields.io/badge/Distance--2-Graph%20Colouring-red?style=for-the-badge)
![Analysis](https://img.shields.io/badge/Static%20%7C%20Modal%20%7C%20Flapping-Sparse%20Stiffness-purple?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-Geometry%20%26%20Solver-yellow?style=for-the-badge)
![OVITO](https://img.shields.io/badge/OVITO-Visualization-green?style=for-the-badge)
[![DOI](https://img.shields.io/badge/DOI-10.64898%2F2026.12.07.772061-blue?style=for-the-badge)](https://doi.org/10.64898/2026.12.07.772061)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-Preprint-b31b1b?style=for-the-badge)](https://www.biorxiv.org/content/10.64898/2026.12.07.772061v1)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey?style=for-the-badge)](http://creativecommons.org/licenses/by-nc/4.0/)

This code builds a **three-dimensional, corrugated dragonfly forewing lattice** in LAMMPS and gets its **exact-pattern sparse stiffness matrix from LAMMPS forces alone**. It then uses that matrix for static, modal and quasi-static flapping analyses, with stresses recovered in LAMMPS.

**How the lattice is built**
- **Planform.** The wing is a *Sympetrum vulgatum* forewing, 28.8 mm span, with a published chord profile.
- **Longitudinal veins.** Eight veins (four leading-edge, four posterior) run from the root, alternating as ridges and valleys. There is also a root vein, a margin vein, the nodus and a pterostigma.
- **Cross veins.** Near the leading edge they form ladder cells. In the posterior regions they form a Voronoi network (the Hoffmann et al. model, with Lloyd relaxation and anisotropic growth).
- **Membrane.** A constrained Delaunay triangulation (Triangle) in which every vein segment is a triangle edge.
- **Corrugation.** Pleats open from the root and leading edge towards the tip and trailing edge, with a maximum depth of 425 µm.
- **Materials.** The veins are hollow, tapered cuticle tubes (E = 6 GPa). The membrane (E = 3.75 GPa) varies in thickness, and the pterostigma is heavy.

**What the method does**
- It represents the lattice as a **hypergraph** whose hyperedges of order 2, 3 and 4 are the LAMMPS bonds, angles and dihedrals.
- The **clique expansion** of that hypergraph (the interaction graph) fixes the block-sparsity of the stiffness matrix K.
- A **distance-2 colouring** of the interaction graph groups nodes that can be perturbed together.
- **Coloured central differences** of LAMMPS forces give the full sparse K from **6C instead of 6N** force evaluations.

**Main results**
- **Colouring.** For a 7,694-node wing, 27 colours suffice (162 force evaluations instead of 46,164), a **285-fold reduction**. Smallest-last ordering lowers this to 23 colours.
- **Accuracy.** The coloured matrix is **bit-for-bit identical** to the one-node-at-a-time matrix.
- **Scaling.** When the mesh is refined to 29,187 nodes, the colour count only rises to 28.
- **Wing response.** The baseline wing has a spanwise/chordwise stiffness ratio of **23**, a first bending mode at **127.6 Hz** (about 4× the wingbeat), and a tip deflection of **1.21 mm** at stroke reversal.
- **Effect of corrugation.** Without corrugation, spanwise stiffness drops **13.5-fold** and the first mode falls to the wingbeat frequency.
- **Effect of resilin joints.** Resilin joints change the global response by only about 1 %.

<img width="1920" height="1080" alt="DRAGON FLY" src="https://github.com/user-attachments/assets/41e14bb7-0b0b-4f2a-971c-3ed1647f4cf9" />


---

## Physics

Particle codes compute forces but not Hessians. This model uses LAMMPS only as a **force engine** and builds K by finite differences.

- **Interactions.** The lattice has only bonded interactions and a zero pair style:
  - **Order 2 (bonds):** stretching of veins and membrane edges, using `bond_style harmonic/restrain`.
  - **Order 3 (angles):** vein bending (Euler–Bernoulli), using `angle_style harmonic`. For near-straight veins (θ₀ ≥ 179.9°) it uses `cosine` instead.
  - **Order 4 (dihedrals):** membrane bending across shared triangle edges (thin-plate rigidity), using `dihedral_style harmonic`.
- **Membrane.** Membrane edges add the stiffness of an equilateral spring network equivalent to an isotropic sheet of thickness t. This gives an effective Poisson's ratio of 1/3.
- **Sparsity.** Each hyperedge touches only the 3×3 blocks of its own nodes, so K has the pattern of the interaction graph. For the baseline wing that is 905,130 structural non-zeros, or 0.17 %.
- **Colouring condition.** Each node may have at most one perturbed node in its closed neighbourhood. The colouring is greedy, with nodes visited largest-first by neighbourhood size.
- **Boundary conditions.** The 44 root nodes are clamped. K_ff is factorised once by sparse LU (SuperLU) and reused for every load case.
- **Dynamics.** The mass matrix is diagonal (lumped nodal volumes). Modes come from shift-invert Lanczos (ARPACK).
- **Flapping.** The flapping analysis is quasi-static, at 16 phases per stroke. Each phase applies centrifugal and Euler inertial loads plus a quasi-steady normal air load.
- **Stresses.** Stresses are the LAMMPS per-atom virial, taken as the linear response along u and patch-averaged over each node's bonded one-ring. Vein axial stress is computed from the linearised strain.

---

## Loading and Regime

The model is dimensionless.

| Unit | Symbol | Value |
| --- | --- | --- |
| Length | l₀ | L_w / 100 = 288 µm |
| Stress | P₀ | 1 GPa |
| Density | ρ₀ | 1200 kg m⁻³ |
| Time | τ | 3.155 × 10⁻⁷ s |
| Force | F₀ | 82.9 N |

| Process | Value | Treatment |
| --- | --- | --- |
| Wingbeat (hovering) | 32.3 Hz, ±30° | Quasi-static, 16 phases |
| First bending mode (corrugated) | 127.6 Hz | f_w/f₁ = 0.25, so quasi-static holds |
| First bending mode (flat) | 31.4 Hz | f_w/f₁ = 1.03, so quasi-static fails (flagged) |
| Peak inertial / peak air load | 2.4 | Published range 1.5–3 |
| Stiffness contrast, stretching vs bending | about 10⁶ | Why explicit MD and minimisation are impractical |

---

## Wing Lattice

| Parameter | Script keyword | Default | Role |
| --- | --- | --- | --- |
| Flat wing | `--flat` | off | Same veins, no corrugation (z ≡ 0) |
| Resilin joints | `--resilin` | 1.0 (off) | Stiffness factor at cross-vein ends on valley veins (0.02 in the paper) |
| Nodus | `--nodus` | 0.2 | Angle-stiffness factor of the nodus joint |
| Pterostigma | `--no_pterostigma` | on | Removes the heavy pterostigma cell |
| Growth | `--growth` | 1.4 | Spanwise stretch of the Voronoi cells |
| Cell area | `--cell_area` | 1.6 | Base Voronoi cell area A₀ (l₀²) |
| Membrane bending | `--mem_boost` | 10 | Membrane-bending factor β |
| Output | `--out` | – | Name of the LAMMPS data file |

| Solver option (`wing_solve.py`) | Default | Role |
| --- | --- | --- |
| `--f_hz` | 32.3 | Flapping frequency (Hz) |
| `--phi_deg` | 30 | Flap half-amplitude (°) |
| `--CN` | 1.5 | Normal-force coefficient of the air load |
| `--aero` | 1 | Set to 0 for inertia only |
| `--tag` | – | Prefix of the output files |

---

## Default System Size (baseline wing, h_m = 0.7 l₀)

| Component | Count |
| --- | --- |
| Nodes N | 7,694 |
| Bonds, E₂ (of which vein segments) | 22,699 (5,270) |
| Angles, E₃ | 8,080 |
| Dihedrals, E₄ | 20,972 |
| Creased pleat edges (no dihedral) | 1,291 |
| Closed-neighbourhood size | 5–22 (mean 13.1) |
| Colour bounds | 22 ≤ C ≤ 64 |
| Colours C (largest-first) | 27 |
| Total mass | 3.87 mg |

**Atom types:** 1 membrane, 2 cross/margin vein node, 3 main vein node, 4 root (clamped), 5 pterostigma.
**Bond types in the OVITO file:** 1 membrane edge, 2 cross vein, 3 margin vein, 4 longitudinal vein, 5 root.

---

## Governing Equations

### Potential energy

```
U = sum_bonds Kb (r - r0)^2 + sum_angles Ka (theta - theta0)^2 + sum_dihedrals Kd (1 + cos phi)

ke = Ev Ae / le  (veins)  +  sum_T sqrt(3)/4 Em tT          Kb = ke / 2
Ka = Ev min(I1, I2) / (l1 + l2)                             Kc = 2 Ka   (near-straight veins)
Kd = beta Em t^3 / (12 (1 - nu^2))                          beta = 10
vein tube: A = 15/16 pi R^2,  I = 255/256 pi R^4 / 4        (wall = 3/4 of radius)
```

### Coloured reconstruction

```
K = -df/dx,   K_ij = 0  if j not in N(i)                    (sparsity = interaction graph)
nnz(K) = 9 sum_i |N(i)|

colouring:  c(i) != c(k)  whenever 1 <= dist(i, k) <= 2       (distance-2)
K_ji e_a = -[ f_j(x + h p_S) - f_j(x - h p_S) ] / (2h)      for each colour S, direction a
n_eval = 6C  instead of  6N                                  h = 1e-5 l0 (2.9 nm)
K <- (K + K^T) / 2
bounds:  max |N(i)| <= C <= Delta_2 + 1
```

### Analyses

```
static      K_ff u_f = f_f                                   (root clamped, sparse LU)
modal       K_ff phi = w^2 M_ff phi,   f_n = w_n / (2 pi tau)
flapping    phi(t) = Phi sin(w_f t)
            f_x = m (phidot^2 X + phiddot Z),   f_z = m (phidot^2 Z - phiddot X)
            f_aero,z = -1/2 rho_a CN (phidot X)|phidot X| A
stiffness   EI_span = F x_tip^3 / (3 d_tip),  EI_chord = F c60^3 / (3 d60),  Lambda = EI_span / EI_chord
twist       psi75 = arctan( (uz_LE - uz_TE) / (y_LE - y_TE) )
stress      sigma_i = (1/eps) sum_B(i) [S_j(x + eps u) - S_j0] / sum_B(i) V_j,   eps = 1e-3
vein axial  sigma_e = Ev n0 . (u_j - u_i) / r0
```

---

## Verification

The coloured K is compared with a reference K built one node at a time (6N evaluations).

| Measure | Coloured vs reference (h = 10⁻⁵ l₀) |
| --- | --- |
| Force evaluations | 162 vs 46,164 |
| Time | 3 s vs 680 s |
| ε_K, ε_u | 0 (identical to the last bit) |
| Frequencies | Agree to 10⁻¹⁰ |

| Step h (l₀) | Effect |
| --- | --- |
| 10⁻³ | Matrix error 1.9 × 10⁻³, but displacement off by 100 % and a negative eigenvalue appears |
| 10⁻⁴ | Displacement off by 170 %, f₁ off by 39 % |
| 10⁻⁵ | Used in all analyses |
| 10⁻⁶, 10⁻⁷ | Within 3.2 × 10⁻⁷ of h = 10⁻⁵; round-off starts at 10⁻⁷ |

### Colouring orders (baseline wing)

| Vertex ordering | C | Force evaluations | Reduction N/C |
| --- | --- | --- | --- |
| Natural (data-file order) | 27 | 162 | 285 |
| Largest-first, size of N(i) | 27 | 162 | 285 |
| Largest-first, conflict degree | 27 | 162 | 285 |
| Smallest-last | 23 | 138 | 335 |
| DSATUR | 24 | 144 | 321 |
| Random (20 orders) | 28.2 ± 0.5 | 169 | 273 |

### Mesh refinement

| h_m (µm) | Nodes | Non-zeros of K | C | f₁ (Hz) | Time for K (s) |
| --- | --- | --- | --- | --- | --- |
| 202 | 7,694 | 898,490 | 27 | 127.6 | 3 |
| 144 | 14,445 | 1,696,899 | 28 | 127.8 | 9 |
| 101 | 29,187 | 3,434,063 | 28 | 126.8 | 26 |

---

## Output Files

| File | Content |
| --- | --- |
| `<tag>.data` | LAMMPS data file (bonds, angles, dihedrals, masses) |
| `<tag>_groups.include` | LAMMPS groups (root, tip, edges) |
| `<tag>_ovito.data` | OVITO copy: atoms and bonds only, with 5 bond types |
| `<tag>_calibration.txt` | Stiffnesses, anisotropy ratio, frequencies |
| `<tag>_flap.dat` | Tip deflection, twist and stress percentiles at the 16 phases |
| `<tag>_flap.lammpstrj` | 16 frames (one per phase), with per-node stress and displacement |
| `<tag>_modes.lammpstrj` | The 6 lowest mode shapes, one per frame |
| `<tag>_summary.txt` | Summary table of the run |
| `fig*.png` | Wing design, stress maps, flapping cycle, design comparison |

### Per-node quantities in `<tag>_flap.lammpstrj`

| Column | Quantity |
| --- | --- |
| `id type` | Node ID and type |
| `x y z` | Deformed position in the wing frame |
| `xlab ylab zlab` | Position in the laboratory frame (shows the flapping) |
| `uz_um` | Out-of-plane displacement (µm) |
| `sxx syy szz sxy sxz syz` | Stress components in MPa (tension positive) |
| `von_mises` | von Mises stress (MPa) |
| `vein_axial` | Axial stress in the veins (MPa, positive = tension) |

---

## Repository Structure

```
dragonfly_wing/
|
|-- make_dragonfly_wing.py          # Builds the wing lattice (wing / flat / resilin) as LAMMPS data
|-- wing_solve.py                   # Hypergraph, distance-2 colouring, coloured K, static/modal/flapping, stresses
|-- make_ovito_data.py              # Writes <tag>_ovito.data (atoms + bonds) for OVITO
|-- make_figures.py                 # Figures for all wings
|-- run_ubuntu.sh                   # One-command pipeline (checks, build, solve, figures)
|-- dragonfly_wing_lattice_design.md # Design spec drawn from the literature
|-- README.md                       # This file
|
|-- runs/                           # Data files, results, figures (lammpstrj files are made by the script)
```

---

## How to Run

### Requirements

- LAMMPS with its **Python module** and the **MOLECULE** and **EXTRA-MOLECULE** packages (`harmonic/restrain`, `cosine`, `harmonic` styles). Tested with LAMMPS 22 Jul 2025. Get it from <https://www.lammps.org>.
- Python 3 with numpy, scipy, matplotlib, shapely and triangle.
- OVITO, for visualization: <https://www.ovito.org>.
- MPI is **not** needed. The solve is a sparse direct solve, and LAMMPS only supplies forces and per-atom stress.

```
pip install numpy scipy matplotlib shapely triangle
python3 -c "import lammps"                         # if this fails:
~/miniforge3/bin/conda install -c conda-forge lammps
```

### Step 1: Build the wings

```
python3 make_dragonfly_wing.py --out wing.data                     # corrugated baseline
python3 make_dragonfly_wing.py --out flat.data --flat              # no corrugation
python3 make_dragonfly_wing.py --out resilin.data --resilin 0.02   # soft resilin joints
```

### Step 2: Solve

```
bash run_ubuntu.sh                 # all three wings + figures (about 1 minute)
bash run_ubuntu.sh wing            # one wing: wing | flat | resilin
REBUILD=1 bash run_ubuntu.sh       # rebuild the data files
NOINSTALL=1 bash run_ubuntu.sh     # do not pip-install missing packages
```

Or one wing by hand:

```
python3 wing_solve.py --data wing.data --groups wing_groups.include --tag wing
python3 wing_solve.py --data wing.data --groups wing_groups.include --tag wing_inertia --aero 0
```

### Step 3: Visualize in OVITO

1. `File > Load File` and select `<tag>_ovito.data` (LAMMPS data, atom style **bond**). This loads the bonds.
2. `Add modification > Load trajectory` and select `<tag>_flap.lammpstrj` (16 frames). The bonds now move with the nodes.
3. Add **Color coding** with `von_mises`, range 0 to 2 MPa. For axial stress, colour by `vein_axial` with a blue–white–red map from −3 to +3 MPa.
4. In the Bonds visual element, set the width to about 0.15 and tick **Use particle colors**.
5. To show only the veins, add **Select type** (Bonds, Bond Type 1) followed by **Delete selected**.
6. To see the wing flap in space, map `xlab ylab zlab` to Position.
7. To see the corrugation, add an **Affine transformation** that scales z by 5.
8. For mode shapes, load `<tag>_modes.lammpstrj` in step 2 instead and colour by `mode_uz`.

Frames 4 and 12 are the stroke reversals. Frames 0 and 8 are mid-stroke.

---

## What to Look for in Results

### Corrugation as the main source of stiffness

The pleated section supplies more than nine tenths of the spanwise bending stiffness and raises the first frequency fourfold, from about the wingbeat frequency to about four times it.

### Stresses

- **Where stress is highest.** Stresses are highest at the root and fall towards the tip. The vein 95th percentile drops from 2.0 MPa at the root to 0.75 MPa at 80–90 % span.
- **Ridges and valleys.** Over the inner half of the span, ridge veins are in compression and valley veins in tension. The signs swap at the opposite reversal, so the wing bends as a **deep folded beam** with the veins as its flanges.
- **Variation over the stroke.** The 99th-percentile stress varies tenfold over the stroke, from 0.16 MPa near mid-stroke to 1.66 MPa at the reversals.

### Effect of the design

| Quantity | Corrugated | Corrugated + resilin | Flat | Reference |
| --- | --- | --- | --- | --- |
| EI_span (10⁻⁶ N m²) | 2.19 | 2.19 | 0.163 | – |
| EI_chord (10⁻⁸ N m²) | 9.52 | 9.49 | 1.31 | – |
| Λ = EI_span / EI_chord | 23.0 | 23.1 | 12.4 | 10–100 (Combes & Daniel) |
| f₁, first bending (Hz) | 127.6 | 127.6 | 31.4 | 154 (Jongerius & Lentink) |
| f₂, first torsion (Hz) | 289.5 | 288.5 | 118.3 | – |
| f_w / f₁ | 0.25 | 0.25 | 1.03 | 0.21 |
| Max tip deflection (mm) | 1.21 | 1.22 | 19.2 | about 1.5 |
| Max twist ψ₇₅ (°) | 2.61 | 2.60 | 11.6 | about 7 |
| Max p99 von Mises (MPa) | 1.66 | 1.66 | 2.60 | – |
| Max vein axial stress (MPa) | 4.13 | 4.13 | 0.02 | – |

The flat-wing numbers lie outside the linear and quasi-static range. Read them as showing the direction and size of the corrugation effect, not as a prediction for a flat wing.

---

## Common Errors and Fixes

| Error or symptom | Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: lammps` | No LAMMPS Python module in this Python | `conda install -c conda-forge lammps` in the same env as your `lmp` |
| `LAMMPS lacks angle_style cosine` (or similar) | LAMMPS built without MOLECULE / EXTRA-MOLECULE | Use the conda-forge build or rebuild with those packages |
| Wing loads in OVITO without bonds | The trajectory was loaded on its own | Load `<tag>_ovito.data` first, then **Load trajectory** |
| OVITO refuses the LAMMPS `<tag>.data` | Extra sections (PerAtomMass, NodeArea, hybrid coefficients) | Use `<tag>_ovito.data` |
| Colour map is almost all red | The range is too wide or too narrow | Set Color coding to 0–2 MPa (corrugated) |
| Negative eigenvalue or wrong deflections | Finite-difference step too large | Keep h = 10⁻⁵ l₀ |
| `$'\r': command not found` | Windows line endings | `sed -i 's/\r$//' run_ubuntu.sh` |
| `externally-managed-environment` from pip | Ubuntu blocks system-wide pip | Use a virtual environment or conda |

---

## Extending the Model

| Extension | What to change |
| --- | --- |
| Fewer colours | Smallest-last or DSATUR ordering, or star/acyclic colourings that exploit symmetry |
| Nonlinear or transient analysis | Reuse the reconstructed K as a tangent stiffness |
| Unsteady aerodynamics | Couple with a fluid–structure model to capture the flight twist |
| Damage and fracture | Breakable bonds (BPM) in the vein network and at the resilin joints |
| Other wings | Change the planform, vein offsets and cell areas in `make_dragonfly_wing.py` (e.g. a hindwing) |
| Other lattices | Any bonded LAMMPS model: the colouring and reconstruction need no Hessian code |

---

## Citation

If you use this code in your research, please cite:

```
@article{mishra_2026_dragonfly_wing,
  author  = {Mishra, Akshansh},
  title   = {Higher-Order Graph Representation and Graph-Colouring-Based
             Sparse Stiffness Reconstruction for a Dragonfly-Inspired
             Architected Wing Lattice},
  journal = {bioRxiv},
  year    = {2026},
  note    = {Preprint},
  doi     = {10.64898/2026.12.07.772061},
  url     = {https://doi.org/10.64898/2026.12.07.772061}
}
```

Plain text citation:

> Mishra, A. (2026). *Higher-Order Graph Representation and Graph-Colouring-Based Sparse Stiffness Reconstruction for a Dragonfly-Inspired Architected Wing Lattice*. bioRxiv. <https://doi.org/10.64898/2026.12.07.772061>

Please also cite LAMMPS:

> A. P. Thompson, H. M. Aktulga, R. Berger, et al., "LAMMPS - a flexible simulation tool for particle-based materials modeling at the atomic, meso, and continuum scales", *Computer Physics Communications* 271, 108171 (2022). doi:10.1016/j.cpc.2021.108171

---

## Author

**Akshansh Mishra**
GitHub: <https://github.com/akshansh11>

---

## License

<a rel="license" href="http://creativecommons.org/licenses/by-nc/4.0/"><img alt="Creative Commons Licence" style="border-width:0" src="https://i.creativecommons.org/l/by-nc/4.0/88x31.png" /></a><br />
This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc/4.0/">Creative Commons Attribution-NonCommercial 4.0 International License</a>.

You are free to:

- **Share**: copy and redistribute the material in any medium or format
- **Adapt**: remix, transform, and build upon the material

Under the following terms:

- **Attribution**: You must give appropriate credit to Akshansh Mishra and provide a link to this repository
- **NonCommercial**: You may not use the material for commercial purposes

Copyright 2026 Akshansh Mishra. All rights reserved for commercial use.
