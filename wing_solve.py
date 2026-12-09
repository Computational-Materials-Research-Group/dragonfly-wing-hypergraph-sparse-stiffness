#!/usr/bin/env python3
"""
Linear structural analysis of the dragonfly wing lattice, with LAMMPS as the force engine.

Why not plain LAMMPS minimization: the wing is extremely stiff along the veins and very
soft in membrane bending (stiffness ratio ~1e6), so LAMMPS' cg/hftn minimizers stall
(tested: 200 000 force evaluations without converging). Instead this script
  1. builds the wing in LAMMPS from the data file written by make_dragonfly_wing.py,
  2. measures the stiffness matrix K = -dF/dx from LAMMPS forces by central finite
     differences (atoms perturbed in batches chosen by graph colouring),
  3. solves K u = f directly (scipy sparse LU) - small deformations, linear, as in the
     finite-element analysis of Jongerius & Lentink (2010),
  4. puts the deformed positions back into LAMMPS to get per-atom stress (compute stress/atom).

Analyses
  calibrate : spanwise and chordwise cantilever stiffness (target ratio 10-100, Combes & Daniel 2003)
              natural frequencies from K phi = w^2 M phi (target: 1st bending ~154 Hz, about
              4.8x the 32.3 Hz flapping frequency, Jongerius & Lentink 2010)
  flap      : quasi-static flapping. At each stroke phase the wing (root clamped, wing frame)
              carries the inertial loads of rigid flapping about the root chord axis
              (Euler + centrifugal) plus an optional quasi-steady air load
              F = -0.5 rho_air C_N (dphi/dt x)^2 sign(dphi/dt) * node area (normal to the wing).
              Quasi-static is valid because flapping is well below the first bending mode.

Usage:  python wing_solve.py --data wing.data --groups wing_groups.include --tag wing
Outputs (prefix = tag):
  <tag>_calibration.txt      stiffness ratio and natural frequencies
  <tag>_flap.dat             per phase: angle, tip deflection, twist at 75 % span, peak stress
  <tag>_flap.lammpstrj       one frame per phase: wing-frame and lab-frame positions,
                             displacement, stress components and von Mises (MPa)
  <tag>_modes.lammpstrj      first mode shapes (for OVITO)
"""
import argparse, math, os, re, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from lammps import lammps

p = argparse.ArgumentParser()
p.add_argument("--data", default="wing.data")
p.add_argument("--groups", default="wing_groups.include")
p.add_argument("--tag", default="wing")
p.add_argument("--f_hz", type=float, default=32.3, help="flapping frequency (Jongerius & Lentink 2010)")
p.add_argument("--phi_deg", type=float, default=30.0, help="flapping half-amplitude (my choice)")
p.add_argument("--nphase", type=int, default=16)
p.add_argument("--aero", type=int, default=1, help="1 = add quasi-steady air load")
p.add_argument("--CN", type=float, default=1.5, help="normal-force coefficient (my choice)")
p.add_argument("--h", type=float, default=1e-5, help="finite-difference step (lattice units)")
p.add_argument("--modes", type=int, default=6)
a = p.parse_args()

# ---------------- read topology and groups ----------------
def sections(fn):
    out, name = {}, None
    for line in open(fn):
        s = line.strip()
        if not s:
            continue
        if s[0].isalpha():
            name = s.split("#")[0].strip(); out[name] = []; continue
        if name:
            out[name].append(s.split())
    return out
S = sections(a.data)
N = len(S["Atoms"])
atype = np.zeros(N, int)
for r in S["Atoms"]:
    atype[int(r[0]) - 1] = int(r[2])
mass = np.zeros(N); area = np.zeros(N)
for r in S["PerAtomMass"]:
    mass[int(r[0]) - 1] = float(r[1])
for r in S["NodeArea"]:
    area[int(r[0]) - 1] = float(r[1])
groups, var = {}, {}
for line in open(a.groups):
    m = re.match(r"group\s+(\S+)\s+id\s+(.*)", line)
    if m:
        groups[m.group(1)] = np.array(m.group(2).split(), int) - 1
    m = re.match(r"variable\s+(\S+)\s+equal\s+(\S+)", line)
    if m:
        var[m.group(1)] = float(m.group(2))
tau_s, l0_m = var["tau_s"], var["l0_m"]
root = np.where(atype == 4)[0]

# vein segments (for axial vein stress) and the 1-ring bond adjacency (for nodal stress averaging)
veins = np.array([[int(v) for v in l.split()[:2]] for l in open(a.groups.replace("_groups.include", "_veins.txt"))
                  if l.strip() and not l.startswith("#")]) - 1
bpairs = np.array([[int(r[2]) - 1, int(r[3]) - 1] for r in S["Bonds"]])
Adj = sp.coo_matrix((np.ones(2 * len(bpairs)), (np.r_[bpairs[:, 0], bpairs[:, 1]], np.r_[bpairs[:, 1], bpairs[:, 0]])),
                    shape=(N, N)).tocsr()
Adj.data[:] = 1.0
Patch = (Adj + sp.identity(N)).tocsr()
patch_vol = Patch @ mass
E_V = 6.0                                    # GPa, vein modulus (Jongerius & Lentink 2010)

# interaction neighbourhoods (atoms sharing a bond, angle or dihedral)
nbr = [set() for _ in range(N)]
for key, cols in (("Bonds", 2), ("Angles", 3), ("Dihedrals", 4)):
    for r in S.get(key, []):
        ids = [int(v) - 1 for v in r[2:2 + cols]]
        for i in ids:
            nbr[i].update(ids)

# ---------------- LAMMPS ----------------
lmp = lammps(cmdargs=["-log", f"{a.tag}_solve.log", "-screen", "none"])
lmp.commands_string(f"""
units           lj
dimension       3
boundary        s s s
atom_style      molecular
atom_modify     map array sort 0 0
bond_style      harmonic/restrain
angle_style     hybrid cosine harmonic
dihedral_style  harmonic
pair_style      zero 1.0
fix             pmass all property/atom rmass ghost yes
fix             parea all property/atom d_area
read_data       {a.data} fix pmass NULL PerAtomMass fix parea NULL NodeArea
pair_coeff      * *
special_bonds   lj 0 0 0
comm_modify     cutoff 4.0
neighbor        1.0 bin
neigh_modify    one 10000 page 200000
compute         sa all stress/atom NULL virial
compute         sas all reduce sum c_sa[1]
thermo_style    custom step pe c_sas
run             0 post no
""")

def get_x():
    return np.ctypeslib.as_array(lmp.gather_atoms("x", 1, 3)).reshape(N, 3).copy()
def set_x(x):
    lmp.scatter_atoms("x", 1, 3, np.ctypeslib.as_ctypes(np.ascontiguousarray(x).ravel()))
def forces(x):
    set_x(x); lmp.command("run 0 post no")
    return np.ctypeslib.as_array(lmp.gather_atoms("f", 1, 3)).reshape(N, 3).copy()
def stress(x):
    set_x(x); lmp.command("run 0 post no")
    s = np.ctypeslib.as_array(lmp.gather("c_sa", 1, 6)).reshape(N, 6).copy()
    return s

x0 = get_x()

# ---------------- stiffness matrix by coloured finite differences ----------------
t0 = time.time()
color = -np.ones(N, int)
order = np.argsort([-len(n) for n in nbr])
for i in order:
    banned = set()
    for j in nbr[i]:
        for k in nbr[j]:
            if color[k] >= 0:
                banned.add(color[k])
    c = 0
    while c in banned:
        c += 1
    color[i] = c
ncol = color.max() + 1

def stiffness(xref):
    rows, cols, vals = [], [], []
    for c in range(ncol):
        atoms = np.where(color == c)[0]
        for k in range(3):
            xp = xref.copy(); xp[atoms, k] += a.h
            xm = xref.copy(); xm[atoms, k] -= a.h
            dF = (forces(xp) - forces(xm)) / (2 * a.h)
            for i in atoms:
                js = np.array(sorted(nbr[i]))
                blk = -dF[js]                      # K[j, i] = -dF_j / dx_i
                for d in range(3):
                    rows.append(3 * js + d); cols.append(np.full(len(js), 3 * i + k)); vals.append(blk[:, d])
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * N, 3 * N))
    return 0.5 * (K + K.T)

# linear analysis about the as-built shape; the small self-equilibrated residual force of the
# reference shape (membrane bending terms across pleats) is not part of the load
fixed = np.zeros(3 * N, bool)
for i in root:
    fixed[3 * i:3 * i + 3] = True
free = np.where(~fixed)[0]
f_res = np.linalg.norm(forces(x0).ravel()[free])
K = stiffness(x0)
print(f"stiffness matrix: {ncol} colours, {6*ncol} force calls x2, {K.nnz} non-zeros, "
      f"residual force of the as-built shape {f_res:.2e}, {time.time()-t0:.0f} s")
s_ref = stress(x0)
Kff = K[free][:, free].tocsc()
lu = spla.splu(Kff)

def solve(fvec, extra_fixed=None):
    if extra_fixed is None:
        u = np.zeros(3 * N); u[free] = lu.solve(fvec.ravel()[free]); return u.reshape(N, 3)
    fx = fixed.copy(); fx[extra_fixed] = True
    fr = np.where(~fx)[0]
    u = np.zeros(3 * N); u[fr] = spla.spsolve(K[fr][:, fr].tocsc(), fvec.ravel()[fr]); return u.reshape(N, 3)

# ---------------- calibration ----------------
tip, le75, te75, te60 = groups["tip"][0], groups["le75"][0], groups["te75"][0], groups["te60"][0]
F = 1e-6
f = np.zeros((N, 3)); f[tip, 2] = F
u = solve(f)
EI_span = F * x0[tip, 0] ** 3 / (3 * u[tip, 2])
le_dofs = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in groups["levein"]])
f = np.zeros((N, 3)); f[te60, 2] = F
u = solve(f, le_dofs)
EI_chord = F * var["chord60"] ** 3 / (3 * u[te60, 2])

Mff = sp.diags(np.repeat(mass, 3)[free]).tocsc()
w2, phi = spla.eigsh(Kff, k=a.modes, M=Mff, sigma=0, which="LM")
if w2.min() < 0:
    print(f"WARNING: negative stiffness eigenvalue {w2.min():.3e}: the structure has an unstable mode")
freqs = np.sqrt(np.abs(w2)) / (2 * np.pi) / tau_s
modes = []
for m in range(a.modes):
    v = np.zeros(3 * N); v[free] = phi[:, m]; v = v.reshape(N, 3)
    v /= np.abs(v[:, 2]).max()
    tw = (v[le75, 2] - v[te75, 2]) / abs(x0[le75, 1] - x0[te75, 1])     # chordwise rotation
    kind = "torsion" if abs(tw) * abs(x0[le75, 1] - x0[te75, 1]) > 0.5 * max(abs(v[le75, 2]), abs(v[te75, 2])) else "bending"
    modes.append((freqs[m], kind, v))
with open(f"{a.tag}_calibration.txt", "w") as fo:
    fo.write(f"# {a.tag}\nEI_span {EI_span:.4e}\nEI_chord {EI_chord:.4e}\nratio_span_over_chord {EI_span/EI_chord:.2f}\n")
    for m, (fr, kind, _) in enumerate(modes, 1):
        fo.write(f"mode {m} {fr:.1f} Hz {kind}\n")
print(open(f"{a.tag}_calibration.txt").read())

def write_frame(fh, step, pos, extra_cols, names):
    fh.write(f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{N}\nITEM: BOX BOUNDS ss ss ss\n")
    lo, hi = pos.min(0) - 1, pos.max(0) + 1
    for d in range(3):
        fh.write(f"{lo[d]:.6f} {hi[d]:.6f}\n")
    fh.write("ITEM: ATOMS id type x y z " + " ".join(names) + "\n")
    data = np.column_stack([np.arange(1, N + 1), atype, pos] + extra_cols)
    np.savetxt(fh, data, fmt=["%d", "%d"] + ["%.6g"] * (data.shape[1] - 2))

with open(f"{a.tag}_modes.lammpstrj", "w") as fh:
    scale = 2.0
    for m, (fr, kind, v) in enumerate(modes, 1):
        write_frame(fh, m, x0 + scale * v, [v[:, 2]], ["mode_uz"])

# ---------------- quasi-static flapping ----------------
w = 2 * np.pi * a.f_hz * tau_s              # rad per LJ time
Phi = math.radians(a.phi_deg)
rho_air = 1.2 / 1200.0                      # air density in model units (wing material = 1)
X, Z = x0[:, 0], x0[:, 2]

def vm(s):
    xx, yy, zz, xy, xz, yz = s.T
    return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * (xy ** 2 + xz ** 2 + yz ** 2))

rows = []
fh = open(f"{a.tag}_flap.lammpstrj", "w")
for k in range(a.nphase):
    ph = 2 * np.pi * k / a.nphase
    phi_, phid, phidd = Phi * math.sin(ph), Phi * w * math.cos(ph), -Phi * w * w * math.sin(ph)
    f = np.zeros((N, 3))
    f[:, 0] = mass * (phid ** 2 * X + phidd * Z)                 # centrifugal + Euler (wing frame)
    f[:, 2] = mass * (phid ** 2 * Z - phidd * X)
    if a.aero:
        f[:, 2] += -0.5 * rho_air * a.CN * (phid * X) * abs(phid * X) * area
    u = solve(f)
    pos = x0 + u
    # nodal stress = virial summed over the node and its bonded neighbours / their volume
    # (patch averaging, as in finite-element stress recovery; avoids dividing by the tiny
    # volume of a few sliver-mesh nodes), in MPa (model stress unit 1 GPa)
    s = (Patch @ (stress(pos) - s_ref)) / patch_vol[:, None] * 1000.0
    svm = vm(s)
    # axial stress in each vein segment = E_vein * strain (MPa), mapped to nodes (largest magnitude)
    r0 = np.linalg.norm(x0[veins[:, 0]] - x0[veins[:, 1]], axis=1)
    r1 = np.linalg.norm(pos[veins[:, 0]] - pos[veins[:, 1]], axis=1)
    sax = E_V * (r1 - r0) / r0 * 1000.0
    vax = np.zeros(N)
    for col in (0, 1):
        idx = veins[:, col]
        o = np.argsort(np.abs(sax))
        vax[idx[o]] = sax[o]
    c_, s_ = math.cos(phi_), math.sin(phi_)
    lab = np.column_stack([pos[:, 0] * c_ - pos[:, 2] * s_, pos[:, 1], pos[:, 0] * s_ + pos[:, 2] * c_])
    twist = math.degrees(math.atan2(u[le75, 2] - u[te75, 2], x0[le75, 1] - x0[te75, 1]))
    inner = atype != 4
    imax = np.where(inner)[0][np.argmax(svm[inner])]
    jv = np.argmax(np.abs(sax))
    rows.append((k, math.degrees(ph), math.degrees(phi_), u[tip, 2] * l0_m * 1e3, twist,
                 np.percentile(svm[inner], 99), svm[imax], x0[imax, 0] / var["L"],
                 np.abs(sax).max(), x0[veins[jv]].mean(0)[0] / var["L"]))
    write_frame(fh, k, pos, [lab[:, 0], lab[:, 1], lab[:, 2], u[:, 2] * l0_m * 1e6] + [s[:, j] for j in range(6)] + [svm, vax],
                ["xlab", "ylab", "zlab", "uz_um", "sxx", "syy", "szz", "sxy", "sxz", "syz", "von_mises", "vein_axial"])
fh.close()
np.savetxt(f"{a.tag}_flap.dat", np.array(rows),
           header="phase phase_deg flap_angle_deg tip_deflection_mm twist75_deg vonMises_p99_MPa vonMises_max_MPa x_of_max_over_span veinAxial_maxabs_MPa x_of_veinmax_over_span",
           fmt=["%d", "%.1f", "%.2f", "%.4f", "%.3f", "%.3f", "%.3f", "%.3f", "%.3f", "%.3f"])
R = np.array(rows)
print(f"flap ({'inertia + air' if a.aero else 'inertia only'}): max |tip deflection| {np.abs(R[:,3]).max():.3f} mm "
      f"({np.abs(R[:,3]).max()/(var['L']*l0_m*1e3)*100:.2f} % of span), max |twist75| {np.abs(R[:,4]).max():.2f} deg, "
      f"peak von Mises {R[:,6].max():.2f} MPa (99th pct {R[:,5].max():.2f} MPa), peak vein axial {R[:,8].max():.2f} MPa")
lmp.close()
