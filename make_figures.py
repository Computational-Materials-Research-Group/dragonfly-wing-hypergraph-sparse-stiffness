#!/usr/bin/env python3
"""Figures for the dragonfly wing runs. Run inside runs/ after wing_solve.py (or via run_ubuntu.sh)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
L0_MM = 0.288                                   # mm per lattice unit
TAGS = [("wing", "corrugated (baseline)", "#1b6ca8"), ("flat", "flat, same veins", "#9a9a9a"),
        ("resilin", "corrugated + resilin joints", "#d1495b")]

def read_data(fn):
    out, name = {}, None
    for line in open(fn):
        s = line.split()
        if not s: continue
        if s[0][0].isalpha(): name = s[0]; out[name] = []; continue
        if name: out[name].append(s)
    at = np.array(out["Atoms"], float)
    o = np.argsort(at[:, 0]); at = at[o]
    return at[:, 2].astype(int), at[:, 3:6]

def read_veins(fn):
    return np.array([[int(v) for v in l.split()[:3]] for l in open(fn) if l.strip() and l[0] != "#"])

def read_frame(fn, k, N):
    with open(fn) as f:
        for _ in range(k * (N + 9) + 8): f.readline()
        cols = f.readline().split()[2:]
        a = np.loadtxt(f, max_rows=N)
    return {c: a[:, i] for i, c in enumerate(cols)}

def tri_of(xy, maxlen=2.4):
    T = mtri.Triangulation(xy[:, 0], xy[:, 1])
    t = T.triangles
    e = np.max([np.linalg.norm(xy[t[:, i]] - xy[t[:, (i + 1) % 3]], axis=1) for i in range(3)], axis=0)
    T.set_mask(e > maxlen)
    return T

typ, P = read_data("wing.data")
N = len(typ)
V = read_veins("wing_veins.txt")
flap = {t: np.loadtxt(f"{t}_flap.dat") for t, _, _ in TAGS}

# ---------------- Figure 1: lattice design ----------------
fig = plt.figure(figsize=(7.2, 4.6))
ax = fig.add_axes([0.06, 0.40, 0.92, 0.56])
seg = P[V[:, :2] - 1][:, :, :2] * L0_MM
cls = V[:, 2]
for sel, col, lw, lab in [(cls == 11, "#8c8c8c", 0.35, "cross veins (30 µm)"),
                          (cls == 10, "#5a5a5a", 0.6, "margin vein (40 µm)"),
                          ((cls >= 1) & (cls <= 8), "#14365d", 1.1, "longitudinal veins (150→40 µm)"),
                          (cls == 9, "#000000", 1.6, "root (clamped)")]:
    ax.add_collection(LineCollection(seg[sel], colors=col, linewidths=lw, label=lab))
pt = typ == 5
ax.scatter(P[pt, 0] * L0_MM, P[pt, 1] * L0_MM, s=3, c="#d1495b", lw=0, label="pterostigma (thick membrane)")
ax.set_xlim(-0.5, 29.5); ax.set_ylim(-8.0, 0.8); ax.set_aspect("equal")
ax.set_xlabel("span (mm)", labelpad=1); ax.set_ylabel("chord (mm)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5, handlelength=1.5, columnspacing=1.0)
ax.annotate("nodus", (0.45 * 28.8, 0.05), xytext=(0.45 * 28.8, 0.6), ha="center", fontsize=7,
            arrowprops=dict(arrowstyle="-", lw=0.5))
ax.set_title("a  Vein network: Voronoi cells between longitudinal veins, ladder cells near the leading edge", fontsize=8)
for j, xs in enumerate([0.2, 0.5, 0.8]):
    a2 = fig.add_axes([0.06 + j * 0.32, 0.06, 0.27, 0.17])
    m = np.abs(P[:, 0] - xs * 100) < 0.35
    o = np.argsort(P[m, 1])
    a2.plot(P[m, 1][o] * L0_MM, P[m, 2][o] * L0_MM * 1000, lw=0.6, color="#14365d")
    mv = m & (typ == 3)
    a2.plot(P[mv, 1] * L0_MM, P[mv, 2] * L0_MM * 1000, "o", ms=2, color="#d1495b")
    a2.set_title(f"{'bcd'[j]}  section at {int(xs*100)} % span", fontsize=8)
    a2.set_xlabel("chord (mm)"); a2.set_ylabel("height (µm)" if j == 0 else "")
fig.savefig("fig1_wing_design.png"); plt.close(fig)

# ---------------- Figure 2: stress maps at the stroke reversal ----------------
k = int(np.argmax(flap["wing"][:, 5]))
fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.9))
order = [TAGS[0], TAGS[2], TAGS[1]]                     # corrugated, resilin (same scale), flat (own scale)
vm_c = np.percentile(np.concatenate([read_frame(f"{t}_flap.lammpstrj", k, N)["von_mises"] for t in ("wing", "resilin")]), 99.5)
for n, (ax, (t, lab, _)) in enumerate(zip(axs, order)):
    ty, Pt = read_data(f"{t}.data")
    fr = read_frame(f"{t}_flap.lammpstrj", k, len(ty))
    T = tri_of(Pt[:, :2])
    T.x, T.y = Pt[:, 0] * L0_MM, Pt[:, 1] * L0_MM
    vmax = vm_c if t != "flat" else np.percentile(fr["von_mises"], 99.5)
    im = ax.tripcolor(T, np.clip(fr["von_mises"], 0, vmax), shading="gouraud", cmap="magma_r", vmin=0, vmax=vmax)
    ax.set_aspect("equal"); ax.set_xlim(-0.5, 29.5); ax.set_ylim(-8.0, 0.5); ax.set_ylabel("chord (mm)")
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01, aspect=12); cb.set_label("von Mises (MPa)")
    r = flap[t][k]
    note = " (linear; beyond small-strain range)" if t == "flat" else ""
    ax.set_title(f"{'abc'[n]}  {lab}: tip deflection {r[3]:+.2f} mm, twist at 75 % span {r[4]:+.2f}°, "
                 f"99th-pct von Mises {r[5]:.1f} MPa{note}", fontsize=7.5)
axs[-1].set_xlabel("span (mm)")
fig.suptitle(f"Stroke phase {flap['wing'][k,1]:.0f}° (flap angle {flap['wing'][k,2]:+.0f}°, end of downstroke): "
             "inertial + quasi-steady air load, root clamped; panels a and b share one colour scale",
             x=0.02, ha="left", fontsize=8)
fig.savefig("fig2_stress_maps.png"); plt.close(fig)

# ---------------- Figure 3: deformation and stress over one stroke (corrugated designs) ----------------
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
for t, lab, col in (TAGS[0], TAGS[2]):
    d = flap[t]
    ph = np.r_[d[:, 1], 360]
    for ax, c in zip(axs, (3, 4, 5)):
        ax.plot(ph, np.r_[d[:, c], d[0, c]], "-o" if t == "wing" else "--", ms=2.5, lw=1, color=col, label=lab)
for ax, yl, tt in zip(axs, ("tip deflection (mm)", "twist at 75 % span (°)", "99th-pct von Mises (MPa)"), "abc"):
    ax.set_xlabel("stroke phase (°)"); ax.set_ylabel(yl); ax.set_xticks([0, 90, 180, 270, 360]); ax.set_title(tt)
    ax.axhline(0, color="#cccccc", lw=0.5, zorder=0)
axs[0].legend(loc="upper left", fontsize=6.5)
fig.tight_layout(); fig.savefig("fig3_flapping_cycle.png"); plt.close(fig)

# ---------------- Figure 4: the three designs side by side ----------------
def calib(t):
    out = {}
    for line in open(f"{t}_calibration.txt"):
        s = line.split()
        if s and s[0] in ("EI_span", "EI_chord", "ratio_span_over_chord"): out[s[0]] = float(s[1])
        if s and s[0] == "mode" and s[1] == "1": out["f1"] = float(s[2])
    return out
C = {t: calib(t) for t, _, _ in TAGS}
EIU = 6.88e-6                                    # N m^2 per model EI unit (1 GPa x l0^4)
mets = [("spanwise EI (N m²)", lambda t: C[t]["EI_span"] * EIU, True),
        ("first bending mode (Hz)", lambda t: C[t]["f1"], False),
        ("max |tip deflection| (mm)", lambda t: np.abs(flap[t][:, 3]).max(), True),
        ("peak 99th-pct von Mises (MPa)", lambda t: flap[t][:, 5].max(), True)]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2))
for ax, (lab, fn, logy), tt in zip(axs, mets, "abcd"):
    vals = [fn(t) for t, _, _ in TAGS]
    ax.bar(range(3), vals, color=[c for _, _, c in TAGS], width=0.65)
    for x, v in enumerate(vals):
        ax.text(x, v * (1.15 if logy else 1.02), f"{v:.3g}", ha="center", va="bottom", fontsize=6.5)
    if logy: ax.set_yscale("log")
    ax.set_xticks(range(3)); ax.set_xticklabels(["corrugated", "flat", "resilin"], fontsize=6.5)
    ax.set_title(f"{tt}  {lab}", fontsize=7)
    ax.set_ylim(min(vals) / 4 if logy else 0, max(vals) * (6 if logy else 1.2))
    if lab.startswith("first"):
        ax.axhline(32.3, ls=":", lw=0.8, color="k"); ax.text(2.45, 36, "flapping\n32.3 Hz", fontsize=6, ha="right", va="bottom")
fig.tight_layout(); fig.savefig("fig4_design_comparison.png"); plt.close(fig)
print("figures written; stress-map phase index", k)
