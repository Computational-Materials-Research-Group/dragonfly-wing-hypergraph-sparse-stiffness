#!/usr/bin/env python3
"""
Dragonfly-forewing lattice for LAMMPS: veins + membrane, pleated (corrugated) in 3D.

Design basis (see dragonfly_wing_lattice_design.md for sources):
  * wing span 28.8 mm (Sympetrum vulgatum forewing, Jongerius & Lentink 2010)
  * main veins radiate from the root; the three leading-edge bands form rectangular
    "ladder" cells (rectangles form between close, parallel primary veins)
  * elsewhere cross veins are a Voronoi tessellation of evenly spaced seeds
    (random seeds + Lloyd relaxation inside each region bounded by main veins,
    then anisotropic spanwise growth; Hoffmann et al. 2018)
  * vein diameters 75-150 um (root / leading edge) tapering to the tip, cross veins 30 um,
    hollow tubes with wall = 3/4 radius; membrane 20 um near leading edge/root,
    5-15 um elsewhere; E_vein = 6 GPa, E_membrane = 3.75 GPa, density 1200 kg/m3
  * corrugation: alternating ridge/valley main veins, pleat angle 100 deg at root/leading
    edge opening to 170 deg at tip/trailing edge (inside the published 80-150 deg range,
    fading toward the tip)
  * optional soft resilin joints at valley veins, soft nodus at 45 % span,
    heavy pterostigma cell at 83-89 % span on the leading edge

Model units: length l0 = span / L (L = 100 lattice units), stress P0 = 1 GPa,
density rho = 1200 kg/m3  ->  mass m0 = rho l0^3, time tau = l0 sqrt(rho/P0).
So the per-atom stress that LAMMPS reports, divided by the node volume, is in GPa.

Outputs:  <out>.data  (atoms, bonds, angles, dihedrals, all coefficients,
                       per-atom mass and node area)
          <out>_groups.include  (root, probes, leading-edge vein, units)
Usage:    python make_dragonfly_wing.py --out wing.data
          python make_dragonfly_wing.py --flat --out wing_flat.data
          python make_dragonfly_wing.py --resilin 0.02 --out wing_resilin.data
"""
import argparse, math
import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, LineString, Point, MultiLineString
from shapely.ops import unary_union, split
from shapely import affinity, set_precision
import triangle as tr

p = argparse.ArgumentParser()
p.add_argument("--out", default="wing.data")
p.add_argument("--span_mm", type=float, default=28.8)
p.add_argument("--L", type=float, default=100.0, help="span in lattice units")
p.add_argument("--aspect", type=float, default=4.0, help="span / max chord")
p.add_argument("--flat", action="store_true", help="no corrugation")
p.add_argument("--resilin", type=float, default=1.0,
               help="stiffness factor of cross-vein joints on valley veins (1 = rigid, 0.02 = resilin)")
p.add_argument("--nodus", type=float, default=0.2, help="bending factor of the leading-edge veins at the nodus")
p.add_argument("--no_pterostigma", action="store_true")
p.add_argument("--growth", type=float, default=1.4, help="spanwise stretch of Voronoi cells")
p.add_argument("--cell_area", type=float, default=1.6, help="smallest Voronoi cell area (lattice units^2)")
p.add_argument("--h", type=float, default=0.7, help="vein segment length / membrane mesh size")
p.add_argument("--mem_boost", type=float, default=10.0, help="membrane bending stiffness multiplier")
p.add_argument("--pleat_cap", type=float, default=0.05, help="max pleat depth as a fraction of local chord")
p.add_argument("--seed", type=int, default=3)
a = p.parse_args()
rng = np.random.default_rng(a.seed)

L = a.L
cmax = L / a.aspect
l0_um = a.span_mm * 1000.0 / L                 # micrometres per lattice unit
um = 1.0 / l0_um                                # 1 micrometre in lattice units
E_V, E_M, NU = 6.0, 3.75, 0.49                  # GPa (model stress unit)

# ---------------- planform ----------------
def chord(x):
    u = x / L
    if u <= 0.35:
        f = 0.45 + 0.55 * math.sin(math.pi * u / 0.7)
    else:
        v = (u - 0.35) / 0.65
        f = math.sqrt(max(0.0, 1 - v * v))
    return cmax * f

xs = np.concatenate([np.linspace(0, 0.9 * L, 200), 0.9 * L + 0.1 * L * np.sin(np.linspace(0, math.pi / 2, 120))])
te = [(x, -chord(x)) for x in xs]
outline = Polygon([(0, 0), (L, 0)] + te[::-1][1:] )      # LE along y = 0, TE below, root edge at x = 0
outline = outline.buffer(0)

# ---------------- main veins ----------------
D_LE = [0.0, 0.9, 1.8, 2.9]                       # leading-edge veins: absolute offset from LE
POST = [(0.32, 0.97), (0.47, 0.85), (0.63, 0.68), (0.80, 0.45)]   # (eta at root, span fraction where it meets TE)
DIAM0 = [150, 110, 100, 100, 90, 80, 75, 75]      # root diameters (um) of veins 0..7
SIGN = [+1, -1, +1, -1, +1, -1, +1, -1]           # ridge (+) / valley (-)

def vein_y(k, x):
    """y of main vein k at span position x, or None if the vein has ended."""
    c = chord(x)
    if k < 4:
        y = -D_LE[k]
        return y if (k == 0 or c - D_LE[k] > 0.35) else None
    eta0, uend = POST[k - 4]
    xe = uend * L
    if x > xe:
        return None
    eta = eta0 + (1 - eta0) * (x / xe) ** 1.8
    d3 = D_LE[3]
    return -(d3 + eta * (c - d3))

def vein_line(k):
    pts = []
    for x in np.linspace(0, L, 1200):
        y = vein_y(k, x)
        if y is None:
            break
        pts.append((x, y))
    if k > 0 and len(pts) > 1:                    # extend a little past the TE so it ends on the outline
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        dx, dy = x2 - x1, y2 - y1
        n = math.hypot(dx, dy)
        pts.append((x2 + dx / n * 1.0, y2 + dy / n * 1.0 - 0.5))
    line = LineString(pts)
    return line.intersection(outline) if k > 0 else line

veins = [vein_line(k) for k in range(8)]
root_edge = LineString([(0, 0), (0, -chord(0))])

# ---------------- cross veins: ladder cells near the leading edge ----------------
cross = []
S_LAD = 1.1
PT = (0.83 * L, 0.89 * L)                          # pterostigma span range (between veins 0 and 1)
for k in range(3):
    xend = max(c[0] for c in veins[k + 1].coords) if not veins[k + 1].is_empty else 0
    x = 1.0 + S_LAD * k / 3.0
    while x < xend - 0.4:
        inside_pt = (k == 0 and PT[0] < x < PT[1] and not a.no_pterostigma)
        if not inside_pt:
            y1, y2 = vein_y(k, x), vein_y(k + 1, x)
            if y1 is not None and y2 is not None:
                cross.append(LineString([(x, y1), (x, y2)]))
        x += S_LAD
    if k == 0 and not a.no_pterostigma:
        for xb in PT:
            cross.append(LineString([(xb, vein_y(0, xb)), (xb, vein_y(1, xb))]))

# ---------------- cross veins: Voronoi cells in the posterior regions ----------------
band = Polygon([(0, 0.01), (L + 1, 0.01), (L + 1, -D_LE[3]), (0, -D_LE[3])])
post = outline.difference(band.intersection(outline))
regions = [post]
for k in range(4, 8):
    new = []
    for r in regions:
        pieces = split(r, veins[k]) if r.intersects(veins[k]) else [r]
        new += list(getattr(pieces, "geoms", pieces))
    regions = [g for g in new if g.area > 0.5]

def lloyd_voronoi(poly, n, iters=40):
    """Evenly spaced seeds in poly (Lloyd), returns the Voronoi ridges clipped to poly."""
    minx, miny, maxx, maxy = poly.bounds
    seeds = []
    while len(seeds) < n:
        q = (rng.uniform(minx, maxx), rng.uniform(miny, maxy))
        if poly.contains(Point(q)):
            seeds.append(q)
    seeds = np.array(seeds)
    far = np.array([[minx - 1e3, miny - 1e3], [maxx + 1e3, miny - 1e3], [maxx + 1e3, maxy + 1e3], [minx - 1e3, maxy + 1e3]])
    for _ in range(iters):
        vor = Voronoi(np.vstack([seeds, far]))
        new = []
        for i in range(len(seeds)):
            reg = vor.regions[vor.point_region[i]]
            cell = Polygon(vor.vertices[reg]).intersection(poly)
            new.append(np.array(cell.centroid.coords[0]) if not cell.is_empty else seeds[i])
        seeds = np.array(new)
    vor = Voronoi(np.vstack([seeds, far]))
    lines = []
    for (i, j), rv in zip(vor.ridge_points, vor.ridge_vertices):
        if -1 in rv or (i >= len(seeds) and j >= len(seeds)):
            continue
        seg = LineString(vor.vertices[rv]).intersection(poly)
        if not seg.is_empty and seg.length > 1e-6:
            lines += list(getattr(seg, "geoms", [seg]))
    return [g for g in lines if g.geom_type == "LineString"]

g = a.growth
for r in regions:
    rc = affinity.scale(r, xfact=1 / g, yfact=1.0, origin=(0, 0))
    cx, cy = r.centroid.coords[0]
    eta_c = min(1.0, max(0.0, (-cy - D_LE[3]) / max(1e-6, chord(cx) - D_LE[3])))
    A_cell = a.cell_area * (1 + 1.5 * eta_c) * (1 + 0.5 * cx / L)
    n = max(1, int(round(r.area / A_cell)))
    if n < 2:
        continue
    for ln in lloyd_voronoi(rc, n):
        cross.append(affinity.scale(ln, xfact=g, yfact=1.0, origin=(0, 0)))

# ---------------- node the whole vein network ----------------
te_margin = outline.exterior.difference(veins[0].buffer(1e-6)).difference(root_edge.buffer(1e-6))
classes = [("main", k, veins[k]) for k in range(8)] + [("root", -1, root_edge), ("margin", -1, te_margin)]
allgeom = [c[2] for c in classes] + cross
GRID = 0.02
net = unary_union([set_precision(gg, GRID) for gg in allgeom])
pieces = list(getattr(net, "geoms", [net]))

def classify(piece):
    mid = piece.interpolate(0.5, normalized=True)
    for kind, k, geom in classes:
        if geom.distance(mid) < 2 * GRID:
            return kind, k
    return "cross", -1

# vein classes -> marker ids: 1..8 main veins 0..7, 9 root, 10 margin, 11 cross
def marker(kind, k):
    return {"main": k + 1, "root": 9, "margin": 10, "cross": 11}[kind]

verts, vid, segs, marks = [], {}, [], []
def vindex(pt):
    key = (round(pt[0], 4), round(pt[1], 4))
    if key not in vid:
        vid[key] = len(verts)
        verts.append(key)
    return vid[key]

for pc in pieces:
    if pc.length < 1e-6:
        continue
    kind, k = classify(pc)
    m = marker(kind, k)
    nseg = max(1, int(math.ceil(pc.length / a.h)))
    pts = [pc.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, nseg + 1)]
    for p1, p2 in zip(pts[:-1], pts[1:]):
        i, j = vindex(p1), vindex(p2)
        if i != j:
            segs.append((i, j)); marks.append(m)

# ---- clean the planar vein graph: merge near-coincident vertices, re-node crossings, repeat ----
from scipy.spatial import cKDTree
from shapely.strtree import STRtree

def merge_close(verts, segs, marks, tol):
    V = np.array(verts, float)
    vmark = np.full(len(V), 99)
    for (i, j), m in zip(segs, marks):
        vmark[i] = min(vmark[i], m); vmark[j] = min(vmark[j], m)
    parent = list(range(len(V)))
    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]; u = parent[u]
        return u
    for i, j in cKDTree(V).query_pairs(tol):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    grp = {}
    for i in range(len(V)):
        grp.setdefault(find(i), []).append(i)
    newpos, remap = [], np.zeros(len(V), int)
    for r, members in grp.items():
        best = min(vmark[m] for m in members)
        newpos.append(V[[m for m in members if vmark[m] == best]].mean(axis=0))
        for m in members:
            remap[m] = len(newpos) - 1
    best = {}
    for (i, j), m in zip(segs, marks):
        a_, b_ = remap[i], remap[j]
        if a_ != b_:
            key = (min(a_, b_), max(a_, b_)); best[key] = min(best.get(key, 99), m)
    return [tuple(v) for v in newpos], list(best.keys()), [best[k] for k in best], len(V) - len(newpos)

def renode(verts, segs, marks):
    lines = [LineString([verts[i], verts[j]]) for i, j in segs]
    tree = STRtree(lines)
    noded = unary_union(lines)
    nv, nvid, ns, nm = [], {}, [], []
    def idx(p):
        key = (round(p[0], 6), round(p[1], 6))
        if key not in nvid:
            nvid[key] = len(nv); nv.append(key)
        return nvid[key]
    crossings = 0
    for pc in getattr(noded, "geoms", [noded]):
        mid = pc.interpolate(0.5, normalized=True)
        k = int(tree.nearest(mid))
        c = list(pc.coords)
        for p1, p2 in zip(c[:-1], c[1:]):
            i, j = idx(p1), idx(p2)
            if i != j:
                ns.append((i, j)); nm.append(marks[k])
    return nv, ns, nm, len(nv) - len(verts)

total = 0
for it in range(6):
    verts, segs, marks, nmerge = merge_close(verts, segs, marks, 0.12)
    verts, segs, marks, nadd = renode(verts, segs, marks)
    total += nmerge
    elen = np.array([np.hypot(verts[i][0] - verts[j][0], verts[i][1] - verts[j][1]) for i, j in segs])
    if nmerge == 0 and nadd <= 0 and elen.min() > 0.1:
        break
print(f"vein graph cleaned in {it + 1} passes: {total} vertices merged, shortest vein segment {elen.min():.3f}")

T = tr.triangulate({"vertices": np.array(verts), "segments": np.array(segs),
                    "segment_markers": np.array(marks)[:, None]},
                   f"pq20YYa{0.43 * a.h * a.h:.4f}")   # YY: no extra points on any vein segment
XY = T["vertices"]
TRI = T["triangles"]
vein_edges = {}
for (i, j), m in zip(T["segments"], T["segment_markers"].ravel()):
    vein_edges[(min(i, j), max(i, j))] = int(m)
_vl = np.array([np.linalg.norm(XY[i] - XY[j]) for i, j in vein_edges])
_el = np.array([np.linalg.norm(XY[t[k]] - XY[t[(k + 1) % 3]]) for t in TRI for k in range(3)])
print(f"mesh: shortest vein segment {_vl.min():.3f}, shortest edge {_el.min():.3f} (lattice units)")

# keep only triangles inside the outline (triangle fills the convex hull of the PSLG)
cent = XY[TRI].mean(axis=1)
inside = np.array([outline.buffer(1e-6).contains(Point(c)) for c in cent])
TRI = TRI[inside]
used = np.unique(np.concatenate([TRI.ravel(), np.array(list(vein_edges.keys())).ravel()]))
N = len(XY)

# ---------------- corrugation ----------------
def pleat_alpha(u, eta):
    theta = 100.0 + 70.0 * min(1.0, 0.7 * u + 0.6 * eta)      # pleat angle, degrees
    return math.radians((180.0 - theta) / 2.0)

def z_profile(x):
    """(y, z) of main veins present at x, plus the trailing edge."""
    c = chord(x)
    ys, ss = [], []
    for k in range(8):
        y = vein_y(k, x)
        if y is not None and y > -c + 1e-6:
            ys.append(y); ss.append(SIGN[k])
    order = np.argsort(ys)[::-1]                  # from LE (y=0) downwards
    ys = [ys[i] for i in order]; ss = [ss[i] for i in order]
    ys.append(-c); ss.append(-ss[-1])
    zs = [0.0]
    for i in range(1, len(ys)):
        w = ys[i - 1] - ys[i]
        eta = (-0.5 * (ys[i - 1] + ys[i])) / max(c, 1e-6)
        dz = w * math.tan(pleat_alpha(x / L, eta))
        dz = min(dz, a.pleat_cap * c)                # cap: only 8 main veins, so pleats are wider than real ones
        zs.append(zs[-1] + 0.5 * (ss[i] - ss[i - 1]) * dz)
    return np.array(ys[::-1]), np.array(zs[::-1])

Z = np.zeros(N)
if not a.flat:
    for i in used:
        x, y = XY[i]
        yy, zz = z_profile(min(max(x, 0.0), L - 1e-6))
        Z[i] = np.interp(y, yy, zz)
P3 = np.column_stack([XY, Z])

# ---------------- material fields ----------------
def membrane_t_um(x, y):
    u = x / L
    if -y < D_LE[3] or u < 0.1:
        t = 20.0
    else:
        eta = (-y - D_LE[3]) / max(1e-6, chord(x) - D_LE[3])
        t = 5.0 + 10.0 * (1 - u) * (1 - eta)
    if (not a.no_pterostigma) and PT[0] < x < PT[1] and -D_LE[1] < y < 0:
        t = 150.0                                  # thick, heavy pterostigma plate
    return t

def vein_d_um(m, x):
    u = min(1.0, max(0.0, x / L))
    if 1 <= m <= 8:
        return DIAM0[m - 1] * (1 - 0.5 * u)
    return {9: 150.0, 10: 40.0, 11: 30.0}[m]

def tube(d_um):
    R = 0.5 * d_um * um
    A = math.pi * R * R * (1 - 1 / 16)            # hollow, wall = 3/4 radius
    I = math.pi / 4 * R ** 4 * (1 - 1 / 256)
    return A, I

# ---------------- edges, masses, areas ----------------
edges = set()
for t3 in TRI:
    for u_, v_ in ((t3[0], t3[1]), (t3[1], t3[2]), (t3[0], t3[2])):
        edges.add((min(u_, v_), max(u_, v_)))
edges |= set(vein_edges.keys())
edges = sorted(edges)

mass = np.zeros(N); area = np.zeros(N)
tri_t = []
for t3 in TRI:
    P = P3[t3]
    ar = 0.5 * np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]))
    c = P.mean(axis=0)
    t_u = membrane_t_um(c[0], c[1]) * um
    tri_t.append(t_u)
    for i in t3:
        area[i] += ar / 3; mass[i] += ar / 3 * t_u
for (i, j), m in vein_edges.items():
    ln = np.linalg.norm(P3[i] - P3[j])
    A, I = tube(vein_d_um(m, 0.5 * (P3[i, 0] + P3[j, 0])))
    mass[i] += 0.5 * ln * A; mass[j] += 0.5 * ln * A

# ---------------- bonds (harmonic/restrain: E = K (r - r0)^2, r0 = initial length) ----------------
edge_tris = {}
for ti, t3 in enumerate(TRI):
    for u_, v_ in ((t3[0], t3[1]), (t3[1], t3[2]), (t3[0], t3[2])):
        edge_tris.setdefault((min(u_, v_), max(u_, v_)), []).append(ti)
# nodes on valley (-) longitudinal veins: cross veins meet them through resilin joints
valley_nodes = set()
for (i, j), m in vein_edges.items():
    if 1 <= m <= 8 and SIGN[m - 1] < 0:
        valley_nodes.update((i, j))
n_res_seg = 0
bond_types, bonds = {}, []
for e in edges:
    i, j = e
    ln = np.linalg.norm(P3[i] - P3[j])
    if e in vein_edges:
        A, I = tube(vein_d_um(vein_edges[e], 0.5 * (P3[i, 0] + P3[j, 0])))
        k_ax = E_V * A / ln
        if vein_edges[e] == 11 and (e[0] in valley_nodes or e[1] in valley_nodes) and a.resilin < 1:
            k_ax *= a.resilin          # cross-vein end is a resilin joint: soft in tension too
            n_res_seg += 1
        # membrane on either side also stretches along a vein edge
        k_ax += sum(0.5 * 0.866 * E_M * tri_t[t] for t in edge_tris.get(e, []))
    else:
        k_ax = sum(0.5 * 0.866 * E_M * tri_t[t] for t in edge_tris.get(e, []))
    K = 0.5 * k_ax
    key = round(math.log(K), 2)                    # 1 % bins in stiffness, r0 is exact anyway
    if key not in bond_types:
        bond_types[key] = (len(bond_types) + 1, math.exp(key))
    bonds.append((bond_types[key][0], i, j))

# ---------------- angles: vein bending and joints (one type per angle, exact theta0) ----------------
vadj = {}
for (i, j), m in vein_edges.items():
    vadj.setdefault(i, []).append((j, m)); vadj.setdefault(j, []).append((i, m))
angles, angle_coeffs = [], []
n_resilin = 0
for c_, nb in vadj.items():
    for a1 in range(len(nb)):
        for a2 in range(a1 + 1, len(nb)):
            (i, mi), (j, mj) = nb[a1], nb[a2]
            v1, v2 = P3[i] - P3[c_], P3[j] - P3[c_]
            l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
            th = math.degrees(math.acos(np.clip(np.dot(v1, v2) / (l1 * l2), -1, 1)))
            if th < 20:                                       # degenerate, skip
                continue
            I1 = tube(vein_d_um(mi, P3[c_, 0]))[1]; I2 = tube(vein_d_um(mj, P3[c_, 0]))[1]
            Kb = E_V * min(I1, I2) / (l1 + l2)               # = EI / (2 * mean length)
            same = (mi == mj)
            if not same:                                      # joint between different veins
                main_m = [m for m in (mi, mj) if 1 <= m <= 8]
                if (11 in (mi, mj)) and main_m and SIGN[main_m[0] - 1] < 0:
                    Kb *= a.resilin                           # resilin joint at a valley vein
                    n_resilin += a.resilin < 1
            if same and mi in (1, 2) and abs(P3[c_, 0] - 0.45 * L) < 0.6:
                Kb *= a.nodus                                 # nodus: flexible leading-edge joint
            angle_coeffs.append((Kb, th))
            angles.append((len(angle_coeffs), i, c_, j))

# ---------------- dihedrals: membrane bending across interior membrane edges ----------------
def min_angle(ti):
    P = P3[TRI[ti]]
    ang = []
    for k in range(3):
        u_, v_ = P[(k + 1) % 3] - P[k], P[(k + 2) % 3] - P[k]
        ang.append(math.degrees(math.acos(np.clip(np.dot(u_, v_) / (np.linalg.norm(u_) * np.linalg.norm(v_)), -1, 1))))
    return min(ang)

def dihedral_deg(p1, p2, p3, p4):
    """unsigned dihedral as LAMMPS defines it (180 = flat, the two outer atoms on opposite sides)"""
    b1, b2m, b3 = p1 - p2, p2 - p3, p4 - p3
    A, B = np.cross(b1, b2m), np.cross(b3, b2m)
    return math.degrees(math.acos(np.clip(np.dot(A, B) / (np.linalg.norm(A) * np.linalg.norm(B)), -1, 1)))

# Membrane bending across every edge shared by two triangles, vein edges included (the membrane
# is continuous over the veins; without this, flat membrane panels would hinge freely about veins).
# dihedral_style harmonic K[1 + cos(phi)] has its minimum at the flat state, so only edges that
# are flat in the as-built wing get one; creased edges (pleat lines of the corrugation) are held
# by the 3D truss of the pleats instead, and leaving them out keeps the reference shape stress-free.
dihedrals, dih_types = [], {}
n_crease = 0
for e, ts in edge_tris.items():
    if len(ts) != 2:
        continue
    if min(min_angle(ts[0]), min_angle(ts[1])) < 8.0:      # skip skinny triangles (ill-defined dihedral)
        continue
    i, j = e
    o1 = [v for v in TRI[ts[0]] if v not in e][0]
    o2 = [v for v in TRI[ts[1]] if v not in e][0]
    if dihedral_deg(P3[o1], P3[i], P3[j], P3[o2]) < 178.0:
        n_crease += 1
        continue
    t_u = 0.5 * (tri_t[ts[0]] + tri_t[ts[1]])
    D = a.mem_boost * E_M * t_u ** 3 / (12 * (1 - NU * NU))
    key = round(math.log(D), 2)
    if key not in dih_types:
        dih_types[key] = (len(dih_types) + 1, math.exp(key))
    dihedrals.append((dih_types[key][0], o1, i, j, o2))

# ---------------- atom types and groups ----------------
# 1 membrane, 2 cross/margin vein node, 3 main vein node, 4 root (clamped), 5 pterostigma
atype = np.ones(N, int)
for i, nb in vadj.items():
    ms = [m for _, m in nb]
    atype[i] = 3 if any(1 <= m <= 9 for m in ms) else 2
pt_mask = (not a.no_pterostigma) & (P3[:, 0] > PT[0] - 1e-6) & (P3[:, 0] < PT[1] + 1e-6) & (P3[:, 1] > -D_LE[1] - 1e-6)
atype[pt_mask] = 5
atype[P3[:, 0] < 0.6] = 4

keep = np.zeros(N, bool); keep[used] = True
newid = -np.ones(N, int); newid[keep] = np.arange(1, keep.sum() + 1)

def nearest(pt, mask=None):
    d = np.linalg.norm(P3[:, :2] - np.array(pt), axis=1)
    d[~keep] = 1e9
    if mask is not None:
        d[~mask] = 1e9
    return int(newid[int(np.argmin(d))])

on_le = np.zeros(N, bool)
for (i, j), m in vein_edges.items():
    if m == 1:
        on_le[i] = on_le[j] = True
on_te = np.zeros(N, bool)
for (i, j), m in vein_edges.items():
    if m == 10:
        on_te[i] = on_te[j] = True
x75 = 0.75 * L
probes = {
    "tip": nearest((0.97 * L, -0.5 * chord(0.97 * L)), on_te | on_le),
    "le75": nearest((x75, 0.0), on_le),
    "te75": nearest((x75, -chord(x75)), on_te),
    "te60": nearest((0.6 * L, -chord(0.6 * L)), on_te),
}

# ---------------- write ----------------
NA = int(keep.sum())
l0 = l0_um * 1e-6
tau = l0 * math.sqrt(1200.0 / 1e9)
with open(a.out, "w") as f:
    f.write(f"Dragonfly forewing lattice: flat={a.flat} resilin={a.resilin} nodus={a.nodus} "
            f"pterostigma={not a.no_pterostigma} l0={l0_um:.2f}um\n\n")
    f.write(f"{NA} atoms\n{len(bonds)} bonds\n{len(angles)} angles\n{len(dihedrals)} dihedrals\n\n")
    f.write(f"5 atom types\n{len(bond_types)} bond types\n{len(angle_coeffs)} angle types\n{len(dih_types)} dihedral types\n\n")
    lo, hi = P3[keep].min(0) - 5, P3[keep].max(0) + 5
    f.write(f"{lo[0]:.4f} {hi[0]:.4f} xlo xhi\n{lo[1]:.4f} {hi[1]:.4f} ylo yhi\n{lo[2]-20:.4f} {hi[2]+20:.4f} zlo zhi\n\n")
    f.write("Masses\n\n" + "".join(f"{t} 1.0\n" for t in range(1, 6)) + "\n")
    f.write("Bond Coeffs # harmonic/restrain\n\n")
    for key, (tid, K) in sorted(bond_types.items(), key=lambda kv: kv[1][0]):
        f.write(f"{tid} {K:.6e}\n")
    f.write("\nAngle Coeffs # hybrid\n\n")
    for tid, (K, th) in enumerate(angle_coeffs, 1):
        if th >= 179.9:      # straight vein: cosine style, E = Kc (1 + cos theta) ~ Kc/2 dtheta^2, smooth at 180
            f.write(f"{tid} cosine {2*K:.6e}\n")
        else:                # joints: harmonic, E = K (theta - theta0)^2, exact theta0
            f.write(f"{tid} harmonic {K:.6e} {th:.6f}\n")
    f.write("\nDihedral Coeffs # harmonic\n\n")
    for key, (tid, K) in sorted(dih_types.items(), key=lambda kv: kv[1][0]):
        f.write(f"{tid} {K:.6e} 1 1\n")
    f.write("\nAtoms # molecular\n\n")
    for i in np.where(keep)[0]:
        f.write(f"{newid[i]} 1 {atype[i]} {P3[i,0]:.6f} {P3[i,1]:.6f} {P3[i,2]:.6f}\n")
    f.write("\nBonds\n\n")
    for n, (t, i, j) in enumerate(bonds, 1):
        f.write(f"{n} {t} {newid[i]} {newid[j]}\n")
    f.write("\nAngles\n\n")
    for n, (t, i, c_, j) in enumerate(angles, 1):
        f.write(f"{n} {t} {newid[i]} {newid[c_]} {newid[j]}\n")
    f.write("\nDihedrals\n\n")
    for n, (t, i1, i2, i3, i4) in enumerate(dihedrals, 1):
        f.write(f"{n} {t} {newid[i1]} {newid[i2]} {newid[i3]} {newid[i4]}\n")
    f.write("\nPerAtomMass\n\n")
    for i in np.where(keep)[0]:
        f.write(f"{newid[i]} {max(mass[i], 1e-9):.6e}\n")
    f.write("\nNodeArea\n\n")
    for i in np.where(keep)[0]:
        f.write(f"{newid[i]} {area[i]:.6e}\n")

with open(a.out.replace(".data", "_veins.txt"), "w") as f:
    f.write("# id1 id2 class (1-8 main veins 0-7, 9 root, 10 margin, 11 cross vein)\n")
    for (i, j), m in sorted(vein_edges.items()):
        if keep[i] and keep[j]:
            f.write(f"{newid[i]} {newid[j]} {m}\n")

inc = a.out.replace(".data", "_groups.include")
with open(inc, "w") as f:
    f.write("# generated with the data file\n")
    f.write("group root type 4\n")
    for k, v in probes.items():
        f.write(f"group {k} id {v}\n")
    f.write("group levein id " + " ".join(str(newid[i]) for i in np.where(on_le & keep)[0]) + "\n")
    f.write(f"variable l0_m equal {l0:.6e}        # metres per lattice unit\n")
    f.write(f"variable tau_s equal {tau:.6e}      # seconds per LJ time unit\n")
    f.write(f"variable L equal {L}\nvariable chord60 equal {chord(0.6*L):.4f}\n")
    f.write(f"variable x_tip equal {P3[np.where(newid == probes['tip'])[0][0], 0]:.4f}\n")

print(f"{a.out}: {NA} nodes ({np.sum(keep & (atype==1))} membrane), {len(bonds)} bonds "
      f"({len(vein_edges)} vein segments), {len(angles)} vein angles ({n_resilin} resilin joint angles, {n_res_seg} resilin cross-vein ends), "
      f"{len(dihedrals)} membrane dihedrals ({n_crease} creased edges left without);  corrugation depth {np.ptp(P3[keep,2]):.2f} units "
      f"({np.ptp(P3[keep,2])*l0_um:.0f} um); wing mass {mass[keep].sum()*1200*l0**3*1e6:.3f} mg; "
      f"l0 = {l0_um:.1f} um, tau = {tau:.3e} s")
