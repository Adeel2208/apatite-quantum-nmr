"""3D renders for the manuscript figures (PyVista / VTK, off-screen).

  render_crystal(): fluorapatite from the refined structure of Hughes, Cameron & Crowley (1989),
                    COD 9001232 (data/structure/fluorapatite_COD9001232_Hughes1989.cif).
  render_lattice(): the 149-qubit heavy-hex lattice of ibm_kingston in perspective; spins inside the light cone
                    of one bulk site are raised by (L + 1 - d) so the light cone reads as a mound.

  python scripts/paper/render_3d.py        (from the project root)
Writes figures/paper/render_crystal.png and render_lattice.png (transparent background).
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyvista as pv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "figures" / "paper"
CIF = ROOT / "data" / "structure" / "fluorapatite_COD9001232_Hughes1989.cif"
pv.OFF_SCREEN = True

BLUE, ORANGE, RED, GREY = "#0072B2", "#E69F00", "#D55E00", "#9aa3ad"


# ---------------------------------------------------------------- crystal
def read_cif(path):
    txt = Path(path).read_text(encoding="utf-8")
    cell = {k: float(re.search(rf"_cell_{k}\s+([\d.]+)", txt).group(1))
            for k in ("length_a", "length_c", "angle_gamma")}
    ops = re.search(r"_symmetry_equiv_pos_as_xyz\s*\n(.*?)\nloop_", txt, re.S).group(1).split()
    atoms = []
    block = txt.split("_atom_site_fract_z", 1)[1]
    for line in block.strip().splitlines():
        parts = line.split()
        if len(parts) != 4 or parts[0].startswith(("_", "loop")):
            break
        atoms.append((parts[0], *map(float, parts[1:])))
    return cell, ops, atoms


def expand(ops, atoms):
    """All symmetry-equivalent fractional positions in [0, 1) per atom label."""
    out = {}
    for lab, x, y, z in atoms:
        pts = []
        for op in ops:
            fx, fy, fz = (eval(e, {}, {"x": x, "y": y, "z": z}) % 1.0 for e in op.split(","))
            p = np.array([fx, fy, fz])
            if not any(np.allclose((p - q + 0.5) % 1.0 - 0.5, 0, atol=1e-3) for q in pts):
                pts.append(p)
        out[lab] = np.array(pts)
    return out


def render_crystal(path=OUT / "render_crystal.png"):
    cell, ops, atoms = read_cif(CIF)
    a, c = cell["length_a"], cell["length_c"]
    A = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])   # rows: a, b, c (gamma = 120)
    sites = expand(ops, atoms)
    na, nc = 1, 3                                                         # cells along a, b and along c

    def cart(frac):
        return frac @ A

    def supercell(frac, extra=0.0):
        pts = []
        for i in range(-1, na + 1):
            for j in range(-1, na + 1):
                for k in range(-1, nc + 1):
                    for f in frac:
                        g = f + np.array([i, j, k])
                        if all(-extra - 1e-6 <= g[:2]) and all(g[:2] <= na + extra + 1e-6) and -1e-6 <= g[2] <= nc + 1e-6:
                            pts.append(g)
        return np.unique(np.round(np.array(pts), 5), axis=0)

    p = pv.Plotter(off_screen=True, window_size=(1500, 2100))
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    p.enable_parallel_projection()

    # fluorine columns (corners and edges of the 2x2 hexagonal supercell)
    F = cart(supercell(sites["F"]))
    for xy in {tuple(np.round(f[:2], 3)) for f in F}:
        col = F[np.isclose(F[:, 0], xy[0], atol=1e-3) & np.isclose(F[:, 1], xy[1], atol=1e-3)]
        p.add_mesh(pv.Cylinder(center=(xy[0], xy[1], nc * c / 2), direction=(0, 0, 1), radius=0.32, height=nc * c + 1.0),
                   color=BLUE, opacity=0.25, smooth_shading=True)
    for f in F:
        p.add_mesh(pv.Sphere(radius=0.62, center=f, theta_resolution=40, phi_resolution=40), color=BLUE,
                   smooth_shading=True, specular=0.5, specular_power=30)

    # PO4 tetrahedra and Ca, inside the supercell only
    P = cart(supercell(sites["P"], extra=0.0))
    O = cart(np.vstack([supercell(sites[k], extra=0.35) for k in ("O1", "O2", "O3")]))
    for pp in P:
        d = np.linalg.norm(O - pp, axis=1)
        tet = O[np.argsort(d)[:4]]
        if np.sort(d)[3] > 1.75:
            continue
        hull = pv.PolyData(tet).delaunay_3d().extract_surface()
        p.add_mesh(hull, color=ORANGE, opacity=0.45, smooth_shading=False, show_edges=True, edge_color="#a06400",
                   line_width=1.2)
        p.add_mesh(pv.Sphere(radius=0.34, center=pp), color=ORANGE, smooth_shading=True, specular=0.4)
    Ca = cart(np.vstack([supercell(sites[k]) for k in ("Ca1", "Ca2")]))
    for q in Ca:
        p.add_mesh(pv.Sphere(radius=0.3, center=q), color=GREY, smooth_shading=True, specular=0.3, opacity=0.85)

    # unit-cell outline of one cell
    base = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)
    for z in range(nc + 1):
        pts = cart(np.column_stack([base, np.full(len(base), z)]))
        p.add_mesh(pv.lines_from_points(pts), color="#30353b", line_width=2.5 if z in (0, nc) else 1.0)
    for x, y in base[:4]:
        p.add_mesh(pv.Line(cart(np.array([x, y, 0])), cart(np.array([x, y, nc]))), color="#30353b", line_width=2.5)

    # field direction
    tip = cart(np.array([na + 0.35, -0.35, 0.6]))
    p.add_mesh(pv.Arrow(start=tip, direction=(0, 0, 1), scale=6.0, tip_length=0.2, shaft_radius=0.03,
                        tip_radius=0.08), color="#30353b")

    centre = cart(np.array([0.5, 0.5, nc / 2]))
    p.camera_position = [tuple(centre + np.array([40, -55, 22])), tuple(centre), (0, 0, 1)]
    p.reset_camera()
    p.camera.zoom(1.25)
    p.screenshot(str(path), transparent_background=True)
    print("saved", path)


# ---------------------------------------------------------------- lattice
def render_lattice(path=OUT / "render_lattice.png", bt=2.4):
    sys.path.insert(0, str(ROOT / "scripts" / "paper"))
    from make_paper_figures import heron_coords, one  # noqa: E402  (coordinates of the Heron r2 layout)
    from apatite_fid.analyse_lattice import light_cone
    from apatite_fid.lattice import distances
    import cmcrameri.cm as cmc

    with np.load(one("*ibm_kingston_n149_heavyhex2d.npz")) as z:
        meta = json.loads(str(z["meta"]))
    edges = [tuple(e) for e in meta["edges"]]
    n = meta["n"]
    xy, _ = heron_coords(meta["layout"])
    dist = distances(n, edges)
    deg = Counter(q for e in edges for q in e)
    L = light_cone(bt)
    reach = (dist <= L).sum(axis=1)
    centre = max((q for q in range(n) if deg[q] == 3), key=lambda q: reach[q])
    d = dist[centre]
    inside = d <= L
    hz = 0.42
    pts = np.column_stack([xy[:, 0], xy[:, 1] * 1.0, np.where(inside, (L + 1 - d) * hz, 0.0)])

    p = pv.Plotter(off_screen=True, window_size=(2200, 1500))
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    for i, j in edges:
        both = inside[i] and inside[j]
        p.add_mesh(pv.Tube(pointa=pts[i], pointb=pts[j], radius=0.07 if both else 0.05),
                   color="#6b7480" if both else "#b9c0c8", smooth_shading=True)
    cmap = cmc.batlow_r
    for q in range(n):
        if inside[q]:
            col = cmap(d[q] / L)[:3]
            p.add_mesh(pv.Sphere(radius=0.27, center=pts[q], theta_resolution=32, phi_resolution=32), color=col,
                       smooth_shading=True, specular=0.5, specular_power=25)
            p.add_mesh(pv.Line(pts[q] * np.array([1, 1, 0]), pts[q]), color="#c3c9d0", line_width=1.5)
        else:
            p.add_mesh(pv.Sphere(radius=0.17, center=pts[q]), color="#a3abb5", smooth_shading=True)
    ring = pv.Disc(center=pts[centre] + np.array([0, 0, 0.0]), inner=0.36, outer=0.46, normal=(0, 0, 1), c_res=60)
    p.add_mesh(ring, color="#D55E00")
    ctr = pts[:, :2].mean(axis=0)
    p.camera_position = [(ctr[0] + 1, ctr[1] - 24, 19), (ctr[0], ctr[1] - 0.5, 0.6), (0, 0, 1)]
    p.reset_camera()
    p.camera.zoom(1.32)
    p.screenshot(str(path), transparent_background=True)
    print("saved", path, f"(centre qubit {centre}, {int(inside.sum())} spins in the light cone, L = {L})")


if __name__ == "__main__":
    render_crystal()
    render_lattice()
