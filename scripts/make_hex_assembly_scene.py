"""Write the VVER-style hex fuel assembly scene used for the README renders.

The scene is illustrative, not a benchmark: 114 fuel pins and 13 guide tubes
on a flat-top hex lattice inside a hex prism of water.

Usage:
    python scripts/make_hex_assembly_scene.py docs/scenes/hex_assembly.json
"""

import json
import math
import sys

PITCH = 1.275
RINGS = 6  # visible rings of pins
N = RINGS + 1  # lattice rings (outer ring = water padding)
Z_HALF = 9.5


def hs(idx, positive):
    return {"op": "HalfSpace", "surface_idx": idx, "positive": positive}


def inter(regions):
    r = regions[0]
    for nxt in regions[1:]:
        r = {"op": "Intersection", "left": r, "right": nxt}
    return r


surfaces = [
    {"type": "CylinderZ", "center_x": 0.0, "center_y": 0.0, "radius": 0.3785, "bc": "Transmission"},
    {"type": "CylinderZ", "center_x": 0.0, "center_y": 0.0, "radius": 0.455, "bc": "Transmission"},
    {"type": "CylinderZ", "center_x": 0.0, "center_y": 0.0, "radius": 0.545, "bc": "Transmission"},
    {"type": "CylinderZ", "center_x": 0.0, "center_y": 0.0, "radius": 0.63, "bc": "Transmission"},
]
# Outer hex prism. In a flat-top (orientation Y) lattice the pin columns run
# parallel to edges with normals at 0, 60, ... degrees. Ring-6 column centres
# sit at 9s from the axis (s = pitch / sqrt(3)); the wall goes one s further,
# which stays inside the ring-7 water padding.
inradius = (1.5 * RINGS + 1.0) * PITCH / math.sqrt(3)
plane_idx = []
for k in range(6):
    a = math.radians(60 * k)
    plane_idx.append(len(surfaces))
    surfaces.append(
        {"type": "Plane", "normal": [math.cos(a), math.sin(a), 0.0], "offset": inradius, "bc": "Vacuum"}
    )
zlo = len(surfaces)
surfaces.append({"type": "PlaneZ", "z0": -Z_HALF, "bc": "Vacuum"})
zhi = len(surfaces)
surfaces.append({"type": "PlaneZ", "z0": Z_HALF, "bc": "Vacuum"})

FUEL, CLAD, WATER = 0, 1, 2
everywhere = {"op": "Union", "left": hs(0, False), "right": hs(0, True)}
inside_hex = inter([hs(i, False) for i in plane_idx] + [hs(zlo, True), hs(zhi, False)])
cells = [
    # 0-2: fuel pin (universe 1)
    {"id": 0, "region": hs(0, False), "fill": {"type": "Material", "material_idx": FUEL}},
    {"id": 1, "region": inter([hs(0, True), hs(1, False)]), "fill": {"type": "Material", "material_idx": CLAD}},
    {"id": 2, "region": hs(1, True), "fill": {"type": "Material", "material_idx": WATER}},
    # 3-5: guide tube (universe 2)
    {"id": 3, "region": hs(2, False), "fill": {"type": "Material", "material_idx": WATER}},
    {"id": 4, "region": inter([hs(2, True), hs(3, False)]), "fill": {"type": "Material", "material_idx": CLAD}},
    {"id": 5, "region": hs(3, True), "fill": {"type": "Material", "material_idx": WATER}},
    # 6: water padding (universe 3)
    {"id": 6, "region": everywhere, "fill": {"type": "Material", "material_idx": WATER}},
    # 7-8: root
    {"id": 7, "region": inside_hex, "fill": {"type": "HexLattice", "hex_lattice_idx": 0}},
    {"id": 8, "region": {"op": "Complement", "inner": inside_hex}, "fill": {"type": "Void"}},
]
universes = [
    {"id": 0, "cell_indices": [7, 8]},
    {"id": 1, "cell_indices": [0, 1, 2]},
    {"id": 2, "cell_indices": [3, 4, 5]},
    {"id": 3, "cell_indices": [6]},
]


def ring(q, r):
    return max(abs(q), abs(r), abs(q + r))


def is_corner(q, r):
    n = ring(q, r)
    return n > 0 and (q, r) in {(n, 0), (-n, 0), (0, n), (0, -n), (n, -n), (-n, n)}


stride = 2 * N + 1
lat = [3] * (stride * stride)
n_fuel = n_gt = 0
for q in range(-N, N + 1):
    for r in range(-N, N + 1):
        n = ring(q, r)
        if n > RINGS:
            continue
        gt = n == 0 or (n in (3, 5) and is_corner(q, r))
        lat[(r + N) * stride + (q + N)] = 2 if gt else 1
        n_gt += gt
        n_fuel += not gt

scene = {
    "_doc": f"Illustrative VVER-style hex assembly for the README render: {n_fuel} fuel pins, "
    f"{n_gt} guide tubes, pitch {PITCH} cm, flat-top (orientation Y). Not a benchmark.",
    "scene": {
        "surfaces": surfaces,
        "cells": cells,
        "universes": universes,
        "hex_lattices": [
            {
                "center": [0.0, 0.0, 0.0],
                "pitch_xy": PITCH,
                "pitch_z": 2 * Z_HALF + 1.0,
                "n_rings": N,
                "n_axial": 1,
                "orientation": "Y",
                "universes": lat,
            }
        ],
        "materials": [
            {
                "name": "UO2 fuel (4.4 wt% U-235)",
                "temperature": 293.6,
                "nuclides": [
                    {"zaid": 92235, "label": "U-235", "atom_density": 0.00103},
                    {"zaid": 92238, "label": "U-238", "atom_density": 0.02214},
                    {"zaid": 8016, "label": "O-16", "atom_density": 0.04634},
                ],
                "thermal_files": [],
            },
            {
                "name": "Zr cladding",
                "temperature": 293.6,
                "nuclides": [{"zaid": 40090, "label": "Zr-90", "atom_density": 0.0425}],
                "thermal_files": [],
            },
            {
                "name": "Light water",
                "temperature": 293.6,
                "nuclides": [
                    {"zaid": 1001, "label": "H-1", "atom_density": 0.0668},
                    {"zaid": 8016, "label": "O-16", "atom_density": 0.0334},
                ],
                "thermal_files": [],
            },
        ],
        "root_universe_id": 0,
    },
}

with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(scene, f, indent=1)
print(f"wrote {sys.argv[1]}: {n_fuel} fuel pins, {n_gt} guide tubes")
