"""Prototype: classify a downsampled point cloud and assign a material recipe per class.

Stand-in for a learned classifier (e.g. Neurones 3D). Rule-based on geometry + colour so the
rest of the pipeline (class -> recipe -> texture reference) can be tested on a real scan.

Usage: python classify_and_assign.py CLOUD.npz OUT_DIR
Outputs in OUT_DIR:
  classified.ply     points coloured by class (open in CloudCompare / MeshLab)
  classes.npy        uint8 class id per point
  materials.json     class -> recipe, with real colour statistics sampled from the scan
  report.txt         class counts and percentages
"""
import json
import os
import sys
import colorsys

import numpy as np
from scipy.spatial import cKDTree

CLASSES = ["unclassified", "ground", "roof", "wall", "vegetation", "other_vertical", "other_horizontal"]
CLASS_RGB = {
    "unclassified": (128, 128, 128), "ground": (150, 100, 50), "roof": (200, 50, 50),
    "wall": (230, 230, 60), "vegetation": (40, 170, 60), "other_vertical": (60, 130, 230),
    "other_horizontal": (200, 120, 220),
}

# class -> material recipe. This table is the "decision point" and is meant to be edited.
RECIPES = {
    "ground": {"method": "bake_or_reference", "pbr": "asphalt_or_soil", "roughness": 0.9},
    "roof": {"method": "reference_generate", "pbr": "roofing", "roughness": 0.8},
    "wall": {"method": "reference_generate", "pbr": "facade", "roughness": 0.7},
    "vegetation": {"method": "bake", "pbr": "foliage", "roughness": 0.9},
    "other_vertical": {"method": "bake_or_reference", "pbr": "generic", "roughness": 0.7},
    "other_horizontal": {"method": "bake_or_reference", "pbr": "generic", "roughness": 0.7},
}


def normals_and_features(xyz, k=16):
    tree = cKDTree(xyz)
    _, nn = tree.query(xyz, k=k)
    nb = xyz[nn] - xyz[nn].mean(axis=1, keepdims=True)           # (N,k,3)
    cov = np.einsum("nki,nkj->nij", nb, nb) / k
    w, v = np.linalg.eigh(cov)                                    # ascending
    normal = v[:, :, 0]
    normal[normal[:, 2] < 0] *= -1
    planarity = (w[:, 1] - w[:, 0]) / np.maximum(w[:, 2], 1e-12)
    surface_var = w[:, 0] / np.maximum(w.sum(axis=1), 1e-12)     # high = rough/volumetric
    return normal, planarity, surface_var


def chunked_features(xyz, chunk=2_000_000, k=16):
    n = len(xyz)
    normal = np.zeros((n, 3), np.float32)
    planar = np.zeros(n, np.float32)
    svar = np.zeros(n, np.float32)
    tree = cKDTree(xyz)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        _, nn = tree.query(xyz[s:e], k=k, workers=-1)
        nb = xyz[nn]
        nb = nb - nb.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", nb, nb) / k
        w, v = np.linalg.eigh(cov)
        nrm = v[:, :, 0]
        nrm[nrm[:, 2] < 0] *= -1
        normal[s:e] = nrm
        planar[s:e] = (w[:, 1] - w[:, 0]) / np.maximum(w[:, 2], 1e-12)
        svar[s:e] = w[:, 0] / np.maximum(w.sum(axis=1), 1e-12)
        print(f"  features {e}/{n}", flush=True)
    return normal, planar, svar


def hsv(rgb):
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(1), x.min(1)
    d = mx - mn
    h = np.zeros(len(x), np.float32)
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    m = d > 1e-6
    h[m & (mx == r)] = ((g - b)[m & (mx == r)] / d[m & (mx == r)]) % 6
    h[m & (mx == g)] = ((b - r)[m & (mx == g)] / d[m & (mx == g)]) + 2
    h[m & (mx == b)] = ((r - g)[m & (mx == b)] / d[m & (mx == b)]) + 4
    h = h * 60.0
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    return h, s, mx


def classify(xyz, rgb):
    normal, planar, svar = chunked_features(xyz)
    up = np.abs(normal[:, 2])                      # 1 = horizontal surface, 0 = vertical
    z = xyz[:, 2]
    ground_z = np.percentile(z, 2)
    h_above = z - ground_z
    h, s, v = hsv(rgb)
    cls = np.zeros(len(xyz), np.uint8)
    idx = {c: i for i, c in enumerate(CLASSES)}

    horizontal = up > 0.9
    vertical = up < 0.3

    # vegetation: green-ish hue and rough / non-planar surface
    green = (h > 70) & (h < 170) & (s > 0.15)
    veg = green & ((svar > 0.02) | (planar < 0.5))
    cls[veg] = idx["vegetation"]

    free = cls == 0
    # ground: low horizontal surfaces (within 0.6 m of the ground level estimate)
    cls[free & horizontal & (h_above < 0.6)] = idx["ground"]
    # roof: high horizontal surfaces (above the 70th percentile of height of the structure)
    roof_h = np.percentile(h_above[horizontal & ~veg], 85) if (horizontal & ~veg).any() else 1e9
    cls[(cls == 0) & horizontal & (h_above > max(roof_h * 0.6, 2.5))] = idx["roof"]
    # wall: planar vertical surfaces above ground level
    cls[(cls == 0) & vertical & (planar > 0.5) & (h_above > 0.3)] = idx["wall"]
    cls[(cls == 0) & vertical] = idx["other_vertical"]
    cls[(cls == 0) & horizontal] = idx["other_horizontal"]
    return cls


def write_ply(path, xyz, rgb):
    n = len(xyz)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).encode()
    data = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                              ("r", "u1"), ("g", "u1"), ("b", "u1")])
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    data["r"], data["g"], data["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(header)
        f.write(data.tobytes())


def main(src, out):
    os.makedirs(out, exist_ok=True)
    d = np.load(src)
    xyz, rgb = d["xyz"], d["rgb"]
    print("points:", len(xyz), flush=True)
    cls = classify(xyz, rgb)
    np.save(os.path.join(out, "classes.npy"), cls)

    vis = np.array([CLASS_RGB[CLASSES[c]] for c in cls], np.uint8)
    write_ply(os.path.join(out, "classified.ply"), xyz, vis)
    write_ply(os.path.join(out, "original_colour.ply"), xyz, rgb)

    mats, lines = {}, []
    for i, name in enumerate(CLASSES):
        m = cls == i
        cnt = int(m.sum())
        lines.append(f"{name:18s} {cnt:10d}  {100*cnt/len(cls):5.1f}%")
        if cnt == 0 or name not in RECIPES:
            continue
        col = rgb[m].astype(np.float32)
        mats[name] = {
            **RECIPES[name],
            "points": cnt,
            "median_rgb": [int(x) for x in np.median(col, axis=0)],
            "p10_rgb": [int(x) for x in np.percentile(col, 10, axis=0)],
            "p90_rgb": [int(x) for x in np.percentile(col, 90, axis=0)],
        }
    json.dump(mats, open(os.path.join(out, "materials.json"), "w"), indent=2)
    open(os.path.join(out, "report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
