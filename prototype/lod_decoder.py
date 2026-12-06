"""Decode an Affinity Scan Studio Pro streamed mesh (lod.json + lod/*.bin.gz) into plain arrays / PLY.

Format (from scripts/lod_globalmesh.py in affinity-scan-studio-pro): per tile and level one gzip file
holding chunks of <= 65,535 vertices: uint16 xyz quantised inside the chunk's own box, then uint8 rgb
(padded to 2 bytes), then uint16 triangle indices local to the chunk. Positions are relative to
`origin` in lod.json (the same origin as cloud.bin); nodes.json poses are in world coordinates.

Usage: python lod_decoder.py TOUR_DIR OUT.ply [level=2]
"""
import gzip
import json
import os
import sys

import numpy as np


def decode_level(tour, level=2):
    """Return (verts float32 (N,3) relative to origin, colours uint8 (N,3), tris uint32 (M,3), origin)."""
    manifest = json.load(open(os.path.join(tour, "lod.json")))
    V, C, T, base = [], [], [], 0
    for tile in manifest["tiles"]:
        lv = tile["levels"][level]
        if not lv["triangles"]:
            continue
        raw = gzip.open(os.path.join(tour, lv["file"]), "rb").read()
        for ch in lv["chunks"]:
            n, m = ch["vertices"], ch["triangles"]
            q = np.frombuffer(raw, "<u2", n * 3, ch["pos"]).reshape(n, 3).astype(np.float64)
            pos = np.array(ch["min"]) + q / 65535.0 * np.array(ch["scale"])
            col = np.frombuffer(raw, np.uint8, n * 3, ch["col"]).reshape(n, 3)
            idx = np.frombuffer(raw, "<u2", m * 3, ch["index"]).reshape(m, 3).astype(np.uint32)
            V.append(pos.astype(np.float32)); C.append(col.copy()); T.append(idx + base)
            base += n
    return (np.concatenate(V), np.concatenate(C), np.concatenate(T),
            np.array(manifest["origin"], np.float64))


def write_ply(path, V, C, T):
    hdr = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           f"element face {len(T)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
    vd = np.empty(len(V), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    vd["p"], vd["c"] = V, C
    fd = np.empty(len(T), dtype=[("n", "u1"), ("i", "<i4", 3)])
    fd["n"], fd["i"] = 3, T
    with open(path, "wb") as f:
        f.write(hdr); f.write(vd.tobytes()); f.write(fd.tobytes())


if __name__ == "__main__":
    tour, out = sys.argv[1], sys.argv[2]
    level = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    V, C, T, origin = decode_level(tour, level)
    print(f"level {level}: {len(V):,} vertices, {len(T):,} triangles")
    print("bounds rel. origin:", V.min(0), V.max(0))
    write_ply(out, V, C, T)
