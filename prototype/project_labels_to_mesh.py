"""Project the staircase photo labels onto the Faber House mesh and write a PLY for MeshLab.

For every labelled view from staircase_test.py (camera = pano pose + yaw/pitch/fov):
  1. project each mesh vertex into the view
  2. keep it only if nothing nearer covers that pixel (depth buffer from the vertices themselves)
  3. add the pixel's class to the vertex's vote, weighted by the label confidence
Then each vertex takes its winning class. Vertices no view reached stay grey. "person" (the scanner
operator) is never voted onto the mesh.

Pose convention (verified in pose_check.py): local = R^T (world - pos); view axes as in staircase_test.

Usage: python project_labels_to_mesh.py [--radius 14] [--level 1]
Outputs in prototype/output_staircase/mesh/:
  staircase_labels.ply     vertex colour = class      (open this in MeshLab)
  staircase_original.ply   same crop, original scan colours (for comparing)
  staircase_confidence.ply vertex colour = vote strength (dark = weak / single view)
  legend.png, stats.txt
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from scipy.ndimage import minimum_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lod_decoder import decode_level, write_ply          # noqa: E402
from staircase_test import TOUR, quat_R                   # noqa: E402  (pose maths, no ML imports used)

ZB = 160                       # depth-buffer resolution per view
STAIR_NODES = [213, 214, 215, 216, 217, 218, 219]


def palette(n):
    """n visually distinct colours (golden-ratio hues, alternating brightness); none is grey."""
    import colorsys
    out = []
    for i in range(n):
        h = (i * 0.61803398875) % 1.0
        s, v = (0.85, 0.95) if i % 2 == 0 else (0.55, 0.80)
        out.append([int(255 * c) for c in colorsys.hsv_to_rgb(h, s, v)])
    return np.array(out, np.uint8)


def crop_mesh(V, C, T, centre, radius):
    keep = np.linalg.norm(V[:, :2] - centre[:2], axis=1) < radius
    new = -np.ones(len(V), np.int64)
    new[keep] = np.arange(keep.sum())
    tk = keep[T].all(axis=1)
    return V[keep], C[keep], new[T[tk]].astype(np.uint32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, default=14.0)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--smooth", type=float, default=0.20, help="neighbourhood (m) for pooling votes; 0 = off")
    ap.add_argument("--src", default=os.path.join(HERE, "output_staircase"))
    a = ap.parse_args()
    out = os.path.join(a.src, "mesh")
    os.makedirs(out, exist_ok=True)

    meta = json.load(open(os.path.join(a.src, "views.json")))
    vocab, views = meta["vocab"], meta["views"]
    K = len(vocab)
    person = vocab.index("person") if "person" in vocab else -1
    nodes = {n["id"]: n for n in json.load(open(os.path.join(TOUR, "nodes.json")))["nodes"]}

    print("decoding mesh level", a.level, flush=True)
    V, C, T, origin = decode_level(TOUR, a.level)
    cpos = np.mean([[nodes[i]["x"], nodes[i]["y"], nodes[i]["z"]] for i in STAIR_NODES], axis=0) - origin
    V, C, T = crop_mesh(V, C, T, cpos, a.radius)
    print(f"cropped to {len(V):,} vertices, {len(T):,} triangles (radius {a.radius} m)", flush=True)
    V64 = V.astype(np.float64)
    from mesh_render import MeshRenderer
    rend = MeshRenderer(V, T, np.zeros((len(V), 3), np.float32), size=640)

    votes = np.zeros((len(V), K), np.float32)
    nviews = np.zeros(len(V), np.int32)
    Rcache = {}
    for vi, v in enumerate(views):
        n = nodes[v["node"]]
        pos = np.array([n["x"], n["y"], n["z"]]) - origin
        R = Rcache.setdefault(v["node"], quat_R(n["q"]))
        d = V64 - pos
        local = d @ R                                   # = R^T d for each row
        dist = np.linalg.norm(d, axis=1)

        az, el = math.radians(v["yaw"]), math.radians(v["pitch"])
        fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        zc, xc, yc = local @ fwd, local @ right, local @ up
        S = v["size"]
        f = (S / 2) / math.tan(math.radians(v["fov"]) / 2)
        ok = zc > 0.2
        j = np.full(len(V), -1.0); i = np.full(len(V), -1.0)
        j[ok] = S / 2 + f * xc[ok] / zc[ok]
        i[ok] = S / 2 - f * yc[ok] / zc[ok]
        inb = ok & (j >= 0) & (j < S) & (i >= 0) & (i < S) & (dist < 40)
        idx = np.where(inb)[0]
        if len(idx) == 0:
            continue
        jj, ii = j[idx].astype(int), i[idx].astype(int)

        # visibility from a real triangle depth buffer: a vertex is seen if no surface is nearer along its pixel
        _, zimg = rend.render(pos, R, v["yaw"], v["pitch"], v["fov"])
        zb = zimg[ii, jj]
        vis = (zb > 0) & (zc[idx] <= zb + 0.06 + 0.02 * zc[idx])

        data = np.load(os.path.join(a.src, v["tag"] + ".npz"))
        lab, conf = data["label"][ii, jj], data["conf"][ii, jj].astype(np.float32)
        use = vis & (lab != 255) & (lab != person)
        sel = idx[use]
        np.add.at(votes, (sel, lab[use].astype(int)), conf[use])
        nviews[idx[vis]] += 1
        if (vi + 1) % 20 == 0:
            print(f"  view {vi + 1}/{len(views)}", flush=True)

    raw_labelled = votes.sum(1) > 0.2
    if a.smooth > 0:
        # Pool each vertex's normalised votes with its neighbours' (within `smooth` metres). CLIP names
        # neighbouring patches of one wall differently; pooling in 3D turns that speckle into regions.
        from scipy.spatial import cKDTree
        print(f"smoothing votes over {a.smooth} m neighbourhoods", flush=True)
        tree = cKDTree(V64)
        prob = votes / np.maximum(votes.sum(1, keepdims=True), 1e-6)       # one vote per vertex, not per pixel
        strength = np.minimum(votes.sum(1), 3.0) / 3.0                       # barely-seen vertices count less
        pooled = np.zeros_like(votes)
        for s in range(0, len(V), 100_000):
            dd, nn = tree.query(V64[s:s + 100_000], k=24, distance_upper_bound=a.smooth, workers=-1)
            valid = np.isfinite(dd)
            nn = np.where(valid, nn, 0)
            w = (strength[nn] * valid)[..., None]
            pooled[s:s + 100_000] = (prob[nn] * w).sum(1)
        votes = pooled
    total = votes.sum(1)
    win = votes.argmax(1)
    labelled = total > (0.2 if a.smooth == 0 else 0.5)
    pal = palette(K)
    col = np.full((len(V), 3), 70, np.uint8)
    col[labelled] = pal[win[labelled]]
    share = np.where(total > 0, votes.max(1) / np.maximum(total, 1e-6), 0)      # agreement 0..1
    strength = np.clip(total / 3.0, 0, 1) * share                               # more + agreeing votes = brighter
    conf_col = (np.stack([strength] * 3, 1) * 255).astype(np.uint8)

    write_ply(os.path.join(out, "staircase_labels.ply"), V, col, T)
    write_ply(os.path.join(out, "staircase_original.ply"), V, C, T)
    write_ply(os.path.join(out, "staircase_confidence.ply"), V, conf_col, T)

    # legend
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cnt = np.bincount(win[labelled], minlength=K)
    order = np.argsort(-cnt)
    fig, ax = plt.subplots(figsize=(4.2, 0.28 * K + 0.8))
    for r, k in enumerate(order):
        ax.add_patch(plt.Rectangle((0, r), 0.8, 0.8, color=pal[k] / 255))
        ax.text(1.0, r + 0.4, f"{vocab[k]}  ({100 * cnt[k] / max(labelled.sum(), 1):.1f}%)", va="center", fontsize=9)
    ax.add_patch(plt.Rectangle((0, K), 0.8, 0.8, color=np.array([70, 70, 70]) / 255))
    ax.text(1.0, K + 0.4, "no view reached it", va="center", fontsize=9)
    ax.set_xlim(0, 5); ax.set_ylim(K + 1, -0.3); ax.axis("off")
    plt.savefig(os.path.join(out, "legend.png"), dpi=110, bbox_inches="tight")

    lines = [f"vertices {len(V):,}  reached by a view {raw_labelled.sum():,} ({100 * raw_labelled.mean():.1f}%)",
             f"labelled after smoothing {labelled.sum():,} ({100 * labelled.mean():.1f}%)",
             f"mean views per labelled vertex {nviews[labelled].mean():.1f}",
             f"mean vote agreement {share[labelled].mean():.2f}"]
    lines += [f"{vocab[k]:18s} {cnt[k]:9,d} {100 * cnt[k] / max(labelled.sum(), 1):5.1f}%" for k in order if cnt[k]]
    open(os.path.join(out, "stats.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    np.savez_compressed(os.path.join(out, "vertex_labels.npz"), xyz=V, win=win.astype(np.uint8),
                        labelled=labelled, votes=votes, vocab=np.array(vocab))


if __name__ == "__main__":
    main()
