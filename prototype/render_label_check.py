"""Render the labelled staircase mesh from the photo cameras, beside the photo and its 2D labels."""
import json, sys, os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lod_decoder import decode_level
from staircase_test import TOUR, quat_R
from project_labels_to_mesh import crop_mesh, palette, STAIR_NODES
from mesh_render import MeshRenderer
base = os.path.join(HERE, "output_staircase") + "/"
V, C, T, O = decode_level(TOUR, 1)
nodes = {n["id"]: n for n in json.load(open(TOUR + "/nodes.json"))["nodes"]}
cpos = np.mean([[nodes[i]["x"], nodes[i]["y"], nodes[i]["z"]] for i in STAIR_NODES], axis=0) - O
V, C, T = crop_mesh(V, C, T, cpos, 14.0)
z = np.load(base + "mesh/vertex_labels.npz"); win, lab = z["win"], z["labelled"]
pal = palette(len(z["vocab"]))
col = np.where(lab[:, None], pal[win], np.array([70, 70, 70], np.uint8)) / 255.0
rend = MeshRenderer(V, T, col)
views = {v["tag"]: v for v in json.load(open(base + "views.json"))["views"]}
tags = sys.argv[1:] or ["n214_p1_y3", "n216_p0_y0", "n218_p1_y0", "n217_p1_y2"]
fig, ax = plt.subplots(len(tags), 3, figsize=(16, 5.4 * len(tags)))
for r, t in enumerate(tags):
    v = views[t]; n = nodes[v["node"]]; pos = np.array([n["x"], n["y"], n["z"]]) - O
    img, zz = rend.render(pos, quat_R(n["q"]), v["yaw"], v["pitch"], v["fov"])
    ax[r, 0].imshow(Image.open(base + t + "_view.jpg")); ax[r, 0].set_title(t + " photo")
    ax[r, 1].imshow(Image.open(base + t + "_labels.jpg")); ax[r, 1].set_title("2D labels on the photo")
    ax[r, 2].imshow(img); ax[r, 2].set_title("labels on the MESH (grey = no view reached it)")
    for a in ax[r]: a.axis("off")
plt.tight_layout(); plt.savefig(base + "mesh/check_same_camera.jpg", dpi=50)
print("ok")
