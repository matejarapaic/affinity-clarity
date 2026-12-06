"""Staircase test: panorama -> flat views -> SAM 2.1 masks -> CLIP names, all local (Apple GPU).

For each chosen panorama node:
  1. cut the equirect pano into perspective views (several yaws x pitches)
  2. SAM 2.1 segments each view with a grid of point prompts (no labels yet)
  3. CLIP names each mask from a vocabulary (crop of the mask, background dimmed)
Outputs per view: overlay PNG, label map (.npz) and the camera it was cut with (views.json), so a
later step can project the labels onto the mesh. Uses the pose convention verified in pose_check.py:
local = R^T (world - pos), azimuth sign -1, u = 0.5 - az/2pi, v = 0.5 - el/pi.

Usage:
  python staircase_test.py [--nodes 214 215 216] [--yaws 6] [--pitches -20 15 45] [--out DIR]
Run with the ML venv (python 3.12, torch + transformers + open_clip) and HF_HUB_OFFLINE=1.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

TOUR = os.path.expanduser("~/Affinity Scan Studio Pro/viewer/faber-house-2026-05-06-172816-1")
# Interior vocabulary for the staircase. Each entry is (label, text CLIP sees). Descriptive text
# separates look-alikes (a plain wall vs a wall lamp); "person" is the scanner operator, to be dropped.
VOCAB_TEXT = [
    ("chandelier", "a chandelier hanging from a ceiling"),
    ("chair", "a chair"),
    ("door", "a wooden door"),
    ("window", "a glass window with a frame"),
    ("stair railing", "a wooden stair railing with balusters"),
    ("handrail", "a curved wooden handrail"),
    ("stair steps", "wooden stair steps"),
    ("wooden floor", "a wooden floor"),
    ("wall", "a plain white painted wall"),
    ("ceiling", "a white ceiling"),
    ("rug", "a rug or doormat on a floor"),
    ("picture frame", "a framed picture on a wall"),
    ("plant", "a potted plant"),
    ("wall sconce", "a small wall sconce light fixture"),
    ("table", "a table"),
    ("person", "a person wearing a shirt"),
    ("cabinet", "a wooden cabinet or cupboard"),
    ("mirror", "a mirror"),
    ("curtain", "a curtain"),
    ("column", "a column or pillar"),
    ("archway trim", "decorative wooden archway trim"),
    ("fire extinguisher", "a red fire extinguisher"),
    ("vent", "an air vent grille"),
]
VOCAB = [v[0] for v in VOCAB_TEXT]
PROMPT = "{}"
MIN_CONF = 0.25          # below this a mask stays "unknown"
FOV_DEG = 80.0
VIEW = 640               # px, square


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ------------------------------------------------------------------ geometry
def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def view_rays(yaw_deg, pitch_deg, fov_deg=FOV_DEG, size=VIEW):
    """Unit rays in the pano's LOCAL frame, shape (size,size,3). yaw/pitch are local az/el."""
    az, el = math.radians(yaw_deg), math.radians(pitch_deg)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f = (size / 2) / math.tan(math.radians(fov_deg) / 2)
    j, i = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    r = fwd + ((j - size / 2) / f)[..., None] * right - ((i - size / 2) / f)[..., None] * up
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def sample_pano(pano_t, rays):
    """pano_t: (1,3,H,W) float tensor; rays local (S,S,3) -> (S,S,3) uint8 view."""
    az = np.arctan2(rays[..., 1], rays[..., 0])
    el = np.arcsin(np.clip(rays[..., 2], -1, 1))
    u = 0.5 - az / (2 * math.pi)
    v = 0.5 - el / math.pi
    grid = torch.from_numpy(np.stack([2 * u - 1, 2 * v - 1], -1)).float()[None]
    out = F.grid_sample(pano_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out[0].permute(1, 2, 0).clamp(0, 255).byte().numpy()


# ------------------------------------------------------------------ SAM 2.1
class Segmenter:
    def __init__(self):
        from transformers import Sam2Model, Sam2Processor
        self.dev = device()
        self.proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-small")
        self.model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-small").to(self.dev).eval()

    @torch.no_grad()
    def masks(self, img, grid=14, chunk=49, min_iou=0.80, min_area=0.004, dedupe_iou=0.80):
        """Automatic masks from a grid of single-point prompts. Returns list of (bool HxW, score)."""
        H, W = img.shape[:2]
        pre = self.proc(images=Image.fromarray(img), return_tensors="pt")
        pv = pre["pixel_values"].to(self.dev)
        emb = self.model.get_image_embeddings(pv)
        xs = (np.arange(grid) + 0.5) / grid * W
        ys = (np.arange(grid) + 0.5) / grid * H
        pts = [[float(x), float(y)] for y in ys for x in xs]
        found = []
        for s in range(0, len(pts), chunk):
            p = pts[s:s + chunk]
            ip = self.proc(images=Image.fromarray(img), input_points=[[[q] for q in p]],
                           input_labels=[[[1] for _ in p]], return_tensors="pt")
            out = self.model(image_embeddings=emb,
                             input_points=ip["input_points"].to(self.dev),
                             input_labels=ip["input_labels"].to(self.dev),
                             multimask_output=True)      # 3 granularities per point: part / object / whole
            m = self.proc.post_process_masks(out.pred_masks.cpu(), ip["original_sizes"])[0]  # (n,3,H,W)
            sc = out.iou_scores.cpu().reshape(m.shape[0], m.shape[1])
            for k in range(m.shape[0]):
                for g in range(m.shape[1]):
                    mk = m[k, g].numpy().astype(bool)
                    if sc[k, g] >= min_iou and mk.mean() >= min_area and mk.mean() < 0.85:
                        found.append((mk, float(sc[k, g])))
        found.sort(key=lambda t: -t[1])
        keep = []
        for mk, sc in found:
            dup = False
            for mk2, _ in keep:
                inter = (mk & mk2).sum()
                if inter / max(mk.sum() + mk2.sum() - inter, 1) > dedupe_iou:
                    dup = True
                    break
            if not dup:
                keep.append((mk, sc))
        return keep


# ------------------------------------------------------------------ CLIP
class Namer:
    def __init__(self):
        import open_clip
        self.dev = device()
        import glob
        weights = glob.glob(os.path.expanduser(
            "~/.cache/huggingface/hub/models--laion--CLIP-ViT-B-32-laion2B-s34B-b79K/snapshots/*/open_clip_model.safetensors"))[0]
        self.model, _, self.pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained=weights)
        self.model = self.model.to(self.dev).eval()
        tok = open_clip.get_tokenizer("ViT-B-32")
        with torch.no_grad():
            t = self.model.encode_text(tok([PROMPT.format(v[1]) for v in VOCAB_TEXT]).to(self.dev))
            self.text = F.normalize(t, dim=-1)

    @torch.no_grad()
    def name(self, img, mask):
        ys, xs = np.where(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pad = int(0.1 * max(y1 - y0, x1 - x0))
        y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
        y1, x1 = min(img.shape[0], y1 + pad), min(img.shape[1], x1 + pad)
        crop = img[y0:y1, x0:x1].astype(np.float32)
        m = mask[y0:y1, x0:x1][..., None]
        crop = crop * m + 124.0 * (1 - m)               # grey out everything outside the mask
        im = self.pre(Image.fromarray(crop.astype(np.uint8))).unsqueeze(0).to(self.dev)
        f = F.normalize(self.model.encode_image(im), dim=-1)
        prob = (100.0 * f @ self.text.T).softmax(-1)[0].cpu().numpy()
        k = int(prob.argmax())
        return k, float(prob[k]), prob


# ------------------------------------------------------------------ main
def colour(k):
    rng = np.random.default_rng(k * 7919 + 13)
    return (rng.random(3) * 190 + 50).astype(np.uint8)


def overlay(img, label_map, items):
    out = img.astype(np.float32).copy()
    for k in np.unique(label_map):
        if k == 255:
            continue
        m = label_map == k
        out[m] = out[m] * 0.45 + colour(int(k)) * 0.55
    im = Image.fromarray(out.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for (mk, k, conf) in items:
        ys, xs = np.where(mk)
        d.text((int(xs.mean()) - 20, int(ys.mean())), f"{VOCAB[k]} {conf:.2f}", fill=(255, 255, 255))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, nargs="+", default=[216])
    ap.add_argument("--yaws", type=int, default=6)
    ap.add_argument("--pitches", type=float, nargs="+", default=[-20, 15, 45])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_staircase"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    nodes = {n["id"]: n for n in json.load(open(os.path.join(TOUR, "nodes.json")))["nodes"]}
    seg, namer = Segmenter(), Namer()
    meta, sheet = [], []
    t0 = time.time()
    for nid in a.nodes:
        n = nodes[nid]
        pano = np.asarray(Image.open(os.path.join(TOUR, n["image"])).convert("RGB"), np.float32)
        pano_t = torch.from_numpy(pano).permute(2, 0, 1)[None]
        for pi, pitch in enumerate(a.pitches):
            for yi in range(a.yaws):
                yaw = yi * 360.0 / a.yaws
                img = sample_pano(pano_t, view_rays(yaw, pitch))
                ms = seg.masks(img)
                label_map = np.full(img.shape[:2], 255, np.uint8)
                conf_map = np.zeros(img.shape[:2], np.float16)
                items = []
                for mk, sc in sorted(ms, key=lambda t: -t[0].sum()):   # big first, small paint over
                    k, conf, _ = namer.name(img, mk)
                    if conf >= MIN_CONF:
                        label_map[mk] = k
                        conf_map[mk] = conf
                        items.append((mk, k, conf))
                tag = f"n{nid}_p{pi}_y{yi}"
                Image.fromarray(img).save(os.path.join(a.out, tag + "_view.jpg"), quality=90)
                ov = overlay(img, label_map, items)
                ov.save(os.path.join(a.out, tag + "_labels.jpg"), quality=90)
                np.savez_compressed(os.path.join(a.out, tag + ".npz"), label=label_map, conf=conf_map)
                meta.append({"tag": tag, "node": nid, "yaw": yaw, "pitch": pitch, "fov": FOV_DEG,
                             "size": VIEW, "masks": len(ms), "labelled": len(items)})
                sheet.append((img, np.asarray(ov)))
                print(f"{tag}: {len(ms)} masks, {len(items)} named  ({time.time() - t0:.0f}s)", flush=True)
    json.dump({"vocab": VOCAB, "min_conf": MIN_CONF, "views": meta},
              open(os.path.join(a.out, "views.json"), "w"), indent=1)

    # contact sheet: photo above its labelled overlay, 6 columns
    if len(sheet) > 18:                                   # keep the sheet viewable: 18 evenly spaced views
        sheet = [sheet[int(i * len(sheet) / 18)] for i in range(18)]
    cols, th = min(6, len(sheet)), 320
    rows = math.ceil(len(sheet) / cols)
    canvas = Image.new("RGB", (cols * th, rows * th * 2))
    for i, (im, ov) in enumerate(sheet):
        r, c = divmod(i, cols)
        canvas.paste(Image.fromarray(im).resize((th, th)), (c * th, r * th * 2))
        canvas.paste(Image.fromarray(ov).resize((th, th)), (c * th, r * th * 2 + th))
    canvas.save(os.path.join(a.out, "contact_sheet.jpg"), quality=88)
    print("done", len(sheet), "views in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
