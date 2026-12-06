# Affinity Clarity

Affinity Clarity turns a laser scan or set of panoramas into a labeled 3D mesh, so each surface (wall, floor, stair, handrail, door, ceiling) can be given the right material. The current version is a Python prototype in `prototype/`. It is tested on the Faber House scan.

> The earlier Blender addon (`Affinity Clarity v2.py` to `v11.py`, `Clarity_Join.py`) is **retired** and kept only for history. It classified objects by name only, lost Revit material slots when joining objects, and produced non-seamless, non-PBR SDXL textures. The prototype replaces it.

---

## Status

| Stage | Status |
|-------|--------|
| E57 point cloud reader | Working |
| Streamed mesh decoder (Affinity Scan Studio Pro) | Working (triangle count matches the manifest) |
| Panorama pose registration to the mesh | Working (verified on interior views) |
| Panorama to flat views to SAM masks to CLIP names | Working, naming quality is weak |
| Project labels onto the mesh | Working (14.8% of vertices labeled on the staircase crop) |
| Class to material / texture step | **Not built** |
| Blender / render stage, photoreal pass (ControlNet) | **Not built** |
| Whole-house run | **Not built** |

---

## Pipeline

```
E57 scan ──► e57_to_cloud.py ──► downsampled cloud ──► classify_and_assign.py   (geometry-rule baseline)

Tour mesh (lod.json + lod/) ──► lod_decoder.py ──► mesh
Panoramas + nodes.json poses ──► pose_check.py (alignment check)
                              └─► staircase_test.py: flat views ► SAM 2.1 masks ► CLIP names
                                         └─► project_labels_to_mesh.py ──► labeled .ply
                                         └─► render_label_check.py (mesh vs photo comparison)
```

| Script | What it does |
|--------|--------------|
| `e57_to_cloud.py` | Chunked E57 reader and voxel downsampler. Handles scanners that write 16-bit color while declaring 8-bit. |
| `classify_and_assign.py` | Rule-based point classifier (geometry and color). A baseline stand-in for a learned classifier. Weak: about 34% unclassified. |
| `lod_decoder.py` | Decodes the Affinity Scan Studio Pro streamed mesh (`lod.json` + `lod/*.bin.gz`) into arrays or PLY. |
| `pose_check.py` | Confirms panorama poses register with the mesh. Convention: azimuth sign -1, `local = Rᵀ(world − pos)`. |
| `staircase_test.py` | Cuts panoramas into flat views, segments them with SAM 2.1, names each mask with CLIP. |
| `mesh_render.py` | GPU triangle renderer (moderngl) giving a real depth buffer for visibility tests. |
| `project_labels_to_mesh.py` | Votes the 2D labels onto visible mesh vertices (pooled over 20 cm) and writes PLYs for MeshLab. |
| `render_label_check.py` | Renders the labeled mesh from the photo cameras next to the photo and its 2D labels. |

---

## Dependencies

### Local AI models

All models run locally on Apple GPU (MPS). Run with `HF_HUB_OFFLINE=1` once the weights are cached.

| Model | Source | Role | Status |
|-------|--------|------|--------|
| **SAM 2.1 hiera-small** | `facebook/sam2.1-hiera-small` (Hugging Face) | Segments each flat view into unlabeled masks from a grid of point prompts. | In use, good mask quality |
| **CLIP ViT-B/32 (laion2B)** | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (open_clip) | Names each mask by matching a crop of it against a text vocabulary. | In use, **weakest link**: it names almost everything, so its "named" rate is not a quality measure. Stair steps, rug and floor are often mislabeled. |
| **Gemma 4 12B (vision)** | LM Studio | Candidate replacement namer. Not wired in yet. | Planned |
| **Qwen3.5 9B** | LM Studio | Text model, available locally. | Not used |
| **SAM 3** | n/a | Possible replacement if it supports text prompts. Not evaluated. | Evaluate |
| **ControlNet + SDXL/FLUX** (cloud GPU) | n/a | Photoreal pass for the final render. | Planned |

External tools to compare: Neurones 3D desktop build (point cloud classifier, paid, classifies but does not make textures).

### Software

- Python 3.12 ML environment: `torch torchvision transformers open_clip_torch pillow numpy scipy matplotlib safetensors accelerate moderngl`
- Python 3.14 environment with `pye57` for E57 reading (`e57_to_cloud.py` only)
- [LM Studio](https://lmstudio.ai) with its local server running, only if you use Gemma or Qwen
- MeshLab, to view the output `.ply` files (vertex colors on, lights off)

### Data inputs

- E57 scan, for example `Faber_House_2026-05-06-172816.e57` (201M points, 8.4 GB)
- Affinity Scan Studio Pro tour folder: `lod.json` + `lod/` mesh, panoramas, `nodes.json` poses, `stairs.json`

---

## Usage

```bash
export HF_HUB_OFFLINE=1
python prototype/e57_to_cloud.py INPUT.e57 cloud.npz 0.05
python prototype/lod_decoder.py TOUR_DIR out.ply 2
python prototype/staircase_test.py --nodes 213 214 215 216 217 218 219
python prototype/project_labels_to_mesh.py --radius 14 --level 1
python prototype/render_label_check.py
```

Outputs go to `prototype/output_*/` (git-ignored). Open `output_staircase/mesh/staircase_labels.ply` in MeshLab. `legend.png` is the color key.

Note: `staircase_test.py` and `pose_check.py` have the tour path hard-coded. Edit `TOUR` before running on another scan.

---

## Known limits

- CLIP naming is unreliable. Swap it before trusting classes.
- Only 7 of 244 panoramas were used, so only about 15% of the crop is labeled.
- "person" (the scanner operator) is never placed on the mesh.
- The class to material step does not exist yet. The plan is to default to "keep captured texture".

## Next steps

1. Replace CLIP with a stronger namer (Gemma 4 12B or SAM 3) and compare.
2. Add more panoramas for coverage.
3. Try the Neurones 3D desktop build on the E57 and compare classes.
4. Build the class to material step on the labeled mesh.
5. Decide the deliverable: rendered image, Blender scene, or USD/GLB export.
