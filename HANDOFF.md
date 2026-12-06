# Affinity Clarity — Handoff Notes

Written 2026-12-06 so a fresh Claude Code session (new account) can pick up where the last one left off. Read this first, then `README.md`.

## 1. What this project is

Affinity Clarity turns a laser scan or panorama set of a building into a **labeled 3D mesh**, so each surface (wall, floor, stair, handrail, door, ceiling) can get the right material. Test subject: the **Faber House** scan.

Two generations of code live in this repo:

| Generation | Files | Status |
|---|---|---|
| **Blender addon** | `Affinity Clarity v2.py` … `v11.py`, `Clarity_Join.py`, `Affinity Clarity Project Summary.pdf` | **Retired.** Kept for history only. |
| **Python prototype** | `prototype/*.py` | **Current.** All new work goes here. |

Why the addon was retired: it classified objects by name only, lost Revit material slots when joining objects, and produced non-seamless, non-PBR SDXL textures.

The addon was a 4-phase Blender pipeline: group/join Revit meshes by name, Gemma 3 4B (vLLM) writes SDXL prompts per element, SDXL via ComfyUI makes 1024px albedo textures, then Principled BSDF materials plus a Hosek-Wilkie sky are applied. Its bug-fix history (IDProperty 63-char key limit, sky enum changes, no UVs on Revit exports so Object coordinates are used, tiling scale 0.5) is in the PDF if you ever revisit it. Note the version mismatch: `bl_info` says Blender 3.6+, the PDF says Blender 5.1.

## 2. Repo and environment

- Repo: `/Users/matejarapaic/Desktop/Affinity/Affinity Clarity` (moved from `Desktop/Affinity Clarity`).
- Remote: `https://github.com/matejarapaic/affinity-clarity.git`. Branch `new-3dc`, `main` is the PR base. Working tree was clean at handoff.
- Commits: `18c62a2` addon v11, `de0539b` prototype and earlier versions, `132a1bb` README rewrite.
- `.gitignore`: `prototype/output_*/`, `__pycache__/`, `.DS_Store`. Outputs are not in git, so they exist only on this Mac.
- Claude memory dir for this project was empty, so nothing carries over from there. This file is the context.

### Related projects on this machine
Claude project folders also exist for `~/Affinity Scan Studio Pro` (the tool that produces the tour/mesh data the prototype consumes) and `Desktop/Affinity/Affinity Scan Studio`. The prototype reads its tour folder from there.

### Software
- Python 3.12 ML env: `torch torchvision transformers open_clip_torch pillow numpy scipy matplotlib safetensors accelerate moderngl`
- Python 3.14 env with `pye57` (only for `e57_to_cloud.py`)
- LM Studio with local server (only if using Gemma / Qwen)
- MeshLab to view `.ply` output (vertex colors on, lights off)
- All models run locally on Apple GPU (MPS). Use `export HF_HUB_OFFLINE=1` once weights are cached in `~/.cache/huggingface/hub`.

### Data inputs (not in repo)
- E57 scan: `Faber_House_2026-05-06-172816.e57` (201M points, 8.4 GB)
- Tour folder: `~/Affinity Scan Studio Pro/viewer/faber-house-2026-05-06-172816-1` containing `lod.json`, `lod/*.bin.gz`, panoramas, `nodes.json` (poses), `stairs.json`
- **Hard-coded paths to fix when moving machines or scans:** `TOUR` in `prototype/staircase_test.py:26`, `tour` in `prototype/pose_check.py:5`, and the `sys.path.insert` in `pose_check.py:3`.

## 3. Pipeline (prototype)

```
E57 ──► e57_to_cloud.py ──► downsampled cloud ──► classify_and_assign.py   (rule baseline)
Tour mesh ──► lod_decoder.py ──► mesh
Panoramas + nodes.json ──► pose_check.py (alignment)
                       └─► staircase_test.py: flat views ► SAM 2.1 masks ► CLIP names
                               └─► project_labels_to_mesh.py ──► labeled .ply
                               └─► render_label_check.py (mesh vs photo)
```

`mesh_render.py` is a moderngl GPU triangle renderer used for depth-buffer visibility tests.

Commands:
```bash
export HF_HUB_OFFLINE=1
python prototype/e57_to_cloud.py INPUT.e57 cloud.npz 0.05
python prototype/lod_decoder.py TOUR_DIR out.ply 2
python prototype/staircase_test.py --nodes 213 214 215 216 217 218 219
python prototype/project_labels_to_mesh.py --radius 14 --level 1
python prototype/render_label_check.py
```
Open `prototype/output_staircase/mesh/staircase_labels.ply` in MeshLab; `legend.png` is the color key.

Key convention to remember: panorama pose registration uses azimuth sign -1 and `local = Rᵀ(world − pos)`.

## 4. Where things stand

| Stage | Status |
|---|---|
| E57 reader | Working |
| Streamed mesh decoder | Working (triangle count matches manifest) |
| Panorama pose registration | Working (verified on interior views) |
| Panorama ► flat views ► SAM masks ► CLIP names | Working, **naming quality weak** |
| Project labels onto mesh | Working (14.8% of vertices labeled on the staircase crop) |
| Class ► material/texture step | **Not built** |
| Blender/render stage, ControlNet photoreal pass | **Not built** |
| Whole-house run | **Not built** |

Existing outputs on disk: `prototype/output_faber/` (classified.ply, faber_mesh_L2.ply, materials.json, comparison and pose-check images, report.txt) and `prototype/output_staircase/` (per-view npz/labels/view jpgs for node 213 and others, contact_sheet.jpg, `mesh/`).

## 5. Models

| Model | Role | Status |
|---|---|---|
| SAM 2.1 hiera-small (`facebook/sam2.1-hiera-small`) | Masks from point-prompt grid | In use, good |
| CLIP ViT-B/32 laion2B (`laion/CLIP-ViT-B-32-laion2B-s34B-b79K`, open_clip) | Names each mask vs a text vocabulary | In use, **weakest link**. It names almost everything, so "named rate" is not a quality measure. Stair steps, rug and floor are often mislabeled. |
| Gemma 4 12B vision (LM Studio) | Candidate replacement namer | Planned, not wired |
| Qwen3.5 9B (LM Studio) | Text model | Available, unused |
| SAM 3 | Possible replacement if text prompts supported | Not evaluated |
| ControlNet + SDXL/FLUX (cloud GPU) | Photoreal final pass | Planned |

External tool to compare: Neurones 3D desktop build (paid point cloud classifier; classifies but makes no textures).

## 6. Known limits

- CLIP naming is unreliable; swap it before trusting classes.
- Only 7 of 244 panoramas used, so about 15% of the crop is labeled.
- "person" (scanner operator) is never placed on the mesh.
- Rule-based `classify_and_assign.py` leaves about 34% unclassified.
- No class-to-material step exists. Plan is to default to "keep captured texture".

## 7. Next steps (in order)

1. Replace CLIP with a stronger namer (Gemma 4 12B vision via LM Studio, or SAM 3) and compare against CLIP on the staircase crop.
2. Add more panoramas for coverage.
3. Try Neurones 3D on the E57 and compare classes.
4. Build the class-to-material step on the labeled mesh.
5. Decide the deliverable: rendered image, Blender scene, or USD/GLB export. **Open decision, not yet made.**

## 8. Starting a session on the new account

1. Clone or copy the repo, and copy the untracked data too (E57, tour folder, `prototype/output_*/`, HF model cache) if it lives on another machine.
2. Open Claude Code in the repo root and say: "Read HANDOFF.md and README.md, then start on next step 1."
3. `.claude/settings.local.json` holds only a couple of allow-listed read-only commands and is not needed.
