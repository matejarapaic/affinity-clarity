# Affinity Clarity

A Blender 5.1 addon that turns exported Revit models into fully textured architectural 3D scenes using local AI. The pipeline connects Blender to a local LLM (Gemma 3 4B via vLLM) and a ComfyUI SDXL backend to auto-generate and apply PBR materials to every element in the scene.

---

## Status

**Current version: v11** — All 4 phases are working correctly end-to-end.

| Phase | Status |
|-------|--------|
| Phase 1 — Prepare Scene | ✅ Working |
| Phase 2 — LLM Translation | ✅ Working |
| Phase 3 — Texture Generation | ✅ Working |
| Phase 4 — Material Application + Lighting | ✅ Working |

---

## What it does

### Phase 1 — Prepare Scene
Groups and joins all scene mesh objects by base name, stripping Revit-specific suffixes like `.001` and `[...]`. Stores the resulting element label list in a scene IDProperty (`affinity_element_labels`) for use in Phase 2.

### Phase 2 — LLM Translation
Sends the element labels along with a user-defined aesthetic prompt to a Gemma 3 4B model served via a vLLM OpenAI-compatible endpoint. Returns a JSON map of element labels → SDXL texture generation prompts. Runs in a background thread with a 0.5s modal timer so Blender's UI stays responsive.

### Phase 3 — Texture Generation
Generates 1024×1024 albedo textures for each label via SDXL 1.0 through a ComfyUI backend:
- Submits workflows to `/prompt`
- Polls `/history` until generation is complete
- Downloads finished images from `/view`
- Saves PNGs locally in an `affinity_textures/` folder next to the `.blend` file

Progress is shown live in the panel (e.g. `Generating 3/12 — Floor Slab`).

### Phase 4 — Material Application + Lighting
- Builds a Principled BSDF material for each label, wiring the albedo texture through a Mapping node
- Assigns materials to scene objects matched by name
- Configures Hosek-Wilkie procedural sky lighting based on a mood keyword

**Available mood keywords:** `sunrise` · `morning` · `midday` · `afternoon` · `golden` · `sunset` · `dusk` · `night` · `overcast` · `cloudy` · `studio`

---

## Requirements

- Blender 5.1+
- [vLLM](https://github.com/vllm-project/vllm) serving Gemma 3 4B on an OpenAI-compatible endpoint (default: `http://localhost:8000/v1`)
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) with SDXL 1.0 checkpoint (default: `sd_xl_base_1.0.safetensors`)

---

## Installation

1. Download `Affinity Clarity v11.py`
2. In Blender: **Edit → Preferences → Add-ons → Install**
3. Select the `.py` file and enable **Affinity — Clarity Pipeline**
4. Open the **View3D → Sidebar → Affinity** panel

---

## Usage

1. Import your Revit model (FBX/OBJ export)
2. **Phase 1:** Click **Group & Join Similar Objects** — Blender merges duplicate element meshes and lists all element types found
3. **Phase 2:** Enter your LLM endpoint URL, API key (if any), and an aesthetic prompt (e.g. `"modern minimalist, warm concrete and oak"`). Click **Generate Material Descriptions**
4. **Phase 3:** Enter your ComfyUI URL and SDXL checkpoint filename. Click **Generate Textures** and watch progress in real time
5. **Phase 4:** Enter a lighting mood (e.g. `"golden hour sunset"`). Click **Apply Materials & Lighting**

---

## Key Bug Fixes (Version History)

| Version | Fix |
|---------|-----|
| v6 | Original release — used IDProperty dict for texture paths, caused 63-char `KeyError` on long Revit labels |
| v7 | Fixed IDProperty limit — texture paths now stored as a JSON `StringProperty` (`affinity_texture_paths_json`). Two helpers `_get_texture_paths()` / `_set_texture_paths()` handle serialization transparently |
| v8 | Fixed Blender 5.1 breaking `NISHITA` sky type — switched to `HOSEK_WILKIE`. Mood preset params updated from `air_density`/`dust_density`/`ozone_density` to `turbidity` (1–10) and `ground_albedo` (0–1) |
| v9 | Fixed invisible textures on Revit exports — Revit meshes have no UV maps, so `ShaderNodeTexCoord` UV output returns nothing. Switched Mapping node to **Object coordinates** |
| v10 | Added tiling scale of `8.0` to Mapping node — too large, caused bounding-box stretching on tall walls and large floor slabs |
| v11 | Corrected tiling scale to `(0.5, 0.5, 0.5)` — tiles the texture every ~2 meters regardless of mesh dimensions. **Current version** |

---

## File Structure

```
Affinity Clarity/
├── Affinity Clarity v11.py        # Current production version
├── Affinity Clarity v2–v10.py     # Version history
├── Clarity_Join.py                # Standalone Phase 1 prototype
└── Affinity Clarity Project Summary.pdf
```

---

## Architecture Notes

- All network calls (LLM + ComfyUI) run in **daemon threads** to avoid blocking Blender's main thread
- Modal operators with `event_timer_add` are used to poll thread completion and update the UI
- Texture paths stored as JSON string to work around Blender's hard 63-character IDProperty key limit
- Object-space texture coordinates ensure correct tiling on Revit meshes that have no UV data
- Material names are truncated to 63 chars (`mat_name[:63]`) to respect Blender's data-block name limit
