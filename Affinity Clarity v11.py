"""
Affinity Blender Plugin — Phase 1 + Phase 2 + Phase 3 + Phase 4 (v0.11)
Phase 1: Group & Join by Element Type
Phase 2: LLM Translation via Gemma 3 4B (vLLM)
Phase 3: Texture Generation via SDXL 1.0 + ComfyUI
Phase 4: Material Application + HDRI Lighting
"""

bl_info = {
    "name": "Affinity — Clarity Pipeline",
    "author": "Affinity AI",
    "version": (0, 11, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > Affinity",
    "description": "Revit → grouped meshes → LLM material descriptions → SDXL textures → materials.",
    "category": "Architecture",
}

import bpy
import bmesh
import re
import json
import os
import random
import threading
import urllib.request
import urllib.error
from collections import defaultdict


# ---------------------------------------------------------------------------
# Phase 1 — Group & Join
# ---------------------------------------------------------------------------

def get_base_name(obj_name: str) -> str:
    name = obj_name.strip()
    name = re.sub(r'\.\d{3,}$', '', name).strip()
    name = re.sub(r'\s*\[.*?\]\s*$', '', name).strip()
    return name


def group_objects_by_base_name(objects) -> dict:
    groups = defaultdict(list)
    for obj in objects:
        if obj.type == 'MESH':
            groups[get_base_name(obj.name)].append(obj)
    return dict(groups)


def join_via_bmesh(context, base_name: str, members: list) -> bpy.types.Object:
    if len(members) == 1:
        members[0].name = base_name
        return members[0]

    depsgraph = context.evaluated_depsgraph_get()
    combined_bm = bmesh.new()

    for obj in members:
        obj_eval = obj.evaluated_get(depsgraph)
        mesh_eval = obj_eval.to_mesh()

        temp_bm = bmesh.new()
        temp_bm.from_mesh(mesh_eval)
        bmesh.ops.transform(temp_bm, matrix=obj.matrix_world, verts=temp_bm.verts)

        tmp_mesh = bpy.data.meshes.new("_affinity_tmp")
        temp_bm.to_mesh(tmp_mesh)
        temp_bm.free()
        obj_eval.to_mesh_clear()

        combined_bm.from_mesh(tmp_mesh)
        bpy.data.meshes.remove(tmp_mesh)

    new_mesh = bpy.data.meshes.new(name=base_name)
    combined_bm.to_mesh(new_mesh)
    combined_bm.free()
    new_mesh.update()

    new_obj = bpy.data.objects.new(name=base_name, object_data=new_mesh)
    context.collection.objects.link(new_obj)

    for obj in members:
        bpy.data.objects.remove(obj, do_unlink=True)

    return new_obj


class AFFINITY_OT_GroupAndJoin(bpy.types.Operator):
    bl_idname = "affinity.group_and_join"
    bl_label = "Group & Join Similar Objects"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        groups = group_objects_by_base_name(list(context.scene.objects))

        if not groups:
            self.report({'WARNING'}, "No mesh objects found in the scene.")
            return {'CANCELLED'}

        joined_labels = []
        failed = 0

        for base_name, members in groups.items():
            try:
                join_via_bmesh(context, base_name, members)
                joined_labels.append(base_name)
            except Exception as e:
                print(f"AFFINITY FAILED '{base_name}': {e}")
                failed += 1
                joined_labels.append(base_name)

        context.scene["affinity_element_labels"] = sorted(joined_labels)
        context.scene.affinity_llm_status = "idle"
        context.scene.affinity_material_json = ""
        context.scene.affinity_texture_status = "idle"
        context.scene.affinity_texture_paths_json = "{}"
        context.scene.affinity_material_status = "idle"

        print("\n=== Affinity: Element Labels ===")
        for label in sorted(joined_labels):
            print(f"  • {label}")
        print(f"Total: {len(joined_labels)}  |  Failed: {failed}")

        self.report({'INFO'}, f"Done — {len(joined_labels)} type(s) merged, {failed} failed.")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Phase 2 — LLM Translation (Gemma 3 4B)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a material description specialist for architectural visualization. "
    "Given a list of architectural element labels and an aesthetic style prompt, "
    "return a JSON object mapping each label to a concise SDXL texture generation prompt. "
    "Each description must suit seamless, tileable PBR texture generation. "
    "Include: material type, surface finish, color/tone, lighting quality, surface detail. "
    "Every description must end with the phrase: seamless tileable texture. "
    "Return ONLY valid JSON — no markdown fences, no commentary, no extra keys."
)

SDXL_NEGATIVE = (
    "blurry, low quality, watermark, text, letters, numbers, logo, signature, "
    "distorted, artifacts, seams, visible borders, frame, ugly, dark"
)


def _build_user_message(labels: list, aesthetic_prompt: str) -> str:
    label_lines = "\n".join(f"- {l}" for l in labels)
    return (
        f'Aesthetic style: "{aesthetic_prompt}"\n\n'
        f"Element labels:\n{label_lines}\n\n"
        'Return a JSON object with this shape: {"label": "sdxl texture prompt", ...}'
    )


def _strip_markdown_fences(text: str) -> str:
    text = re.sub(r'^```[a-z]*\s*', '', text.strip())
    text = re.sub(r'\s*```$', '', text)
    return text.strip()


def _call_llm(url: str, api_key: str, labels: list, aesthetic_prompt: str) -> dict:
    payload = {
        "model": "gemma3:4b",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_message(labels, aesthetic_prompt)},
        ],
        "temperature": 0.3,
        "max_tokens": 4096,
    }

    base = url.rstrip('/')
    if not base.endswith('/chat/completions'):
        if not base.endswith('/v1'):
            base += '/v1'
        base += '/chat/completions'

    data = json.dumps(payload).encode('utf-8')
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(base, data=data, headers=headers, method='POST')
    with urllib.request.urlopen(req, timeout=180) as response:
        resp_data = json.loads(response.read().decode('utf-8'))

    content = resp_data['choices'][0]['message']['content']
    content = _strip_markdown_fences(content)
    return json.loads(content)


class AFFINITY_OT_GenerateDescriptions(bpy.types.Operator):
    """Send element labels to Gemma 3 4B and receive SDXL material prompts."""
    bl_idname = "affinity.generate_descriptions"
    bl_label = "Generate Material Descriptions"

    _timer = None
    _thread = None
    _result = None
    _error = None
    _done = False

    def modal(self, context, event):
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}

        if not self._done:
            context.area.tag_redraw()
            return {'PASS_THROUGH'}

        self.cancel(context)

        if self._error:
            context.scene.affinity_llm_status = f"Error: {self._error}"
            self.report({'ERROR'}, self._error)
            return {'CANCELLED'}

        context.scene.affinity_material_json = json.dumps(self._result, indent=2)
        count = len(self._result)
        context.scene.affinity_llm_status = f"Done — {count} descriptions generated"
        self.report({'INFO'}, f"Affinity: {count} material descriptions ready")
        context.area.tag_redraw()
        return {'FINISHED'}

    def invoke(self, context, event):
        labels = list(context.scene.get("affinity_element_labels", []))
        if not labels:
            self.report({'ERROR'}, "Run Phase 1 (Group & Join) first.")
            return {'CANCELLED'}

        prompt = context.scene.affinity_aesthetic_prompt.strip()
        if not prompt:
            self.report({'ERROR'}, "Enter an aesthetic prompt before generating.")
            return {'CANCELLED'}

        url = context.scene.affinity_endpoint_url.strip()
        if not url:
            self.report({'ERROR'}, "Enter the LLM endpoint URL.")
            return {'CANCELLED'}

        api_key = context.scene.affinity_api_key.strip()
        context.scene.affinity_llm_status = "Running… (this may take 30–60 s)"
        context.scene.affinity_material_json = ""
        self._done = False
        self._result = None
        self._error = None

        self._thread = threading.Thread(
            target=self._worker,
            args=(url, api_key, labels, prompt),
            daemon=True,
        )
        self._thread.start()

        wm = context.window_manager
        self._timer = wm.event_timer_add(0.5, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        context.window_manager.event_timer_remove(self._timer)

    def _worker(self, url, api_key, labels, aesthetic_prompt):
        try:
            self._result = _call_llm(url, api_key, labels, aesthetic_prompt)
        except Exception as exc:
            self._error = str(exc)
        finally:
            self._done = True


class AFFINITY_OT_CopyMaterialJSON(bpy.types.Operator):
    """Copy the generated material JSON to the clipboard."""
    bl_idname = "affinity.copy_material_json"
    bl_label = "Copy JSON"

    def execute(self, context):
        data = context.scene.affinity_material_json
        if not data:
            self.report({'WARNING'}, "No material JSON to copy.")
            return {'CANCELLED'}
        context.window_manager.clipboard = data
        self.report({'INFO'}, "Material JSON copied to clipboard.")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Phase 3 — Texture Generation (SDXL via ComfyUI)
# ---------------------------------------------------------------------------

def _label_to_slug(label: str) -> str:
    slug = re.sub(r'[^\w]', '_', label).strip('_').lower()
    return slug[:60]


def _get_texture_dir() -> str:
    blend_path = bpy.data.filepath
    if blend_path:
        base = os.path.dirname(bpy.path.abspath(blend_path))
    else:
        import tempfile
        base = tempfile.gettempdir()
    path = os.path.join(base, "affinity_textures")
    os.makedirs(path, exist_ok=True)
    return path


def _build_sdxl_workflow(positive: str, label_slug: str, checkpoint: str, seed: int) -> dict:
    filename_prefix = f"affinity/{label_slug}_albedo"
    return {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": positive, "clip": ["1", 1]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": SDXL_NEGATIVE, "clip": ["1", 1]},
        },
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 1024, "height": 1024, "batch_size": 1},
        },
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
                "seed": seed,
                "steps": 25,
                "cfg": 7.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
            },
        },
        "6": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["5", 0], "vae": ["1", 2]},
        },
        "7": {
            "class_type": "SaveImage",
            "inputs": {"images": ["6", 0], "filename_prefix": filename_prefix},
        },
    }


def _submit_workflow(comfyui_url: str, workflow: dict) -> str:
    """POST workflow to ComfyUI /prompt, return prompt_id."""
    url = comfyui_url.rstrip('/') + "/prompt"
    payload = json.dumps({"prompt": workflow}).encode('utf-8')
    req = urllib.request.Request(url, data=payload,
                                 headers={"Content-Type": "application/json"},
                                 method='POST')
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    return data["prompt_id"]


def _poll_history(comfyui_url: str, prompt_id: str, timeout: int = 300) -> dict:
    """Poll /history until the prompt is complete, return output dict."""
    url = comfyui_url.rstrip('/') + f"/history/{prompt_id}"
    deadline = __import__('time').time() + timeout
    while __import__('time').time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            if prompt_id in data:
                return data[prompt_id]["outputs"]
        except Exception:
            pass
        __import__('time').sleep(2)
    raise TimeoutError(f"ComfyUI did not finish prompt {prompt_id} within {timeout}s")


def _download_image(comfyui_url: str, filename: str, subfolder: str, save_path: str):
    """Download a generated image from ComfyUI /view and save locally."""
    params = f"filename={urllib.request.quote(filename)}&subfolder={urllib.request.quote(subfolder)}&type=output"
    url = comfyui_url.rstrip('/') + f"/view?{params}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        image_bytes = resp.read()
    with open(save_path, 'wb') as f:
        f.write(image_bytes)


def _generate_one_texture(comfyui_url: str, checkpoint: str,
                           label: str, description: str, texture_dir: str) -> str:
    """Generate albedo texture for one label. Returns local file path."""
    slug = _label_to_slug(label)
    seed = random.randint(0, 2**32 - 1)
    workflow = _build_sdxl_workflow(description, slug, checkpoint, seed)

    prompt_id = _submit_workflow(comfyui_url, workflow)
    outputs = _poll_history(comfyui_url, prompt_id)

    image_info = outputs["7"]["images"][0]
    save_path = os.path.join(texture_dir, f"{slug}_albedo.png")
    _download_image(comfyui_url, image_info["filename"], image_info["subfolder"], save_path)
    return save_path


def _get_texture_paths(scene) -> dict:
    """Read texture paths stored as JSON string — avoids IDProperty 63-char key limit."""
    raw = scene.affinity_texture_paths_json
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def _set_texture_paths(scene, paths: dict):
    """Write texture paths as JSON string — avoids IDProperty 63-char key limit."""
    scene.affinity_texture_paths_json = json.dumps(paths)


class AFFINITY_OT_GenerateTextures(bpy.types.Operator):
    """Generate SDXL albedo textures for all element labels via ComfyUI."""
    bl_idname = "affinity.generate_textures"
    bl_label = "Generate Textures"

    _timer = None
    _thread = None
    _done = False
    _error = None
    _progress_label = ""
    _progress_index = 0
    _progress_total = 0
    _texture_paths = {}

    def modal(self, context, event):
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}

        if self._progress_total > 0:
            context.scene.affinity_texture_status = (
                f"Generating {self._progress_index}/{self._progress_total} "
                f"— {self._progress_label}"
            )
        context.area.tag_redraw()

        if not self._done:
            return {'PASS_THROUGH'}

        self.cancel(context)

        if self._error:
            context.scene.affinity_texture_status = f"Error: {self._error}"
            self.report({'ERROR'}, self._error)
            return {'CANCELLED'}

        _set_texture_paths(context.scene, self._texture_paths)
        count = len(self._texture_paths)
        context.scene.affinity_texture_status = f"Done — {count} textures saved"
        self.report({'INFO'}, f"Affinity: {count} textures generated")
        context.area.tag_redraw()
        return {'FINISHED'}

    def invoke(self, context, event):
        material_json = context.scene.affinity_material_json.strip()
        if not material_json:
            self.report({'ERROR'}, "Run Phase 2 (Generate Material Descriptions) first.")
            return {'CANCELLED'}

        comfyui_url = context.scene.affinity_comfyui_url.strip()
        if not comfyui_url:
            self.report({'ERROR'}, "Enter the ComfyUI URL.")
            return {'CANCELLED'}

        checkpoint = context.scene.affinity_sdxl_checkpoint.strip()
        if not checkpoint:
            self.report({'ERROR'}, "Enter the SDXL checkpoint filename.")
            return {'CANCELLED'}

        try:
            material_map = json.loads(material_json)
        except json.JSONDecodeError as e:
            self.report({'ERROR'}, f"Invalid material JSON: {e}")
            return {'CANCELLED'}

        context.scene.affinity_texture_status = "Starting…"
        _set_texture_paths(context.scene, {})
        self._done = False
        self._error = None
        self._progress_label = ""
        self._progress_index = 0
        self._progress_total = len(material_map)
        self._texture_paths = {}

        self._thread = threading.Thread(
            target=self._worker,
            args=(comfyui_url, checkpoint, material_map),
            daemon=True,
        )
        self._thread.start()

        wm = context.window_manager
        self._timer = wm.event_timer_add(1.0, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        context.window_manager.event_timer_remove(self._timer)

    def _worker(self, comfyui_url: str, checkpoint: str, material_map: dict):
        texture_dir = _get_texture_dir()
        try:
            for i, (label, description) in enumerate(material_map.items(), start=1):
                self._progress_index = i
                self._progress_label = label
                path = _generate_one_texture(comfyui_url, checkpoint, label, description, texture_dir)
                self._texture_paths[label] = path
                print(f"AFFINITY texture saved: {path}")
        except Exception as exc:
            self._error = str(exc)
        finally:
            self._done = True


# ---------------------------------------------------------------------------
# Phase 4 — Material Application + HDRI Lighting
# ---------------------------------------------------------------------------

# Hosek-Wilkie sky parameters:
#   sun_elevation: radians from horizon (0 = horizon, pi/2 = zenith)
#   sun_rotation:  rotation around Z axis in radians
#   turbidity:     1.0 (crystal clear) – 10.0 (very hazy)
#   ground_albedo: 0.0 (dark ground) – 1.0 (bright ground)
_MOOD_PRESETS = {
    "sunrise":   {"sun_elevation": 0.10, "sun_rotation":  1.20, "turbidity": 4.0, "ground_albedo": 0.3},
    "morning":   {"sun_elevation": 0.26, "sun_rotation":  1.57, "turbidity": 3.0, "ground_albedo": 0.3},
    "midday":    {"sun_elevation": 1.22, "sun_rotation":  0.00, "turbidity": 2.0, "ground_albedo": 0.3},
    "noon":      {"sun_elevation": 1.22, "sun_rotation":  0.00, "turbidity": 2.0, "ground_albedo": 0.3},
    "afternoon": {"sun_elevation": 0.52, "sun_rotation":  0.52, "turbidity": 2.5, "ground_albedo": 0.3},
    "golden":    {"sun_elevation": 0.14, "sun_rotation":  0.80, "turbidity": 5.0, "ground_albedo": 0.3},
    "sunset":    {"sun_elevation": 0.07, "sun_rotation": -1.57, "turbidity": 6.0, "ground_albedo": 0.2},
    "dusk":      {"sun_elevation": 0.03, "sun_rotation": -1.57, "turbidity": 5.0, "ground_albedo": 0.2},
    "night":     {"sun_elevation":-0.10, "sun_rotation":  0.00, "turbidity": 2.0, "ground_albedo": 0.1},
    "overcast":  {"sun_elevation": 0.52, "sun_rotation":  0.00, "turbidity": 9.0, "ground_albedo": 0.4},
    "cloudy":    {"sun_elevation": 0.52, "sun_rotation":  0.00, "turbidity": 9.0, "ground_albedo": 0.4},
    "natural":   {"sun_elevation": 0.70, "sun_rotation":  0.30, "turbidity": 3.0, "ground_albedo": 0.3},
    "studio":    None,
}

_DEFAULT_MOOD = "natural"


def _resolve_mood(mood_text: str) -> tuple:
    """Return (keyword, preset_dict | None) by matching against mood text."""
    text = mood_text.lower()
    for keyword, preset in _MOOD_PRESETS.items():
        if keyword in text:
            return keyword, preset
    return _DEFAULT_MOOD, _MOOD_PRESETS[_DEFAULT_MOOD]


def _apply_sky_lighting(mood_text: str) -> str:
    """Configure world sky based on mood prompt. Returns the matched keyword."""
    keyword, preset = _resolve_mood(mood_text)

    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("Affinity World")
        bpy.context.scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    out.location = (400, 0)
    bg = nodes.new("ShaderNodeBackground")
    bg.location = (200, 0)
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    if preset is None:
        # Studio: flat neutral grey
        bg.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        bg.inputs["Strength"].default_value = 1.0
    else:
        sky = nodes.new("ShaderNodeTexSky")
        sky.location = (0, 0)
        sky.sky_type = 'HOSEK_WILKIE'
        sky.sun_elevation = preset["sun_elevation"]
        sky.sun_rotation = preset["sun_rotation"]
        sky.turbidity = preset["turbidity"]
        sky.ground_albedo = preset["ground_albedo"]
        links.new(sky.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 1.0

    return keyword


def _build_pbr_material(label: str, albedo_path: str) -> bpy.types.Material:
    """Create (or replace) a Principled BSDF material with the albedo texture."""
    mat_name = f"affinity_{label}"[:63]

    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (300, 0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    img_node = nodes.new("ShaderNodeTexImage")
    img_node.location = (-100, 200)

    img = bpy.data.images.get(os.path.basename(albedo_path))
    if img is None:
        img = bpy.data.images.load(albedo_path)
    else:
        img.reload()
    img_node.image = img
    links.new(img_node.outputs["Color"], bsdf.inputs["Base Color"])

    coord = nodes.new("ShaderNodeTexCoord")
    coord.location = (-500, 200)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-300, 200)
    # Object coordinates tile at a consistent physical size on every face,
    # avoiding bounding-box stretching on tall walls or large floor slabs.
    # Scale 0.5 repeats the texture every ~2 m for continuous tiling.
    mapping.inputs["Scale"].default_value = (0.5, 0.5, 0.5)
    links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], img_node.inputs["Vector"])

    return mat


def _assign_material_to_object(label: str, mat: bpy.types.Material) -> bool:
    """Find the scene object named label and assign mat. Returns True if found."""
    obj = bpy.data.objects.get(label)
    if obj is None or obj.type != 'MESH':
        return False
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)
    return True


class AFFINITY_OT_ApplyMaterials(bpy.types.Operator):
    """Apply generated textures to scene objects and configure sky lighting."""
    bl_idname = "affinity.apply_materials"
    bl_label = "Apply Materials & Lighting"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        texture_paths = _get_texture_paths(context.scene)
        if not texture_paths:
            self.report({'ERROR'}, "Run Phase 3 (Generate Textures) first.")
            return {'CANCELLED'}

        mood_text = context.scene.affinity_mood_prompt.strip()
        if not mood_text:
            self.report({'ERROR'}, "Enter a lighting mood before applying.")
            return {'CANCELLED'}

        matched_keyword = _apply_sky_lighting(mood_text)

        applied = 0
        skipped = []
        for label, path in texture_paths.items():
            if not os.path.isfile(path):
                skipped.append(label)
                continue
            mat = _build_pbr_material(label, path)
            found = _assign_material_to_object(label, mat)
            if found:
                applied += 1
            else:
                skipped.append(label)
                print(f"AFFINITY Phase 4: no object found for label '{label}'")

        skip_msg = f", {len(skipped)} skipped" if skipped else ""
        status = f"Done — {applied} materials applied, mood: {matched_keyword}{skip_msg}"
        context.scene.affinity_material_status = status
        self.report({'INFO'}, f"Affinity: {status}")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

class AFFINITY_PT_MainPanel(bpy.types.Panel):
    bl_label = "Affinity AI"
    bl_idname = "AFFINITY_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Affinity'

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        # --- Phase 1 ---
        box1 = layout.box()
        box1.label(text="Phase 1 — Prepare Scene", icon='OUTLINER')
        box1.operator("affinity.group_and_join", icon='AUTOMERGE_ON')

        labels = list(scene.get("affinity_element_labels", []))
        if labels:
            box1.label(text=f"{len(labels)} element type(s) found", icon='CHECKMARK')
            col = box1.column(align=True)
            for label in labels:
                col.label(text=f"  {label}", icon='DOT')

        layout.separator()

        # --- Phase 2 ---
        box2 = layout.box()
        box2.label(text="Phase 2 — LLM Translation", icon='MATERIAL')
        box2.label(text="Endpoint URL:")
        box2.prop(scene, "affinity_endpoint_url", text="")
        box2.label(text="API Key (leave blank if no auth):")
        box2.prop(scene, "affinity_api_key", text="")
        box2.separator()
        box2.label(text="Aesthetic prompt:")
        box2.prop(scene, "affinity_aesthetic_prompt", text="")
        box2.separator()

        llm_status = scene.affinity_llm_status
        llm_running = llm_status.startswith("Running")
        if llm_running:
            box2.label(text=llm_status, icon='TIME')
        elif llm_status.startswith("Done"):
            box2.label(text=llm_status, icon='CHECKMARK')
        elif llm_status.startswith("Error"):
            box2.label(text=llm_status, icon='ERROR')
        else:
            box2.label(text="Ready", icon='BLANK1')

        row = box2.row()
        row.enabled = bool(labels) and not llm_running
        row.operator("affinity.generate_descriptions", icon='PLAY')

        if scene.affinity_material_json:
            box2.operator("affinity.copy_material_json", icon='COPYDOWN')

        layout.separator()

        # --- Phase 3 ---
        box3 = layout.box()
        box3.label(text="Phase 3 — Texture Generation", icon='IMAGE_DATA')
        box3.label(text="ComfyUI URL:")
        box3.prop(scene, "affinity_comfyui_url", text="")
        box3.label(text="SDXL checkpoint filename:")
        box3.prop(scene, "affinity_sdxl_checkpoint", text="")
        box3.separator()

        tex_status = scene.affinity_texture_status
        tex_running = tex_status.startswith("Generating") or tex_status.startswith("Starting")
        if tex_running:
            box3.label(text=tex_status, icon='TIME')
        elif tex_status.startswith("Done"):
            box3.label(text=tex_status, icon='CHECKMARK')
        elif tex_status.startswith("Error"):
            box3.label(text=tex_status, icon='ERROR')
        else:
            box3.label(text="Ready", icon='BLANK1')

        row = box3.row()
        row.enabled = bool(scene.affinity_material_json) and not tex_running
        row.operator("affinity.generate_textures", icon='PLAY')

        texture_paths = _get_texture_paths(scene)
        if texture_paths:
            box3.separator()
            box3.label(text=f"{len(texture_paths)} textures saved:", icon='CHECKMARK')
            col = box3.column(align=True)
            for label in list(texture_paths.keys())[:10]:
                col.label(text=f"  {label}", icon='IMAGE')
            if len(texture_paths) > 10:
                col.label(text=f"  … and {len(texture_paths) - 10} more")

        layout.separator()

        # --- Phase 4 ---
        box4 = layout.box()
        box4.label(text="Phase 4 — Material Application", icon='MATERIAL_DATA')
        box4.label(text="Lighting mood:")
        box4.prop(scene, "affinity_mood_prompt", text="")
        box4.label(text="Keywords: sunrise · morning · midday · afternoon", icon='INFO')
        box4.label(text="           golden · sunset · dusk · night · overcast · studio")
        box4.separator()

        mat_status = scene.affinity_material_status
        if mat_status.startswith("Done"):
            box4.label(text=mat_status, icon='CHECKMARK')
        elif mat_status.startswith("Error"):
            box4.label(text=mat_status, icon='ERROR')
        else:
            box4.label(text="Ready", icon='BLANK1')

        row = box4.row()
        row.enabled = bool(texture_paths)
        row.operator("affinity.apply_materials", icon='PLAY')


# ---------------------------------------------------------------------------
# Scene properties
# ---------------------------------------------------------------------------

def register_properties():
    bpy.types.Scene.affinity_aesthetic_prompt = bpy.props.StringProperty(
        name="Aesthetic Prompt",
        default="",
    )
    bpy.types.Scene.affinity_endpoint_url = bpy.props.StringProperty(
        name="LLM Endpoint URL",
        default="http://localhost:8000/v1",
    )
    bpy.types.Scene.affinity_api_key = bpy.props.StringProperty(
        name="API Key",
        default="",
        subtype='PASSWORD',
    )
    bpy.types.Scene.affinity_llm_status = bpy.props.StringProperty(
        name="LLM Status",
        default="idle",
    )
    bpy.types.Scene.affinity_material_json = bpy.props.StringProperty(
        name="Material JSON",
        default="",
    )
    bpy.types.Scene.affinity_comfyui_url = bpy.props.StringProperty(
        name="ComfyUI URL",
        default="http://localhost:8188",
    )
    bpy.types.Scene.affinity_sdxl_checkpoint = bpy.props.StringProperty(
        name="SDXL Checkpoint",
        description="Filename inside ComfyUI/models/checkpoints/ (e.g. sd_xl_base_1.0.safetensors)",
        default="sd_xl_base_1.0.safetensors",
    )
    bpy.types.Scene.affinity_texture_status = bpy.props.StringProperty(
        name="Texture Status",
        default="idle",
    )
    bpy.types.Scene.affinity_texture_paths_json = bpy.props.StringProperty(
        name="Texture Paths JSON",
        default="{}",
    )
    bpy.types.Scene.affinity_mood_prompt = bpy.props.StringProperty(
        name="Lighting Mood",
        description="Describe the lighting mood (e.g. 'warm morning light', 'overcast studio', 'golden hour sunset')",
        default="",
    )
    bpy.types.Scene.affinity_material_status = bpy.props.StringProperty(
        name="Material Status",
        default="idle",
    )


def unregister_properties():
    del bpy.types.Scene.affinity_aesthetic_prompt
    del bpy.types.Scene.affinity_endpoint_url
    del bpy.types.Scene.affinity_api_key
    del bpy.types.Scene.affinity_llm_status
    del bpy.types.Scene.affinity_material_json
    del bpy.types.Scene.affinity_comfyui_url
    del bpy.types.Scene.affinity_sdxl_checkpoint
    del bpy.types.Scene.affinity_texture_status
    del bpy.types.Scene.affinity_texture_paths_json
    del bpy.types.Scene.affinity_mood_prompt
    del bpy.types.Scene.affinity_material_status


# ---------------------------------------------------------------------------
# Register
# ---------------------------------------------------------------------------

CLASSES = [
    AFFINITY_OT_GroupAndJoin,
    AFFINITY_OT_GenerateDescriptions,
    AFFINITY_OT_CopyMaterialJSON,
    AFFINITY_OT_GenerateTextures,
    AFFINITY_OT_ApplyMaterials,
    AFFINITY_PT_MainPanel,
]


def register():
    register_properties()
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    unregister_properties()


if __name__ == "__main__":
    register()
