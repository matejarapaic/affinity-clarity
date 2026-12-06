"""
Affinity Blender Plugin — Phase 1: Group & Join by Element Type (v0.2)
----------------------------------------------------------------------
Fixed: Uses direct mesh data merging via bmesh instead of bpy.ops.object.join()
to avoid context/operator issues. Joins all objects sharing a base name into a
single mesh, then stores the unique label list for the LLM layer.
"""

bl_info = {
    "name": "Affinity — Group & Join",
    "author": "Affinity AI",
    "version": (0, 2, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > Affinity",
    "description": "Groups and joins objects sharing the same architectural element type.",
    "category": "Architecture",
}

import bpy
import bmesh
import re
from collections import defaultdict
from mathutils import Matrix


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_base_name(obj_name: str) -> str:
    """
    Strip trailing bracketed IDs from a Revit-exported object name.
    'Basic Wall Generic - 8" [1355]' → 'Basic Wall Generic - 8"'
    """
    return re.sub(r'\s*\[.*?\]\s*$', '', obj_name).strip()


def group_objects_by_base_name(objects) -> dict:
    """Return dict: base_name → [list of mesh bpy objects]"""
    groups = defaultdict(list)
    for obj in objects:
        if obj.type == 'MESH':
            groups[get_base_name(obj.name)].append(obj)
    return dict(groups)


def join_via_bmesh(context, base_name: str, members: list) -> bpy.types.Object:
    """
    Merge all member meshes into a single new mesh object using bmesh.
    This avoids all bpy.ops context issues.
    Returns the new combined object.
    """
    if len(members) == 1:
        members[0].name = base_name
        return members[0]

    # Create a fresh bmesh to accumulate all geometry
    combined_bm = bmesh.new()

    for obj in members:
        # Evaluate the object with modifiers applied
        depsgraph = context.evaluated_depsgraph_get()
        obj_eval = obj.evaluated_get(depsgraph)
        mesh_eval = obj_eval.to_mesh()

        # Temporary bmesh to read this object's geometry
        temp_bm = bmesh.new()
        temp_bm.from_mesh(mesh_eval)

        # Transform vertices into world space before merging
        world_matrix = obj.matrix_world
        bmesh.ops.transform(
            temp_bm,
            matrix=world_matrix,
            verts=temp_bm.verts
        )

        # Append into combined mesh
        temp_bm.to_mesh(obj_eval.to_mesh())  # flush edits back temporarily
        combined_bm.from_mesh(mesh_eval)

        temp_bm.free()
        obj_eval.to_mesh_clear()

    # Create a new mesh datablock and write combined geometry into it
    new_mesh = bpy.data.meshes.new(name=base_name)
    combined_bm.to_mesh(new_mesh)
    combined_bm.free()
    new_mesh.update()

    # Create a new object holding the combined mesh, placed at world origin
    new_obj = bpy.data.objects.new(name=base_name, object_data=new_mesh)
    context.collection.objects.link(new_obj)

    # Remove original member objects
    for obj in members:
        bpy.data.objects.remove(obj, do_unlink=True)

    return new_obj


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------

class AFFINITY_OT_GroupAndJoin(bpy.types.Operator):
    """Group objects by element type and join each group into a single mesh"""
    bl_idname = "affinity.group_and_join"
    bl_label = "Group & Join Similar Objects"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        # Must be in Object Mode
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        scene_objects = list(context.scene.objects)
        groups = group_objects_by_base_name(scene_objects)

        if not groups:
            self.report({'WARNING'}, "No mesh objects found in the scene.")
            return {'CANCELLED'}

        joined_labels = []
        joined_count = 0
        skipped_count = 0

        for base_name, members in groups.items():
            try:
                join_via_bmesh(context, base_name, members)
                joined_labels.append(base_name)
                joined_count += len(members)
            except Exception as e:
                self.report({'WARNING'}, f"Could not join '{base_name}': {e}")
                skipped_count += 1
                # Still record the label even if join failed
                joined_labels.append(base_name)

        # Store labels for Phase 2 (LLM call)
        context.scene["affinity_element_labels"] = sorted(joined_labels)

        # Console output
        print("\n=== Affinity: Unique Element Labels (ready for LLM) ===")
        for label in sorted(joined_labels):
            print(f"  • {label}")
        print(f"\nTotal unique types: {len(joined_labels)}")
        if skipped_count:
            print(f"  ⚠ {skipped_count} group(s) could not be joined (see warnings)")

        self.report(
            {'INFO'},
            f"Done — {len(joined_labels)} unique type(s), {joined_count} objects merged."
        )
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

        # Step 1
        box = layout.box()
        box.label(text="Step 1 — Prepare Scene", icon='OUTLINER')
        box.operator("affinity.group_and_join", icon='AUTOMERGE_ON')

        labels = scene.get("affinity_element_labels", [])
        if labels:
            box.label(text=f"{len(labels)} element type(s) found:", icon='CHECKMARK')
            col = box.column(align=True)
            for label in labels:
                col.label(text=f"  {label}", icon='DOT')

        # Step 2 placeholder
        box2 = layout.box()
        box2.label(text="Step 2 — Generate Materials", icon='MATERIAL')
        box2.label(text="(Coming soon)", icon='TEMP')


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

CLASSES = [
    AFFINITY_OT_GroupAndJoin,
    AFFINITY_PT_MainPanel,
]


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
