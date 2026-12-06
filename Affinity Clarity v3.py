"""
Affinity Blender Plugin — Phase 1: Group & Join by Element Type (v0.3)
"""

bl_info = {
    "name": "Affinity — Group & Join",
    "author": "Affinity AI",
    "version": (0, 3, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > Affinity",
    "description": "Groups and joins objects sharing the same architectural element type.",
    "category": "Architecture",
}

import bpy
import bmesh
import re
from collections import defaultdict


def get_base_name(obj_name: str) -> str:
    name = obj_name.strip()
    name = re.sub(r'\.\d{3,}$', '', name).strip()   # strip Blender duplicate suffixes (.001)
    name = re.sub(r'\s*\[.*?\]\s*$', '', name).strip()  # strip Revit bracket IDs [1418295]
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

        # Read evaluated mesh into a temp bmesh and apply world transform
        temp_bm = bmesh.new()
        temp_bm.from_mesh(mesh_eval)
        bmesh.ops.transform(temp_bm, matrix=obj.matrix_world, verts=temp_bm.verts)

        # Write transformed geometry to an intermediate mesh, then read into combined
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

        print("\n=== Affinity: Element Labels ===")
        for label in sorted(joined_labels):
            print(f"  • {label}")
        print(f"Total: {len(joined_labels)}  |  Failed: {failed}")

        self.report({'INFO'}, f"Done — {len(joined_labels)} type(s) merged, {failed} failed.")
        return {'FINISHED'}


class AFFINITY_PT_MainPanel(bpy.types.Panel):
    bl_label = "Affinity AI"
    bl_idname = "AFFINITY_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Affinity'

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        box = layout.box()
        box.label(text="Step 1 — Prepare Scene", icon='OUTLINER')
        box.operator("affinity.group_and_join", icon='AUTOMERGE_ON')

        labels = scene.get("affinity_element_labels", [])
        if labels:
            box.label(text=f"{len(labels)} element type(s) found:", icon='CHECKMARK')
            col = box.column(align=True)
            for label in labels:
                col.label(text=f"  {label}", icon='DOT')

        box2 = layout.box()
        box2.label(text="Step 2 — Generate Materials", icon='MATERIAL')
        box2.label(text="(Coming soon)", icon='TEMP')


CLASSES = [AFFINITY_OT_GroupAndJoin, AFFINITY_PT_MainPanel]


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
