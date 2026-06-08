"""
Affinity Blender Plugin — Phase 1: Group & Join by Element Type
---------------------------------------------------------------
Scans the scene, strips bracketed IDs from object names to find
the base element type, joins all objects sharing a base name into
a single mesh, then returns the unique label list ready for the
LLM translation layer.

Usage:
  - Install as a Blender add-on (.py → Edit > Preferences > Add-ons > Install)
  - Open the "Affinity" panel in the 3D Viewport sidebar (N key)
  - Click "Group & Join Similar Objects"
  - Inspect the console for the unique label list
"""

bl_info = {
    "name": "Affinity — Group & Join",
    "author": "Affinity AI",
    "version": (0, 1, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > Affinity",
    "description": "Groups and joins objects sharing the same architectural element type, then outputs unique labels for LLM material generation.",
    "category": "Architecture",
}

import bpy
import re
from collections import defaultdict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_base_name(obj_name: str) -> str:
    """
    Strip trailing bracketed IDs from a Revit-exported object name.

    Examples:
        'Basic Wall Generic - 8" [1355]'  →  'Basic Wall Generic - 8"'
        'Assembled Stair Stair [1379]'    →  'Assembled Stair Stair'
        'Floor Concrete [42]'             →  'Floor Concrete'
    """
    # Remove anything inside square brackets at the end, including surrounding whitespace
    base = re.sub(r'\s*\[.*?\]\s*$', '', obj_name).strip()
    return base


def group_objects_by_base_name(objects) -> dict:
    """
    Return a dict mapping base_name → [list of bpy objects].
    Only includes MESH objects; cameras, lights, etc. are skipped.
    """
    groups = defaultdict(list)
    for obj in objects:
        if obj.type == 'MESH':
            base = get_base_name(obj.name)
            groups[base].append(obj)
    return dict(groups)


def join_group(context, base_name: str, members: list) -> bpy.types.Object:
    """
    Join all members into a single mesh named after the base element type.
    Returns the resulting joined object.
    """
    if len(members) == 1:
        # Nothing to join — just rename cleanly
        members[0].name = base_name
        return members[0]

    # Deselect everything first
    bpy.ops.object.select_all(action='DESELECT')

    # Select all members and make the first one active
    for obj in members:
        obj.select_set(True)
    context.view_layer.objects.active = members[0]

    # Join into one mesh
    bpy.ops.object.join()

    # Rename the resulting object to the clean base name
    joined = context.view_layer.objects.active
    joined.name = base_name

    return joined


# ---------------------------------------------------------------------------
# Core operator
# ---------------------------------------------------------------------------

class AFFINITY_OT_GroupAndJoin(bpy.types.Operator):
    """Group objects by element type and join each group into a single mesh"""
    bl_idname = "affinity.group_and_join"
    bl_label = "Group & Join Similar Objects"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene_objects = list(context.scene.objects)
        groups = group_objects_by_base_name(scene_objects)

        if not groups:
            self.report({'WARNING'}, "No mesh objects found in the scene.")
            return {'CANCELLED'}

        joined_labels = []

        for base_name, members in groups.items():
            joined = join_group(context, base_name, members)
            joined_labels.append(base_name)
            self.report(
                {'INFO'},
                f"Joined {len(members)} object(s) → '{base_name}'"
            )

        # Store labels on the scene for the next pipeline stage (LLM call)
        context.scene["affinity_element_labels"] = joined_labels

        # Print to console for inspection
        print("\n=== Affinity: Unique Element Labels (ready for LLM) ===")
        for label in sorted(joined_labels):
            print(f"  • {label}")
        print(f"\nTotal unique types: {len(joined_labels)}")

        self.report(
            {'INFO'},
            f"Done. {len(joined_labels)} unique element type(s) stored. Check console for full list."
        )
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

class AFFINITY_PT_MainPanel(bpy.types.Panel):
    """Affinity sidebar panel"""
    bl_label = "Affinity AI"
    bl_idname = "AFFINITY_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Affinity'

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        # --- Step 1 ---
        box = layout.box()
        box.label(text="Step 1 — Prepare Scene", icon='OUTLINER')
        box.operator("affinity.group_and_join", icon='AUTOMERGE_ON')

        # Show stored labels if they exist
        labels = scene.get("affinity_element_labels", [])
        if labels:
            box.label(text=f"{len(labels)} element type(s) found:", icon='CHECKMARK')
            col = box.column(align=True)
            for label in sorted(labels):
                col.label(text=f"  {label}", icon='DOT')

        # --- Step 2 placeholder ---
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
