"""Headless triangle renderer (moderngl / Apple GPU) for the pano-derived perspective views.

Gives a real depth buffer (surfaces occlude, unlike splatted vertices), so label projection can tell
which mesh vertices a camera truly sees, and lets us render the mesh from exactly the camera a photo
view was cut with, to compare against it.

Camera = pano position `pos` (world minus lod origin) + local->world rotation R + view yaw/pitch/fov,
using the same axes as staircase_test.view_rays (local frame: forward/right/up from yaw/pitch).
"""
import math

import moderngl
import numpy as np

VERT = """
#version 330
uniform vec3 pos; uniform vec3 rw; uniform vec3 uw; uniform vec3 fw;
uniform float k; uniform float A; uniform float B;
in vec3 in_pos; in vec3 in_col;
out vec3 v_col; out float v_z;
void main() {
    vec3 d = in_pos - pos;
    float xc = dot(d, rw), yc = dot(d, uw), zc = dot(d, fw);
    gl_Position = vec4(k * xc, k * yc, A * zc + B, zc);
    v_z = zc; v_col = in_col;
}
"""
FRAG = """
#version 330
in vec3 v_col; in float v_z;
layout(location = 0) out vec4 o_col;
layout(location = 1) out float o_z;
void main() { o_col = vec4(v_col, 1.0); o_z = v_z; }
"""


def basis_world(R, yaw_deg, pitch_deg):
    """World-space right/up/forward of a view whose yaw/pitch are given in the pano's local frame."""
    az, el = math.radians(yaw_deg), math.radians(pitch_deg)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return R @ right, R @ up, R @ fwd


class MeshRenderer:
    def __init__(self, V, T, colours, size=640, near=0.1, far=60.0):
        self.S, self.near, self.far = size, near, far
        self.ctx = moderngl.create_standalone_context()
        self.prog = self.ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.vbo_p = self.ctx.buffer(np.ascontiguousarray(V, np.float32).tobytes())
        self.vbo_c = self.ctx.buffer(np.ascontiguousarray(colours, np.float32).tobytes())
        self.ibo = self.ctx.buffer(np.ascontiguousarray(T, np.uint32).tobytes())
        self.vao = self.ctx.vertex_array(
            self.prog, [(self.vbo_p, "3f", "in_pos"), (self.vbo_c, "3f", "in_col")], self.ibo)
        self.col_tex = self.ctx.texture((size, size), 4, dtype="f1")
        self.z_tex = self.ctx.texture((size, size), 1, dtype="f4")
        self.depth = self.ctx.depth_renderbuffer((size, size))
        self.fbo = self.ctx.framebuffer([self.col_tex, self.z_tex], self.depth)
        self.prog["A"].value = (far + near) / (far - near)
        self.prog["B"].value = -2 * far * near / (far - near)

    def set_colours(self, colours):
        self.vbo_c.write(np.ascontiguousarray(colours, np.float32).tobytes())

    def render(self, pos, R, yaw, pitch, fov):
        """-> (rgb uint8 (S,S,3) image-oriented, zc float32 (S,S), 0 where nothing was hit)."""
        rw, uw, fw = basis_world(R, yaw, pitch)
        f = (self.S / 2) / math.tan(math.radians(fov) / 2)
        for name, v in (("pos", pos), ("rw", rw), ("uw", uw), ("fw", fw)):
            self.prog[name].value = tuple(float(x) for x in v)
        self.prog["k"].value = f / (self.S / 2)
        self.fbo.use()
        self.fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.vao.render(moderngl.TRIANGLES)
        rgba = np.frombuffer(self.col_tex.read(), np.uint8).reshape(self.S, self.S, 4)
        z = np.frombuffer(self.z_tex.read(), np.float32).reshape(self.S, self.S)
        return np.flipud(rgba[..., :3]).copy(), np.flipud(z).copy()
