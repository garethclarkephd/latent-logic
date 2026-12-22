"""Render the EXP-4 number helix with Blender (headless).

Numbers n = 0..99 placed at [cos(2*pi*n/T), sin(2*pi*n/T), n] for T = 10: three of
the nine helix basis functions in EXP-4 section 4(i). Adding b to a is a walk of b
steps along the helix: a rotation by 2*pi*b/T plus a rise of b. The highlighted
segment shows 23 + 45 = 68.

Run:
  "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b -P docs/figures/render_exp4_helix.py
"""

import math
from pathlib import Path

import bpy

OUT = Path(__file__).resolve().parent / "exp4-number-helix.png"
T = 10
N = 100
R = 1.0
RISE = 0.045  # height per unit n
A, B = 23, 45

GRAY = (0.30, 0.31, 0.34, 1)
TEAL = (0.01, 0.30, 0.20, 1)
CORAL = (0.60, 0.10, 0.03, 1)
AMBER = (0.75, 0.38, 0.03, 1)
INK = (0.03, 0.03, 0.04, 1)
CAM_DIR = (0.7071, -0.7071)  # camera sits along +x, -y
SCREEN_RIGHT = (0.7071, 0.7071, 0.0)


def pos(n: float) -> tuple[float, float, float]:
    th = 2 * math.pi * n / T
    return (R * math.cos(th), R * math.sin(th), n * RISE)


def material(name: str, rgba, emit: float = 0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = rgba
    p.inputs["Roughness"].default_value = 0.45
    if emit:
        p.inputs["Emission Color"].default_value = rgba
        p.inputs["Emission Strength"].default_value = emit
    return m


def tube(name: str, n0: float, n1: float, radius: float, mat, steps_per_unit: int = 12):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = radius
    curve.bevel_resolution = 4
    spline = curve.splines.new("POLY")
    k = max(2, int((n1 - n0) * steps_per_unit))
    spline.points.add(k - 1)
    for i in range(k):
        x, y, z = pos(n0 + (n1 - n0) * i / (k - 1))
        spline.points[i].co = (x, y, z, 1)
    obj = bpy.data.objects.new(name, curve)
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    return obj


def segment(name: str, p0, p1, radius: float, mat):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = radius
    spline = curve.splines.new("POLY")
    spline.points.add(1)
    spline.points[0].co = (*p0, 1)
    spline.points[1].co = (*p1, 1)
    obj = bpy.data.objects.new(name, curve)
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)


def label(text: str, n: int, mat, cam, size: float = 0.2):
    """Place text in a column right of the helix, with a leader line back to bead n."""
    p = pos(n)
    s = p[0] * SCREEN_RIGHT[0] + p[1] * SCREEN_RIGHT[1]
    shift = 1.45 - s
    anchor = (p[0] + shift * SCREEN_RIGHT[0], p[1] + shift * SCREEN_RIGHT[1], p[2])
    segment(f"leader_{n}", p, anchor, 0.005, mat)
    bpy.ops.object.text_add(location=(anchor[0] + 0.08 * SCREEN_RIGHT[0], anchor[1] + 0.08 * SCREEN_RIGHT[1], anchor[2]))
    t = bpy.context.object
    t.data.body = text
    t.data.size = size
    t.data.align_y = "CENTER"
    t.data.extrude = 0.005
    t.data.materials.append(mat)
    c = t.constraints.new("TRACK_TO")
    c.target = cam
    c.track_axis = "TRACK_Z"
    c.up_axis = "UP_Y"


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

m_gray = material("gray", GRAY)
m_teal = material("teal", TEAL)
m_coral = material("coral", CORAL)
m_amber = material("amber", AMBER)
m_ink = material("ink", INK)
m_axis = material("axis", (0.45, 0.46, 0.5, 1))

# camera first so labels can track it
mid = N * RISE / 2
cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 40
cam = bpy.data.objects.new("cam", cam_data)
bpy.context.collection.objects.link(cam)
cam.location = (5.0 * CAM_DIR[0] * 1.414, 5.0 * CAM_DIR[1] * 1.414, mid + 2.2)
target = bpy.data.objects.new("target", None)
bpy.context.collection.objects.link(target)
target.location = (0.55 * SCREEN_RIGHT[0], 0.55 * SCREEN_RIGHT[1], mid - 0.05)
tc = cam.constraints.new("TRACK_TO")
tc.target = target
tc.track_axis = "TRACK_NEGATIVE_Z"
tc.up_axis = "UP_Y"
scene.camera = cam

# helix backbone, number beads, the a -> a+b walk, and the vertical n axis
tube("helix", 0, N - 1, 0.012, m_gray, 16)
tube("walk", A, A + B, 0.035, m_amber, 16)
for n in range(N):
    x, y, z = pos(n)
    r, m = 0.045, m_gray
    if n == A:
        r, m = 0.11, m_teal
    elif n == A + B:
        r, m = 0.11, m_coral
    elif n % 10 == 0:
        r = 0.065
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(x, y, z), segments=24, ring_count=12)
    s = bpy.context.object
    bpy.ops.object.shade_smooth()
    s.data.materials.append(m)

bpy.ops.mesh.primitive_cylinder_add(radius=0.01, depth=N * RISE, location=(0, 0, mid))
bpy.context.object.data.materials.append(m_axis)

label("a = 23", A, m_teal, cam, 0.22)
label("a + b = 68", A + B, m_coral, cam, 0.22)
for n in (0, 50, 90):
    label(str(n), n, m_ink, cam, 0.17)

# lighting: white backdrop for camera rays, dimmer ambient for shading
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 2.2
sun.rotation_euler = (math.radians(45), math.radians(15), math.radians(20))
bpy.context.collection.objects.link(sun)
world = bpy.data.worlds.new("world")
world.use_nodes = True
nt = world.node_tree
bg = nt.nodes["Background"]
bg.inputs["Color"].default_value = (1, 1, 1, 1)
bg.inputs["Strength"].default_value = 0.35
backdrop = nt.nodes.new("ShaderNodeBackground")
backdrop.inputs["Color"].default_value = (1, 1, 1, 1)
backdrop.inputs["Strength"].default_value = 1.0
mix = nt.nodes.new("ShaderNodeMixShader")
lp = nt.nodes.new("ShaderNodeLightPath")
nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
nt.links.new(bg.outputs[0], mix.inputs[1])
nt.links.new(backdrop.outputs[0], mix.inputs[2])
nt.links.new(mix.outputs[0], nt.nodes["World Output"].inputs["Surface"])
scene.world = world

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 96
scene.cycles.use_denoising = True
scene.render.resolution_x = 1400
scene.render.resolution_y = 1500
scene.render.film_transparent = False
scene.view_settings.view_transform = "Standard"
scene.render.filepath = str(OUT)
bpy.ops.render.render(write_still=True)
print("WROTE", OUT)
