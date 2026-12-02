"""The summer sky, the late-afternoon sun and the render settings (style sheet: warm golden sun from the right and a
little behind, soft bluish shadows, haze that turns the distance blue)."""
import math
import os

import bpy
from mathutils import Vector

import build_scene as W

HERE = os.path.dirname(os.path.abspath(__file__))
SUN_BEARING = 215.0         # degrees clockwise from north: south-west, behind viewpoint B and a little to its
SUN_ELEVATION = 32.0        # left, lighting the inn's front, the cottages and the trees' near sides as the target
SUN_STRENGTH = 5.2
SUN_COLOR = (1.0, 0.82, 0.6)
SKY_STRENGTH = 1.0          # the sky as the camera sees it
SKY_LIGHT = 0.42            # the sky as it lights the scene (a softer, bluer fill)


def sky():
    world = bpy.data.worlds.new("SummerSky")
    W.SCENE.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(os.path.join(HERE, "textures", "sky_summer.png"), check_existing=True)
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    # the camera sees the painted sky as painted; everything else is lit by a softer, bluer version of it
    path = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMath")
    mix.operation = "MULTIPLY_ADD"
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    mix.inputs[1].default_value = SKY_STRENGTH - SKY_LIGHT
    mix.inputs[2].default_value = SKY_LIGHT
    nt.links.new(mix.outputs[0], bg.inputs["Strength"])
    return world


def sun():
    b, e = math.radians(SUN_BEARING), math.radians(SUN_ELEVATION)
    to_sun = Vector((math.sin(b) * math.cos(e), math.cos(b) * math.cos(e), math.sin(e)))
    ld = bpy.data.lights.new("Sun", "SUN")
    ld.energy = SUN_STRENGTH
    ld.color = SUN_COLOR
    ld.angle = math.radians(1.2)
    ob = bpy.data.objects.new("Sun", ld)
    ob.rotation_euler = to_sun.to_track_quat("Z", "Y").to_euler()
    W.coll("Lights").objects.link(ob)
    return ob


def render(args):
    sc = W.SCENE
    r = sc.render
    r.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = args.samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 4
    sc.cycles.transparent_max_bounces = 16
    r.resolution_x = args.res
    r.resolution_y = int(args.res * 9 / 16)
    r.resolution_percentage = 100
    if args.border:
        x0, y0, x1, y1 = (float(v) for v in args.border.split(","))
        r.use_border = True
        r.use_crop_to_border = False
        r.border_min_x, r.border_max_x = x0, x1
        r.border_min_y, r.border_max_y = 1.0 - y1, 1.0 - y0
    sc.view_settings.view_transform = "Standard"
    try:
        sc.view_settings.look = "Medium High Contrast"
    except TypeError:
        sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0


HAZE_COLOR = (0.24, 0.50, 0.92)     # linear: the blue of the target's far mountains (#84C0FA)
HAZE_DISTANCE = 1400.0               # metres over which the air takes 63% of the way to the haze colour
HAZE_MAX = 0.7


def haze():
    """Aerial perspective, as Unity's fog does it: every opaque material leans towards the haze colour with the
    distance from the camera, 1 - exp(-d / HAZE_DISTANCE), at most HAZE_MAX."""
    done = 0
    for m in bpy.data.materials:
        if not m.use_nodes or m.name.startswith("Summer") and "LeafCard" in m.name:
            continue
        nt = m.node_tree
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        if out is None or not out.inputs["Surface"].links:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None and bsdf.inputs["Alpha"].links:
            continue
        src = out.inputs["Surface"].links[0].from_socket
        cam = nt.nodes.new("ShaderNodeCameraData")
        k = nt.nodes.new("ShaderNodeMath")
        k.operation = "DIVIDE"
        nt.links.new(cam.outputs["View Distance"], k.inputs[0])
        k.inputs[1].default_value = -HAZE_DISTANCE
        e = nt.nodes.new("ShaderNodeMath")
        e.operation = "EXPONENT"
        nt.links.new(k.outputs[0], e.inputs[0])
        f = nt.nodes.new("ShaderNodeMath")
        f.operation = "MULTIPLY_ADD"          # (1 - e) * max = e * -max + max
        nt.links.new(e.outputs[0], f.inputs[0])
        f.inputs[1].default_value = -HAZE_MAX
        f.inputs[2].default_value = HAZE_MAX
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*HAZE_COLOR, 1.0)
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(f.outputs[0], mix.inputs["Fac"])
        nt.links.new(src, mix.inputs[1])
        nt.links.new(em.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        done += 1
    print("haze on %d materials" % done)
