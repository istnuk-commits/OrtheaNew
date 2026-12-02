"""The Tripo models of the summer village (FBX from the claude/tripo-models branch, summer/), each scaled to the real
size of the asset list (art/hearthfield-ford/assets.md) and turned so that its front faces local -Y, as the
winter builder's HOUSES have it. Every placement shares its model's mesh."""
import math
import os

import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, noise

import build_scene as W
import views_common

# real size: ("h", height) or ("l", longest side across the ground), in metres (assets.md)
SIZE = {"inn": ("h", 9.0), "cottage": ("h", 6.0), "fisher_cottage": ("h", 5.2), "handcart": ("l", 2.2),
        "lantern_post": ("h", 2.6), "standing_stone": ("h", 2.0), "jetty_section": ("l", 2.0), "woodpile": ("l", 2.8),
        "chopping_block": ("h", 0.9), "barrel": ("h", 0.9), "wall_section": ("l", 2.0), "fence_section": ("l", 2.0),
        "wanderer": ("h", 1.8)}
# the turn that brings each model's front to local -Y (found from renders of each side): the inn's porch and the
# cottage's door are in the gable that faces +X as Tripo made them, the fisher's cottage has its door in the long
# wall facing -Y; the wanderer faces +X and is turned to face +Y, as the player does at heading 0
FRONT_TURN = {"inn": -math.pi / 2, "cottage": -math.pi / 2, "fisher_cottage": 0.0, "wanderer": math.pi / 2}
SINK = {"inn": 0.15, "cottage": 0.15, "fisher_cottage": 0.15, "standing_stone": 0.25, "wall_section": 0.08}
_PROTO = {}
MODELS = None


def proto(name):
    """The model's mesh, in metres, its footprint centred on the origin and its lowest point at z = 0."""
    if name in _PROTO:
        return _PROTO[name]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=os.path.join(MODELS, name + ".fbx"))
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    bpy.context.view_layer.update()
    me = meshes[0].data.copy()
    me.transform(meshes[0].matrix_world)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lo, hi = co.min(0), co.max(0)
    kind, val = SIZE[name]
    s = val / (hi[2] - lo[2]) if kind == "h" else val / max(hi[0] - lo[0], hi[1] - lo[1])
    me.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))
    me.transform(Matrix.Scale(s, 4))
    me.transform(Matrix.Rotation(FRONT_TURN.get(name, 0.0), 4, "Z"))
    me.name = "Tripo_" + name
    if name == "wanderer":
        lower_arms(me)
    _PROTO[name] = me
    return me


def lower_arms(me, angle=72.0):
    """The wanderer was made in a T-pose. Until he is rigged, his arms are swung down from the shoulders to hang at
    his sides: every point of an arm turns about its shoulder, fully beyond the armpit and less towards it."""
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    arm = np.abs(co[:, 0]) > 0.55
    sz = float(np.median(co[arm, 2]))
    chest = (co[:, 2] > sz - 0.4) & (co[:, 2] < sz - 0.22) & (np.abs(co[:, 1]) < 0.2)
    sx = float(np.percentile(np.abs(co[chest, 0]), 96))
    w = np.clip((np.abs(co[:, 0]) - (sx - 0.04)) / 0.14, 0.0, 1.0)
    w = w * w * (3 - 2 * w)
    w[(co[:, 2] < sz - 0.3)] = 0.0             # the hips and legs stay
    w[(co[:, 1] < -0.13) & (np.abs(co[:, 0]) < sx + 0.12)] = 0.0   # the pack on his back stays
    side = np.sign(co[:, 0])
    th = np.radians(angle) * w * side
    px = side * (sx - 0.03)
    dx, dz = co[:, 0] - px, co[:, 2] - sz
    co[:, 0] = px + dx * np.cos(th) + dz * np.sin(th)
    co[:, 2] = sz - dx * np.sin(th) + dz * np.cos(th)
    me.vertices.foreach_set("co", co.ravel())
    me.update()
    print("wanderer: arms lowered about shoulders at x=+-%.2f z=%.2f" % (sx - 0.03, sz))


def place(name, model, loc, rot, coll="Village", sink=None):
    me = proto(model)
    ob = bpy.data.objects.new(name, me)
    x, y = loc[0], loc[1]
    z = loc[2] if len(loc) > 2 else W.ground_height(x, y)
    ob.location = (x, y, z - (SINK.get(model, 0.03) if sink is None else sink))
    ob.rotation_euler = (0.0, 0.0, rot)
    W.coll(coll).objects.link(ob)
    W.LAYOUT["instances"].append(dict(proto="Tripo_" + model, pos=list(ob.location), rot_z=rot, scale=1.0))
    return ob


def low_point(x, y, r):
    """The lowest ground under a footprint of radius r, so that nothing floats on a slope."""
    return min(W.ground_height(x + dx, y + dy) for dx, dy in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r)))


# ---------------------------------------------------------------- where the target picture shows things
_VIEW_CAM = []


def view_ray(fx, fy, view="summer_approach"):
    """Eye and direction of the named view's camera at (fx across from the left, fy down from the top)."""
    if not _VIEW_CAM:
        cd = bpy.data.cameras.new("_ray")
        co = bpy.data.objects.new("_ray", cd)
        views_common.pose_camera(co, W.view_pose(view))
        bpy.context.scene.collection.objects.link(co)
        bpy.context.view_layer.update()
        _VIEW_CAM.append((co.matrix_world.copy(), cd.lens, cd.sensor_width))
        bpy.data.objects.remove(co, do_unlink=True)
    mw, lens, sensor = _VIEW_CAM[0]
    d = Vector(((fx - 0.5) * sensor / lens, (0.5 - fy) * sensor * 9 / 16 / lens, -1.0))
    return mw.translation.copy(), (mw.to_3x3() @ d).normalized()


def on_ground(fx, fy):
    """The point of the ground that viewpoint B sees at (fx, fy) of its picture."""
    eye, d = view_ray(fx, fy)
    t = 1.0
    while t < 400.0 and (eye + d * t).z > max(W.ground_height(*(eye + d * t).xy), W.WATER_LEVEL):
        t += 0.04
    return eye + d * t


def lanes():
    out = [W.ZONE["road"]] + list(W.ZONE["paths"].values())
    return [[Vector(p) for p in line] for line in out]


def lane_distance(x, y):
    best = 1e9
    p = Vector((x, y))
    for line in lanes():
        for a, b in zip(line[:-1], line[1:]):
            ab = b - a
            t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-9)))
            best = min(best, (a + ab * t - p).length)
    return best


def nearest_on_lane(x, y):
    best, at, along = 1e9, None, None
    p = Vector((x, y))
    for line in lanes():
        for a, b in zip(line[:-1], line[1:]):
            ab = b - a
            t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-9)))
            q = a + ab * t
            if (q - p).length < best:
                best, at, along = (q - p).length, q, ab.normalized()
    return at, along


def off_lanes(p, r, half=1.5, margin=0.5):
    """p moved straight away from the nearest lane until a prop of radius r keeps the lane clear."""
    need = half + margin + r
    for _ in range(4):
        at, _along = nearest_on_lane(p.x, p.y)
        away = p.xy - at
        if away.length >= need:
            break
        away = away.normalized() if away.length > 1e-6 else Vector((1.0, 0.0))
        q = at + away * need
        p = Vector((q.x, q.y, W.ground_height(q.x, q.y)))
    return p


def facing(frm, to):
    """The turn about Z that makes local -Y (a model's front) face from frm towards to."""
    d = Vector(to) - Vector(frm)
    return math.atan2(-d.x, d.y) + math.pi


def at_house(name, lx, ly):
    """The ground point at (lx, ly) in a house's own frame (its front faces local -Y)."""
    h = next(x for x in W.HOUSES if x["name"] == name)
    c, sn = math.cos(h["rot"]), math.sin(h["rot"])
    return Vector((h["x"] + c * lx - sn * ly, h["y"] + sn * lx + c * ly))


def jetty(a, b, sections=5):
    """A jetty of 2 m sections from the shore near a out over the water towards b, its deck 0.4 m over the water."""
    run = (b - a).xy
    d = run.normalized()
    t = 0.0
    while t < run.length and W.ground_height(*(a.xy + d * t)) > W.WATER_LEVEL + 0.05:
        t += 0.25
    start = a.xy + d * max(0.0, t - 1.2)
    rot = math.atan2(-d.x, d.y)
    for i in range(sections):
        c = start + d * (2.0 * i + 1.0)
        place("Jetty_%d" % i, "jetty_section", (c.x, c.y, W.WATER_LEVEL + 0.42 - 1.35), rot, sink=0.0)
    print("jetty from (%.1f, %.1f) out to (%.1f, %.1f), the water's edge %.1f m out" % (
        start.x, start.y, (start + d * 2 * sections).x, (start + d * 2 * sections).y, t))


def _slab_mesh():
    """A flat, worn stone set into the path, 1 m across before scaling."""
    if "SummerSlab" in bpy.data.meshes:
        return bpy.data.meshes["SummerSlab"]
    import materials
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.5)
    for v in bm.verts:
        d = v.co.normalized()
        k = 1.0 + 0.12 * noise.noise(v.co * 2.3 + Vector((3.1, 0.7, 0)))
        v.co = Vector((d.x * 0.5 * k, d.y * 0.42 * k, d.z * 0.07))
    me = bpy.data.meshes.new("SummerSlab")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(materials.plain("SummerSlabStone", "#B9B2A2", 0.85))
    return me


def stepping_stones(lanes=("P3_landing_to_steps", "P8_bank_to_lane", "P5_hall_to_longhouse")):
    """Flat stones set into the earth of the lanes from the landing up to the inn, as the target shows them: one
    every 1.4 to 2.6 m, off the middle by up to 0.8 m, 0.5 to 0.9 m across."""
    rng = random.Random(31)
    me = _slab_mesh()
    n = 0
    for name in lanes:
        line = [Vector(p) for p in W.ZONE["paths"][name]]
        for a, b in zip(line[:-1], line[1:]):
            ab = b - a
            t = rng.uniform(0.3, 1.2)
            while t < ab.length:
                d = ab.normalized()
                p = a + d * t + Vector((-d.y, d.x)) * rng.uniform(-0.8, 0.8)
                s = rng.uniform(0.5, 0.9)
                ob = bpy.data.objects.new("PathStone_%d" % n, me)
                ob.location = (p.x, p.y, W.ground_height(p.x, p.y) - 0.025)
                ob.rotation_euler = (0, 0, rng.uniform(0, 6.28))
                ob.scale = (s, s * rng.uniform(0.8, 1.1), 1.0)
                W.coll("Village").objects.link(ob)
                n += 1
                t += rng.uniform(1.4, 2.6)
    print("path stones: %d" % n)


def lily_pads(spots=((0.24, 0.63), (0.3, 0.6), (0.13, 0.665), (0.34, 0.565), (0.06, 0.6))):
    """Clumps of water-lily pads on the lake near its shores, where the target shows them, a few with a flower."""
    import land
    import materials
    rng = random.Random(53)
    bm = bmesh.new()
    for fx, fy in spots:
        c = land._on_water(fx, fy)
        for k in range(rng.randint(6, 11)):
            p = c + Vector((rng.gauss(0, 1.0), rng.gauss(0, 1.0)))
            if W.ground_height(p.x, p.y) > W.WATER_LEVEL - 0.15:
                continue
            r = rng.uniform(0.16, 0.32)
            a0 = rng.uniform(0, 6.28)
            z = W.WATER_LEVEL + 0.012
            centre = bm.verts.new((p.x, p.y, z))
            ring = [bm.verts.new((p.x + math.cos(a0 + a) * r, p.y + math.sin(a0 + a) * r, z))
                    for a in np.linspace(0.45, 2 * math.pi - 0.05, 14)]
            for u, v in zip(ring[:-1], ring[1:]):
                bm.faces.new((centre, u, v))
    me = bpy.data.meshes.new("LilyPads")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(materials.plain("SummerLilyPad", "#4F7F2C", 0.6))
    ob = bpy.data.objects.new("LilyPads", me)
    W.coll("Village").objects.link(ob)
    print("lily pads: %d" % (len(me.polygons) // 13))


# ---------------------------------------------------------------- the village
HOUSE_MODEL = {"Hall": "inn", "LongHouse": "cottage", "BackHouse": "cottage", "PoolHouse": "cottage",
               "PoolHut": "fisher_cottage", "StoreHouse": "cottage"}


def village(models_dir):
    global MODELS
    MODELS = models_dir
    for h in W.HOUSES:
        model = HOUSE_MODEL.get(h["name"])
        if model is None:
            continue
        place(h["name"], model, (h["x"], h["y"], h["z"]), h["rot"])
    report = []

    def prop(name, model, fx, fy, rot=None, toward=None, lift=0.0, r=0.4):
        p = off_lanes(on_ground(fx, fy), r)
        if toward is not None:
            rot = facing(p.xy, toward)
        ob = place(name, model, (p.x, p.y, low_point(p.x, p.y, r) + lift), rot or 0.0)
        report.append("%s at (%.1f, %.1f), %.1f m from a lane" % (name, p.x, p.y, lane_distance(p.x, p.y)))
        return ob

    eye = on_ground(0.5, 0.999)
    # the arrival, as the summer target shows it: a lantern post on the left by the water, two mossy standing
    # stones, and on the right the woodpile under its roof, the chopping block and the handcart
    prop("LanternPost_Arrival", "lantern_post", 0.105, 0.85, rot=math.radians(-80))
    prop("StandingStone_1", "standing_stone", 0.205, 0.84, toward=eye.xy, r=0.6)
    s2 = prop("StandingStone_2", "standing_stone", 0.272, 0.815, toward=eye.xy, r=0.5)
    s2.scale = (0.85, 0.85, 0.82)
    prop("Woodpile_Arrival", "woodpile", 0.86, 0.75, toward=eye.xy, r=1.2)
    prop("ChoppingBlock_Arrival", "chopping_block", 0.70, 0.775, toward=eye.xy, r=0.45)
    prop("Handcart_Arrival", "handcart", 0.855, 0.915, rot=None, toward=None, r=1.1)
    # the jetty on the far shore, from the lane's side out over the lake as the target shows it, and two barrels
    # either side of the inn's steps
    jetty(on_ground(0.345, 0.505), on_ground(0.19, 0.47))
    for k, (lx, ly) in enumerate(((-2.7, -6.5), (2.9, -6.3))):
        p = at_house("Hall", lx, ly)
        place("Barrel_Inn_%d" % (k + 1), "barrel", (p.x, p.y, low_point(p.x, p.y, 0.4)), 0.7 + 1.9 * k)
        report.append("Barrel_Inn_%d at (%.1f, %.1f), %.1f m from a lane" % (k + 1, p.x, p.y, lane_distance(p.x, p.y)))
    # the dry-stone wall behind the woodpile, from the lane's edge to the right edge of the picture
    a, b = on_ground(0.62, 0.665), on_ground(1.05, 0.62)
    run = b - a
    run.z = 0.0
    n = max(1, int(run.length / 2.0 + 0.5))
    ang = math.atan2(run.y, run.x)
    for i in range(n):
        c = a + run * ((i + 0.5) / n)
        place("Wall_Arrival_%d" % i, "wall_section", (c.x, c.y, low_point(c.x, c.y, 0.8)), ang - math.pi / 2)
    stepping_stones()
    lily_pads()
    print("summer village props:\n  " + "\n  ".join(report))
