"""Exports the Hearthfield Ford scene from Blender into the Unity client.

    python export_unity.py            (runs build_scene.py first, then exports)

Writes into client/Assets/Orthea/Areas/HearthfieldFord/:
  Meshes/*.omesh        one binary mesh per unique Blender mesh (see OMeshImporter.cs), and each tree
                        prototype's two lighter versions for Unity's LODGroups (<prototype>_LOD1, _LOD2)
  Textures/*.png        the textures the materials use (not every texture texgen.py makes), one
                        cookie_<lamp>.png per spot light: the shape of its light, and the atlas of the
                        trees' cards (build_scene.TREE_ATLAS), which build_scene.py draws into the scene
  hearthfield_ford.json scene layout: objects, the forest (trees), materials, lights, camera, effects, and a
                        stamp that changes whenever any of the above changes

Coordinates are converted from Blender (right-handed, Z up) to Unity (left-handed, Y up)
by swapping Y and Z. That swap is a mirror, so triangle winding is reversed as well.
"""
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "client", "Assets", "Orthea", "Areas", "HearthfieldFord")

# build the scene in this process (no render)
sys.argv = [sys.argv[0], "--textures", os.path.join(HERE, "textures")]
exec(compile(open(os.path.join(HERE, "build_scene.py")).read(), os.path.join(HERE, "build_scene.py"), "exec"))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

TWO_SIDED = {"SpruceNeedles", "SpruceNeedlesFrost", "SpruceSnow"}
SKIP_COLLECTIONS = {"Atmosphere", "Lights", "TreeProtos"}
# The foam sheet on the rapids is for the Blender picture: in Unity the river is Crest water, which moves
# and makes its own foam, and a flat sheet would cut through its waves.
SKIP_OBJECTS = {"RapidsFoam"}
# rimed bushes and twigs are no obstacle: the player walks through them. The bare earth is a skin lying on the
# snow, not a step; the lantern hangs out of reach. The ice is stood in for by boxes (the Blockers group)
NO_COLLIDER = {"RiverWater", "IceShards", "Shrubs", "BareEarth", "Lantern"}
# The Blockers group (build_scene.build_blockers) is there for the physics alone: colliders with nothing to draw,
# each on the Unity layer its object names ("unity_layer"), boxes where its mesh is the unit box
BLOCKERS = "Blockers"
BLOCKER_BOX = "ColliderBox"
# Things that in the Blender scene only mirrors see (the dark wall of forest that the fast water mirrors). In
# Unity they are in the group "Mirrors", which only the reflection probe sees.
MIRROR_ONLY = {"ForestShade"}
COOKIE = 256            # a spot light's cookie is this many pixels square
# The haze in the Blender scene sees the sky above it but hardly the ground below, so it scatters about half
# of the ambient light (measured against Cycles' volume passes over the hero view, red, green, blue).
HAZE_SKY_SHARE = (0.54, 0.51, 0.50)
# The lamps light the haze around them. Unity adds that glow lamp by lamp, as a share of each lamp's light
# that reaches the open air (its openness, measured below); the same measurement gives this factor, which
# stands for the light that gets out past the walls and eaves close by.
HAZE_LAMP_GLOW = 2.0
# Unity lights the rune stone more brightly than Cycles does under the two lamps that rake across it, the
# lantern beside it and the glow on its carving: its shadow maps miss the small shadows that the rock's lumps
# and the carving cast in light that comes in so low, and its shading is a little brighter at grazing angles.
# Measured on the stone in the hero view, lamp by lamp in both (Unity's captures against the Blender render),
# the stone comes out as bright as in Blender with about half their power.
UNITY_GAIN = {"LanternLight": 0.53, "StoneGlow": 0.53}
# The noise that breaks up the haze, sampled over its box for Unity (x, height, depth).
HAZE_NOISE_SIZE = (64, 48, 64)
# The ambient light reaches into the trees, under the eaves and into the folds of the cloak far less than onto
# open snow, and Unity's ambient does not know that. Each material's share of it is measured in a render of the
# hero view by the ambient alone, this wide and with this many samples per pixel (see ambient_shares).
AMBIENT_SHARE_WIDTH = 480
AMBIENT_SHARE_SAMPLES = 64


def u_vec(v):
    return [round(v[0], 5), round(v[2], 5), round(v[1], 5)]


def u_quat(q):
    # Blender quaternion (w, x, y, z) -> Unity (x, y, z, w) under the Y/Z swap
    return [round(-q.x, 6), round(-q.z, 6), round(-q.y, 6), round(q.w, 6)]


def link_collections():
    """The collections that only say which lamp lights what (Blender's light linking). They are not places
    in the scene, so they do not count when an object is sorted into its group."""
    names = set()
    for ob in bpy.data.objects:
        if ob.type == "LIGHT":
            for c in (ob.light_linking.receiver_collection, ob.light_linking.blocker_collection):
                if c is not None:
                    names.add(c.name)
    return names


def exported(ob):
    """Whether an object goes to Unity as a model."""
    return (ob.type == "MESH" and ob.name not in SKIP_OBJECTS
            and (ob.name in MIRROR_ONLY or not {c.name for c in ob.users_collection} & SKIP_COLLECTIONS))


def drawn(ob):
    """Whether Unity draws an object: one it gets, but not a blocker, which is a collider alone."""
    return exported(ob) and BLOCKERS not in {c.name for c in ob.users_collection}


def write_omesh(path, ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    # all of the mesh's layers: by default Blender keeps only those that drawing it needs at the moment, and the
    # rune stone's second UV set (the carving) is not always among them once its Carve modifier is off
    me = ev.to_mesh(preserve_all_data_layers=True, depsgraph=dg)
    me.calc_loop_triangles()
    uvl = me.uv_layers.active.data if me.uv_layers.active else None
    # a second UV set where the mesh has one: the rune stone's carving
    others = [layer for layer in me.uv_layers if layer != me.uv_layers.active]
    uvl2 = others[0].data if others else None
    # whether the file carries that second UV set, settled while the mesh is still there: the mesh is freed
    # before the file is written, and asking the freed layer then gave the wrong answer now and then (the rune
    # stone's carving went missing from some exports)
    has_uv2 = bool(uvl2)
    normals = me.corner_normals
    mats = [m.name if m else "Default" for m in me.materials] or ["Default"]
    verts = {}
    pos = []
    nrm = []
    uvs = []
    uvs2 = []
    subs = {i: [] for i in range(len(mats))}

    def vid(loop_index, flip=False):
        vi = me.loops[loop_index].vertex_index
        n = normals[loop_index].vector
        uv = uvl[loop_index].uv if uvl else (0.0, 0.0)
        uv2 = uvl2[loop_index].uv if uvl2 else (0.0, 0.0)
        if flip:
            n = -n
        key = (vi, round(n.x, 3), round(n.y, 3), round(n.z, 3), round(uv[0], 4), round(uv[1], 4),
               round(uv2[0], 4), round(uv2[1], 4))
        idx = verts.get(key)
        if idx is None:
            idx = len(pos)
            verts[key] = idx
            co = me.vertices[vi].co
            pos.append((co.x, co.z, co.y))
            nrm.append((n.x, n.z, n.y))
            uvs.append((uv[0], uv[1]))
            uvs2.append((uv2[0], uv2[1]))
        return idx

    for tri in me.loop_triangles:
        mi = min(tri.material_index, len(mats) - 1)
        a, b, c = tri.loops
        # reversed winding because of the Y/Z mirror
        subs[mi].extend((vid(a), vid(c), vid(b)))
        if mats[mi] in TWO_SIDED:
            subs[mi].extend((vid(a, True), vid(b, True), vid(c, True)))
    ev.to_mesh_clear()
    used = [(mats[i], subs[i]) for i in range(len(mats)) if subs[i]]
    with open(path, "wb") as fh:
        fh.write(b"OMSH")
        # version 2 carries a second UV set after the first
        fh.write(struct.pack("<III", 2 if has_uv2 else 1, len(pos), len(used)))
        for name, idx in used:
            nb = name.encode("utf-8")
            fh.write(struct.pack("<H", len(nb)))
            fh.write(nb)
            fh.write(struct.pack("<I", len(idx)))
        for p in pos:
            fh.write(struct.pack("<3f", *p))
        for n in nrm:
            fh.write(struct.pack("<3f", *n))
        for t in uvs:
            fh.write(struct.pack("<2f", *t))
        if has_uv2:
            for t in uvs2:
                fh.write(struct.pack("<2f", *t))
        for _, idx in used:
            fh.write(struct.pack("<%dI" % len(idx), *idx))
    return len(pos), sum(len(i) for _, i in used) // 3, [n for n, _ in used]


def sky_dome(path, radius=950.0, seg_u=96, seg_v=48):
    """A UV sphere whose UVs reproduce the lookup of the sky picture in build_scene.setup_world(): Cycles'
    equirectangular mapping after the world's mapping node, which turns the picture's middle to +Y."""
    pos, nrm, uvs, idx = [], [], [], []
    for j in range(seg_v + 1):
        el = math.pi / 2 - math.pi * j / seg_v
        for i in range(seg_u + 1):
            az = 2 * math.pi * i / seg_u
            x, y, z = math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)
            # Cycles reads the picture at u = 0.5 - angle / 360 degrees, the angle counted from +X towards
            # +Y, and the mapping node turns the world's +Y onto that +X: straight ahead (+Y) is the
            # picture's middle, and u falls as the ring goes round to the left. Past the back of the dome
            # u runs on below zero, which the repeating texture takes as it is, so the ring has no seam.
            u = 0.75 - i / seg_u
            v = el / math.pi + 0.5
            pos.append((x * radius, z * radius, y * radius))
            nrm.append((-x, -z, -y))
            uvs.append((u, v))
    for j in range(seg_v):
        for i in range(seg_u):
            a = j * (seg_u + 1) + i
            b = a + 1
            c = a + seg_u + 1
            d = c + 1
            # viewed from inside
            idx.extend((a, b, c, b, d, c))
    with open(path, "wb") as fh:
        fh.write(b"OMSH")
        fh.write(struct.pack("<III", 1, len(pos), 1))
        nb = b"SkyDome"
        fh.write(struct.pack("<H", len(nb)))
        fh.write(nb)
        fh.write(struct.pack("<I", len(idx)))
        for p in pos:
            fh.write(struct.pack("<3f", *p))
        for n in nrm:
            fh.write(struct.pack("<3f", *n))
        for t in uvs:
            fh.write(struct.pack("<2f", *t))
        fh.write(struct.pack("<%dI" % len(idx), *idx))


# ---------------------------------------------------------------- lights
def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def cycles_light(ob, d):
    """What a Cycles lamp gives at d metres, counted the way a Unity light's intensity is (Unity's Standard
    shader leaves out the 1/pi of the diffuse term). Includes the fades of limit_range() in build_scene.py."""
    d = np.asarray(d, float)
    e = ob.data.energy / (4.0 * math.pi ** 2 * d ** 2)
    fade = ob.get("fade")
    if fade:
        r0, r1, n0, n1 = fade
        e = e * (1.0 - smoothstep(r0, r1, d))
        if n1 > n0:
            e = e * smoothstep(n0, n1, d)
    return e


def unity_falloff(d, rng):
    """How Unity's built-in point and spot lights fade with distance: 1 at the lamp, nothing at their range."""
    r2 = (np.asarray(d, float) / rng) ** 2
    return np.clip((1.0 - r2) / 0.36, 0.0, 1.0) / (1.0 + 25.0 * r2)


def light_links(ob):
    """Blender's light linking as two lists of object names: the things a lamp lights and nothing else, and
    the things it leaves alone. Unity cannot keep one thing from casting a shadow in one lamp's light while
    that lamp still lights it, so a thing that only casts no shadow here is left alone altogether there."""
    only, skip = [], []
    link = ob.light_linking
    for coll, receives in ((link.receiver_collection, True), (link.blocker_collection, False)):
        if coll is None:
            continue
        for member, item in zip(coll.objects, coll.collection_objects):
            if item.light_linking.link_state == "EXCLUDE":
                skip.append(member.name)
            elif receives:
                only.append(member.name)
    return sorted(set(only)), sorted(set(skip))


def beyond(ob, origin, reach):
    """Whether all of an object lies further than reach metres from origin (by its bounding box)."""
    m = ob.matrix_world
    pts = [m @ Vector(c) for c in ob.bound_box]
    gap = Vector([max(min(p[i] for p in pts) - origin[i], 0.0, origin[i] - max(p[i] for p in pts)) for i in range(3)])
    return gap.length > reach


def first_hits(origin, dirs, skip=(), reach=None):
    """How far a lamp's light travels along each direction (Blender axes) before it meets one of the things
    Unity draws; infinite where it meets none. The things in `skip` are left out. Given a reach (where the
    lamp's light has ended), so is whatever lies wholly further off, which leaves a hit further off than that
    uncertain: it may come out infinite. Every ray is tried against every object Blender has, and the forest's
    thousands of trees, nearly all of them far from any lamp, would otherwise make that slow."""
    origin = Vector(origin)
    hidden = [ob for ob in bpy.data.objects
              if ob.type == "MESH" and not ob.hide_viewport
              and (ob.name in skip or not drawn(ob) or (reach is not None and beyond(ob, origin, reach)))]
    for ob in hidden:
        ob.hide_viewport = True
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    out = np.full(len(dirs), np.inf)
    for i, d in enumerate(dirs):
        hit, loc = SCENE.ray_cast(dg, origin, Vector(d))[:2]
        if hit:
            out[i] = (loc - origin).length
    for ob in hidden:
        ob.hide_viewport = False
    bpy.context.view_layer.update()
    return out


def write_gray_png(path, rows):
    """A greyscale picture from an array of bytes, first row at the top."""
    h, w = rows.shape
    raw = b"".join(b"\x00" + rows[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def point_light(ob, skip):
    """A point lamp as Unity's (intensity, range)."""
    e = ob.data.energy
    fade = ob.get("fade")
    if not fade:
        # match Cycles' inverse-square falloff at 2 m with Unity's built-in attenuation (1 / (1 + 25 d^2 / range^2))
        rng = max(4.0, 0.3 * math.sqrt(e))
        return e / (4 * math.pi ** 2 * 4.0) * (1 + 100.0 / rng ** 2), rng
    # A lamp with a reach. Unity's falloff is flatter than the true one close to a lamp and steeper further
    # out; with three quarters of the reach as Unity's range the two stay within about a third of each other
    # from a hand's breadth out to where the light ends. The strength is the one that fits best over the
    # things the lamp really shines on: 4000 rays, each standing for a patch that grows with its distance.
    rng = 0.75 * fade[1]
    k = np.arange(4000) + 0.5
    z = 1.0 - 2.0 * k / 4000
    az = k * math.pi * (3.0 - math.sqrt(5.0))
    dirs = np.stack([np.sqrt(1.0 - z * z) * np.cos(az), np.sqrt(1.0 - z * z) * np.sin(az), z], -1)
    dist = first_hits(ob.matrix_world.translation, dirs, skip, reach=fade[1])
    d = dist[dist < fade[1]]
    want, has, patch = cycles_light(ob, d), unity_falloff(d, rng), d ** 2
    return float(((patch * np.sqrt(want * has)).sum() / max((patch * has).sum(), 1e-9)) ** 2), rng


def spot_light(ob, only, skip, tex_dir, short=(), name=None):
    """A spot lamp as Unity's (intensity, range, cone angle in degrees, cookie picture, cookie). The cookie is
    the picture's values, its first row at the bottom. name: the Unity light's, when it is not the lamp's.

    Unity draws a spot light as a strength that falls off with distance, times a picture laid across its
    cone: the cookie. The cookie written here holds the lamp's cone as Cycles shades it and, for a lamp with
    a reach, the difference between Unity's falloff and the lamp's own fades at the distance of whatever the
    lamp shines on in each direction. So the pool of light on the snow comes out as in the Blender picture.

    `short` lists point lamps at the same place as (lamp, Unity intensity, Unity range). Unity's falloff ends
    such a lamp sooner than its own fade does, and what it loses that way is added to this cookie."""
    L = ob.data
    half = min(L.spot_size, math.radians(178.0)) / 2
    origin = ob.matrix_world.translation
    # the light's own axes in Unity's coordinates, as Quaternion.LookRotation(direction) makes them there
    fwd = np.array(u_vec(ob.matrix_world.to_3x3() @ Vector((0, 0, -1))), float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross((0.0, 1.0, 0.0), fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    t = (np.arange(COOKIE) + 0.5) / COOKIE * 2.0 - 1.0
    gx, gy = np.meshgrid(t, t)                      # gy runs from the bottom of the cookie to its top
    dirs = fwd + math.tan(half) * (gx[..., None] * right + gy[..., None] * up)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    c = math.cos(half)
    cone = smoothstep(0.0, max((1.0 - c) * L.spot_blend, 1e-6), dirs @ fwd - c)
    fade = ob.get("fade")
    if fade and not only:
        # Unity's own fade to nothing starts at four fifths of its range: by then this lamp has ended
        rng = fade[1] / 0.8
        # beyond the furthest of the fades (this lamp's, and those of the point lamps it makes up for) the light
        # is nothing, as it is where the light meets nothing
        reach = max([fade[1]] + [lamp["fade"][1] for lamp, _, _ in short])
        dist = first_hits(origin, dirs.reshape(-1, 3)[:, [0, 2, 1]], skip, reach).reshape(COOKIE, COOKIE)
    else:
        # a lamp for something that moves (or one without a reach): the cookie is the cone alone, and the
        # strength is right at the distance of the thing it is for
        if only:
            target = bpy.data.objects[only[0]]
            reach = (sum((target.matrix_world @ Vector(p) for p in target.bound_box), Vector()) / 8 - origin).length
        else:
            reach = float(ob.get("throw", 18.0))
        rng = 2.5 * reach
        dist = np.full((COOKIE, COOKIE), reach)
    seen = np.isfinite(dist)
    d = np.where(seen, dist, 1.0)
    want = cycles_light(ob, d) * cone
    for lamp, lamp_intensity, lamp_range in short:
        lost = np.maximum(cycles_light(lamp, d) - lamp_intensity * unity_falloff(d, lamp_range), 0.0)
        want = want + lost * np.minimum(cone * 4.0, 1.0)        # none of it at the very edge of the cone
    ratio = np.where(seen, want / np.maximum(unity_falloff(d, rng), 1e-6), 0.0)
    lit = ratio[ratio > 0]
    # the odd pixel that asks for more than the rest (a twig close to the lamp) is cut off at white
    intensity = float(np.percentile(lit, 99.5)) if lit.size else 0.0
    cookie = np.clip(ratio / max(intensity, 1e-9), 0.0, 1.0)
    cookie[0, :] = cookie[-1, :] = cookie[:, 0] = cookie[:, -1] = 0.0     # the picture clamps at its border
    picture = "cookie_%s.png" % (name or ob.name)
    write_gray_png(os.path.join(tex_dir, picture), np.round(cookie[::-1] * 255).astype(np.uint8))
    return intensity, rng, math.degrees(2 * half), picture, cookie


def blocks_itself(ob, only):
    """Whether the things a lamp lights alone also cast shadows in its light in the Blender scene: when it
    has no list of what casts shadows in it, or that list takes them in. Unity then gives the light shadows,
    and since a light's culling mask keeps everything else from casting shadows in it as well, those things
    are what does."""
    coll = ob.light_linking.blocker_collection
    if coll is None:
        return True
    states = {member.name: item.light_linking.link_state for member, item in zip(coll.objects, coll.collection_objects)}
    if any(s != "EXCLUDE" for s in states.values()):
        return all(states.get(n, "EXCLUDE") != "EXCLUDE" for n in only)
    return not any(n in states for n in only)


def surface_points(name):
    """The vertices of an object as Unity places them."""
    ob = bpy.data.objects[name]
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    m = ob.matrix_world
    pts = np.array([u_vec(m @ v.co) for v in me.vertices], float).reshape(-1, 3)
    ev.to_mesh_clear()
    return pts


def lamp_axes(direction):
    """A spot light's forward, right and up in Unity's coordinates, as Quaternion.LookRotation makes them."""
    fwd = np.asarray(direction, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross((0.0, 1.0, 0.0), fwd)
    right /= np.linalg.norm(right)
    return fwd, right, np.cross(fwd, right)


def cookie_dirs(light):
    """The direction (Unity's coordinates) through the middle of each pixel of a spot light's cookie."""
    fwd, right, up = lamp_axes(light["dir"])
    t = (np.arange(COOKIE) + 0.5) / COOKIE * 2.0 - 1.0
    gx, gy = np.meshgrid(t, t)
    dirs = fwd + math.tan(math.radians(light["angle"]) / 2) * (gx[..., None] * right + gy[..., None] * up)
    return dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)


def lamp_reaches(light, cookie, pts):
    """Whether a Unity light reaches any of these points: within its range and, for a spot light, where its
    cookie lets light through."""
    v = pts - np.asarray(light["pos"], float)
    near = np.linalg.norm(v, axis=1) < light["range"]
    if light["kind"] != "spot":
        return bool(near.any())
    fwd, right, up = lamp_axes(light["dir"])
    z = v @ fwd
    near &= z > 1e-6
    t = math.tan(math.radians(light["angle"]) / 2) * np.maximum(z, 1e-6)
    ix = np.floor(((v @ right) / t + 1.0) / 2.0 * COOKIE).astype(int)
    iy = np.floor(((v @ up) / t + 1.0) / 2.0 * COOKIE).astype(int)
    near &= (ix >= 0) & (ix < COOKIE) & (iy >= 0) & (iy < COOKIE)
    return bool((cookie[iy[near], ix[near]] > 0.01).any())


def silhouette(light, names, grow=2):
    """The pixels of a spot light's cookie whose light meets one of the named things, and `grow` pixels
    round them, so the cookie can be cut down to the things the lamp is for."""
    dg = bpy.context.evaluated_depsgraph_get()
    origin = Vector((light["pos"][0], light["pos"][2], light["pos"][1]))
    dirs = cookie_dirs(light).reshape(-1, 3)[:, [0, 2, 1]]
    hit = np.zeros(len(dirs), bool)
    for name in names:
        ob = bpy.data.objects[name]
        bvh = BVHTree.FromObject(ob, dg)
        inv = ob.matrix_world.inverted()
        o, turn = inv @ origin, inv.to_3x3()
        for i, d in enumerate(dirs):
            if not hit[i] and bvh.ray_cast(o, turn @ Vector(d))[0] is not None:
                hit[i] = True
    hit = np.pad(hit.reshape(COOKIE, COOKIE), grow)
    out = np.zeros((COOKIE, COOKIE), bool)
    for dy in range(2 * grow + 1):
        for dx in range(2 * grow + 1):
            out |= hit[dy:dy + COOKIE, dx:dx + COOKIE]
    return out


def link_groups(lights, cookies, tex_dir):
    """Sorts the things that lamps light alone or leave alone into as few groups as it can: each group gets
    one light layer in Unity, and under deferred shading Unity has only three of them to give (see
    HearthfieldFordBuilder.cs). Two things can share a layer when no lamp that reaches one of them would light
    them differently. A lamp for something that stays put may have its cookie cut down to that thing's shape
    to make it so (the woodpile's glow, which would otherwise light the rune stone beside it, the stone's
    group). Rewrites the cookies it cuts, and returns the groups as lists of names."""
    names = []
    for light in lights:
        for n in light.get("only", []) + light.get("skip", []):
            if n not in names:
                names.append(n)
    pts = {n: surface_points(n) for n in names}
    moving = {n for n in names if "Character" in {c.name for c in bpy.data.objects[n].users_collection}}
    reach = {(i, n): lamp_reaches(light, cookies.get(i), pts[n])
             for i, light in enumerate(lights) for n in names if light["kind"] != "directional"}
    # a spot light for things that stay put, with its cookie cut to their shape
    cut = {i: cookies[i] * silhouette(light, light["only"]) for i, light in enumerate(lights)
           if i in cookies and light.get("only") and not set(light["only"]) & moving}
    reach_cut = {(i, n): lamp_reaches(lights[i], c, pts[n]) for i, c in cut.items() for n in names}

    def treat(light, n):
        return n not in light.get("skip", []) and (not light.get("only") or n in light["only"])

    def lit(light, group):
        return (not any(n in light.get("skip", []) for n in group)
                and (not light.get("only") or any(n in light["only"] for n in group)))

    def fits(group):
        """None if the group cannot share a layer, else the lamps whose cookies must be cut for it."""
        needs = set()
        for i, light in enumerate(lights):
            for m in group:
                if reach.get((i, m)) and lit(light, group) != treat(light, m):
                    if i in cut and not reach_cut[i, m]:
                        needs.add(i)
                    else:
                        return None
        return needs

    groups, cutting = [], set()
    for n in names:
        for g in groups:
            needs = fits(g + [n])
            if needs is not None:
                g.append(n)
                cutting |= needs
                break
        else:
            groups.append([n])
    for i in sorted(cutting):
        cookies[i] = cut[i]
        write_gray_png(os.path.join(tex_dir, lights[i]["cookie"]), np.round(cut[i][::-1] * 255).astype(np.uint8))
        print("light %s: cookie cut to the shape of %s" % (lights[i]["name"], lights[i]["only"]))
    print("light layers:", groups)
    return groups


def export_lights(tex_dir):
    """The lamps as Unity lights, the cookie pictures they use, and the light layer groups (link_groups)."""
    lights, cookies = [], []
    shapes = {}             # the cookie of each spot light, by its place in `lights`
    # point lamps with a reach, by where they stand: (lamp, Unity intensity, Unity range)
    reaching = {}
    # the point lamps first, so a spot lamp at the same place knows what Unity makes of them
    for ob in sorted(bpy.data.objects, key=lambda o: (o.type == "LIGHT" and o.data.type == "SPOT", o.name)):
        if ob.type != "LIGHT":
            continue
        L = ob.data
        place = tuple(round(v, 2) for v in ob.matrix_world.translation)
        if L.type == "SUN":
            d = ob.matrix_world.to_3x3() @ Vector((0, 0, -1))
            # Cycles sun strength is irradiance; Unity's Standard shader leaves out the 1/pi of the diffuse term
            lights.append(dict(name=ob.name, kind="directional", dir=u_vec(d), color=list(L.color),
                               intensity=round(L.energy / math.pi, 4)))
            continue
        only, skip = light_links(ob)
        # A spot lamp that lights several things alone becomes one Unity light for each of them, so that each
        # thing can share a light layer with others (see link_groups). Together they light as the lamp does.
        parts = [[n] for n in only] if L.type == "SPOT" and len(only) > 1 else [only]
        for part in parts:
            name = ob.name if len(parts) == 1 else "%s.%s" % (ob.name, part[0])
            light = dict(name=name, pos=u_vec(ob.matrix_world.translation), color=list(L.color), only=part, skip=skip)
            if ob.get("with"):
                light["with"] = ob["with"]      # it flickers together with that lamp
            if L.type == "SPOT":
                # the first spot lamp at a place makes up for the point lamps there
                short = reaching.pop(place, ()) if ob.get("fade") and not only else ()
                intensity, rng, angle, cookie, shapes[len(lights)] = spot_light(ob, part, skip, tex_dir, short, name)
                cookies.append(cookie)
                light.update(kind="spot", dir=u_vec(ob.matrix_world.to_3x3() @ Vector((0, 0, -1))),
                             angle=round(angle, 2), cookie=cookie,
                             shadows=blocks_itself(ob, part) if part else bool(ob.get("fade")))
            else:
                intensity, rng = point_light(ob, skip)
                light.update(kind="point", shadows=ob.name == "LanternLight")
                if ob.get("fade"):
                    reaching.setdefault(place, []).append((ob, intensity, rng))
                else:
                    # for the glow it gives the haze around it: its power, and the share of its light that
                    # gets more than 6 m out before meeting anything
                    k = np.arange(400) + 0.5
                    z = 1.0 - 2.0 * k / 400
                    az = k * math.pi * (3.0 - math.sqrt(5.0))
                    dirs = np.stack([np.sqrt(1.0 - z * z) * np.cos(az), np.sqrt(1.0 - z * z) * np.sin(az), z], -1)
                    light.update(power=round(L.energy, 2),
                                 open=round(float((first_hits(ob.matrix_world.translation, dirs, skip, 6.0) > 6.0).mean()),
                                            3))
            # after the spot lamps' make-up for the point lamps (reaching) has taken their own strength
            intensity *= UNITY_GAIN.get(ob.name, 1.0)
            light.update(intensity=round(intensity, 3), range=round(rng, 2))
            lights.append(light)
            if ob.get("fade") or L.type == "SPOT":
                print("light %-14s %-5s intensity %7.2f range %5.2f  only %s  skip %s  shadows %s" % (
                    name, light["kind"], intensity, rng, part, skip, light["shadows"]))
    return lights, cookies, link_groups(lights, shapes, tex_dir)


def haze_noise(ob, path, size=HAZE_NOISE_SIZE):
    """The noise of a haze volume's material (the Fac of its Noise Texture node, in the box's own
    coordinates) at the centres of a grid over the box, as Cycles itself evaluates it: the same node is baked
    onto a stack of slices through the box. Written as one byte per sample, x running fastest, then height,
    then depth (Unity's Texture3D order). size is (x, height, depth)."""
    nx, nh, nd = size
    src = next(n for n in ob.active_material.node_tree.nodes if n.bl_idname == "ShaderNodeTexNoise")
    mesh = bpy.data.meshes.new("HazeSlices")
    verts, faces, uvs = [], [], []
    for k in range(nh):
        z = -0.5 + (k + 0.5) / nh
        first = len(verts)
        verts += [(-0.5, -0.5, z), (0.5, -0.5, z), (0.5, 0.5, z), (-0.5, 0.5, z)]
        faces.append((first, first + 1, first + 2, first + 3))
        u0, u1 = k / nh, (k + 1) / nh
        uvs += [(u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)]
    mesh.from_pydata(verts, [], faces)
    uv = mesh.uv_layers.new(name="UV")
    for loop in mesh.loops:
        uv.data[loop.index].uv = uvs[loop.vertex_index]
    slices = bpy.data.objects.new("HazeSlices", mesh)
    # the box's matrix_world can be out of date here, its own settings are not
    slices.location, slices.rotation_euler, slices.scale = ob.location.copy(), ob.rotation_euler.copy(), ob.scale.copy()
    SCENE.collection.objects.link(slices)
    mat = bpy.data.materials.new("HazeSlices")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.object = ob
    nz = nt.nodes.new("ShaderNodeTexNoise")
    for attr in ("noise_dimensions", "noise_type", "normalize"):
        if hasattr(src, attr):
            setattr(nz, attr, getattr(src, attr))
    for inp in src.inputs:
        if not inp.is_linked and hasattr(inp, "default_value") and inp.name in nz.inputs:
            nz.inputs[inp.name].default_value = inp.default_value
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    nt.links.new(nz.outputs["Fac"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    # Blender's x, y, z of the box are Unity's x, depth, height: the slices run up the height, a tile each
    img = bpy.data.images.new("HazeSlices", nx * nh, nd, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.nodes.active = tex
    slices.data.materials.append(mat)
    samples = SCENE.cycles.samples
    SCENE.cycles.samples = 4
    bpy.context.view_layer.update()
    for o in SCENE.objects:
        o.select_set(False)
    slices.select_set(True)
    bpy.context.view_layer.objects.active = slices
    bpy.ops.object.bake(type="EMIT", margin=0, use_clear=True)
    SCENE.cycles.samples = samples
    px = np.array(img.pixels[:], dtype=np.float32).reshape(nd, nx * nh, 4)[..., 0]
    grid = px.reshape(nd, nh, nx)                         # [depth, height, x]: Texture3D order once flattened
    with open(path, "wb") as fh:
        fh.write(np.clip(np.round(grid * 255.0), 0, 255).astype(np.uint8).tobytes())
    bpy.data.objects.remove(slices)
    bpy.data.meshes.remove(mesh)
    bpy.data.materials.remove(mat)
    bpy.data.images.remove(img)
    print("haze noise %dx%dx%d, mean %.3f, from %.3f to %.3f" % (nx, nh, nd, grid.mean(), grid.min(), grid.max()))


def haze_layout(tex_dir):
    """The distance haze for the Unity camera (Scripts/OrtheaHaze.cs), read off the Blender scene's haze
    volume. The volume swallows nothing it does not scatter. How much it dims each colour per metre is its
    density times its scatter colour (`scatter`), times its noise (written to haze_noise.bytes), and it thins
    out evenly from the foot of the box to the top of its fade. The light it scatters is its share of the
    ambient (HAZE_SKY_SHARE), the moon's light, which it throws forwards (`anisotropy`), and the glow of the
    lamps around it (HAZE_LAMP_GLOW, and each lamp's power and openness in the lights). `density` is the
    average, for Unity's own fog on the water, the mist and the snowfall. The haze also thins across the hero
    view (HAZE_THINS): `thin` gives the placement frame's eye and axes (build_scene.py: the hero camera, frozen),
    where the thinning starts and ends (as the tangent of a point's angle right of the view) and the share of the
    haze that is left beyond."""
    ob = bpy.data.objects["DistanceHaze"]
    nodes = ob.active_material.node_tree.nodes
    volume = next(n for n in nodes if n.bl_idname == "ShaderNodeVolumeScatter")
    scatter = volume.inputs["Color"].default_value
    fade = next(n for n in nodes if n.bl_idname == "ShaderNodeMapRange")
    # the fade is set in the box's own coordinates, which run from -0.5 to 0.5
    foot = ob.location.z + ob.scale.z * fade.inputs["From Min"].default_value
    top = ob.location.z + ob.scale.z * fade.inputs["From Max"].default_value
    # the box: a cube of size one, scaled
    lo, hi = ob.location - ob.scale / 2, ob.location + ob.scale / 2
    haze_noise(ob, os.path.join(tex_dir, "haze_noise.bytes"))
    eye, forward = frame_ray(0.5, 0.5)
    right = (frame_ray(1.0, 0.5)[1] - frame_ray(0.0, 0.5)[1]).normalized()
    thin = dict(eye=u_vec(eye), right=u_vec(right), forward=u_vec(forward),
                start=round((HAZE_THINS[0] - 0.5) * PLACE_SENSOR / PLACE_LENS, 5),
                end=round((HAZE_THINS[1] - 0.5) * PLACE_SENSOR / PLACE_LENS, 5), rest=HAZE_THINS[2])
    return dict(color=[round(c * AMBIENT_STRENGTH * k, 5) for c, k in zip(AMBIENT, HAZE_SKY_SHARE)],
                scatter=[round(HAZE_DENSITY * c, 7) for c in scatter[:3]],
                density=[round(HAZE_DENSITY * 0.5 * c, 7) for c in scatter[:3]],
                foot=round(foot, 3), top=round(top, 3), box_min=u_vec(lo), box_max=u_vec(hi),
                anisotropy=round(volume.inputs["Anisotropy"].default_value, 3),
                noise=dict(file="haze_noise.bytes", size=list(HAZE_NOISE_SIZE)),
                lamp_glow=HAZE_LAMP_GLOW, thin=thin)


def tree_layout(trees, meshes_dir, exported_meshes):
    """The forest for Unity, where every tree is a LODGroup (HearthfieldFordBuilder.BuildForest): each prototype
    with its three meshes (the prototype, then build_scene.build_tree_lods' LOD1 and cards), its size and the
    height of its middle (the LODGroup's size and reference point, local metres), its height and its trunk's
    radius; the game camera's field of view and Unity's LOD bias, for which the builder works out the LODGroups'
    screen heights, and the distance at which every tree is culled; and every tree as one line of text (thousands
    of them stay readable that way): "prototype first-LOD x y z turn scale trunk near card", in Unity's axes, the
    turn in degrees about the up axis, first-LOD 2 for a tree that is only ever a card (beyond
    build_scene.FAR_REACH), trunk the radius of the capsule one walks into (0 for a tree one cannot reach), near
    and card the distances in metres from the camera at which it switches to LOD1 and to its cards
    (build_scene.tree_switches)."""
    protos, index = [], {}
    for ob in trees:
        me = ob.data
        if me.name in index:
            continue
        index[me.name] = len(protos)
        lods = [me.name, me["lod1"], me["lod2"]]
        for name in lods[1:]:
            if name not in exported_meshes:
                vcount, tris, mats = write_omesh(os.path.join(meshes_dir, name + ".omesh"), bpy.data.objects[name])
                exported_meshes[name] = dict(name=name, verts=vcount, tris=tris, materials=mats)
                print("exported", name, vcount, "verts", tris, "tris")
        protos.append(dict(name=me.name, lods=lods, size=me["tree_size"], mid=me["tree_mid"],
                           height=round(max(v.co.z for v in me.vertices), 4), trunk=me["trunk"]))
    rows = []
    for ob in trees:
        loc, rot, scl = ob.matrix_world.decompose()
        x, y, z = u_vec(loc)
        first = 2 if ob.get("tree_class") == "distant" else 0
        trunk = ob["trunk"] if ob.get("collider") else 0.0
        near, card = ob["lod_at"]
        rows.append("%d %d %.3f %.3f %.3f %.2f %.4f %.3f %.1f %.1f" % (
            index[ob.data.name], first, x, y, z, -math.degrees(rot.to_euler().z), scl.z, trunk, near, card))
    lod = SCENE["tree_lod"]
    return dict(protos=protos, fov=lod["fov"], bias=lod["bias"], cull=lod["cull"], instances=rows)


def used_textures(materials):
    """The textures the Unity scene refers to: the maps of every material that is on a model, and the sky."""
    names = {"sky_pano.png"}
    for name in materials:
        spec = MATSPEC[name]
        names.update(spec[key] for key in ("albedo", "normal", "detail_albedo", "detail_normal") if spec.get(key))
    return sorted(names)


def stamp(layout, folders):
    """A short fingerprint of everything exported. The Unity builder remembers the stamp it built the scene
    from, and offers to rebuild the scene when the files carry another one."""
    h = hashlib.sha1(json.dumps(layout, sort_keys=True).encode("utf-8"))
    for folder, names in folders:
        for name in sorted(names):
            h.update(name.encode("utf-8"))
            with open(os.path.join(folder, name), "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:12]


def trilight(ambient, up):
    """Unity's ambient light (its trilight) on surfaces whose normals have the upward part `up` (any shape):
    the sky colour at the zenith, the equator colour at the horizon and the ground colour at the nadir, each in
    between drawn in a straight line, seen through the surface's cosine lobe. Linear, per red, green, blue."""
    sky, eq, gr = (np.array(ambient[k], dtype=np.float64) for k in ("sky", "equator", "ground"))
    # directions spread evenly over the sphere (a Fibonacci lattice), and the light from each
    n = 20000
    z = 1 - (2 * np.arange(n) + 1) / n
    ring = np.sqrt(1 - z * z)
    turn = np.arange(n) * math.pi * (3 - math.sqrt(5))
    dirs = np.stack([ring * np.cos(turn), ring * np.sin(turn), z], -1)
    sky_light = np.where(z[:, None] >= 0, eq + (sky - eq) * z[:, None], eq + (gr - eq) * -z[:, None])
    table_up = np.linspace(-1, 1, 81)
    table = []
    for u in table_up:
        normal = np.array([math.sqrt(max(0.0, 1 - u * u)), 0.0, u])
        lobe = np.maximum(dirs @ normal, 0)
        table.append((sky_light * lobe[:, None]).sum(0) / lobe.sum())
    table = np.array(table)
    up = np.clip(up, -1, 1)
    return np.stack([np.interp(up, table_up, table[:, c]) for c in range(3)], -1)


def ambient_shares(ambient):
    """For each material, the share of Unity's ambient light that it gets from the ambient in the Blender render
    of the hero view: Blender's diffuse light from the world alone (no lamps, moon, glow, haze, mist, snowfall or
    smoke; bounces included) over Unity's trilight for the same normals, summed over the material's pixels. The
    builder hands it to Unity as the material's occlusion. Returns the shares and the share over the whole
    picture, for materials the hero view hardly shows. Changes the scene, so it comes last."""
    scene = bpy.context.scene
    # build_scene.py hides the parked tree prototypes from rendering, but the shares were measured with them in
    # the scene, and they are measured the same way here so that the export stays as it was. The prototypes make
    # Cycles instance every spruce of the forest: Spruce_Slim and Spruce_Edge have one tree each, and without its
    # prototype such a tree is built into the scene instead, which rounds differently and so changes the noise
    # (four shares move by 0.001 without them).
    protos = bpy.data.collections["TreeProtos"]
    protos.hide_render = False
    for ob in protos.objects:
        ob.hide_render = False
    for ob in bpy.data.objects:
        if ob.type == "LIGHT" or ob.name.startswith("Smoke") or any(c.name == "Atmosphere" for c in ob.users_collection):
            ob.hide_render = True
    names = {}
    for i, mat in enumerate(bpy.data.materials):
        mat.pass_index = i + 1
        names[i + 1] = mat.name
        for node in (mat.node_tree.nodes if mat.node_tree else ()):
            if node.bl_idname == "ShaderNodeEmission":
                node.inputs["Strength"].default_value = 0.0
            elif node.bl_idname == "ShaderNodeBsdfPrincipled":
                node.inputs["Emission Strength"].default_value = 0.0
    layer = scene.view_layers[0]
    for p in ("use_pass_diffuse_direct", "use_pass_diffuse_indirect", "use_pass_normal", "use_pass_material_index",
              "use_pass_z"):
        setattr(layer, p, True)
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = AMBIENT_SHARE_WIDTH, AMBIENT_SHARE_WIDTH * 9 // 16, 100
    r.use_border = False
    r.use_compositing = False
    scene.cycles.samples = AMBIENT_SHARE_SAMPLES
    scene.cycles.use_denoising = False
    st = r.image_settings
    st.media_type = "MULTI_LAYER_IMAGE"
    st.file_format = "OPEN_EXR_MULTILAYER"
    st.color_depth = "32"
    st.exr_codec = "NONE"
    path = os.path.join(bpy.app.tempdir or "/tmp", "hearthfield_ambient.exr")
    r.filepath = path
    bpy.ops.render.render(write_still=True)
    import exr
    passes = exr.read(path)
    os.remove(path)

    def get(name, channels):
        return np.stack([next(v for k, v in passes.items() if k.endswith("." + name + "." + c)) for c in channels], -1)

    light = (get("Diffuse Direct", "RGB") + get("Diffuse Indirect", "RGB")).astype(np.float64)
    normal = get("Normal", "XYZ")
    index = get("Material Index", "X")[..., 0].round().astype(int)
    seen = (get("Depth", "Z")[..., 0] < 1e5) & (np.abs(normal).sum(-1) > 0.5)
    unity = trilight(ambient, normal[..., 2])      # Blender's normals are in world axes, Z up
    shares = {}
    for i in np.unique(index[seen]):
        here = seen & (index == i)
        if i in names and here.sum() >= 30:
            shares[names[i]] = round(float(np.mean(light[here].sum(0) / unity[here].sum(0))), 3)
    typical = round(float(np.mean(light[seen].sum(0) / unity[seen].sum(0))), 3)
    for name in sorted(shares, key=shares.get):
        print("ambient share %-20s %.3f" % (name, shares[name]))
    print("ambient share over the whole picture %.3f" % typical)
    return shares, typical


def main():
    meshes_dir = os.path.join(OUT, "Meshes")
    tex_dir = os.path.join(OUT, "Textures")
    for d in (meshes_dir, tex_dir):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            if f.endswith((".omesh", ".png")):
                os.remove(os.path.join(d, f))

    # The rune stone's carving is finer than its mesh: in Unity the stone keeps its rough face, lumps and
    # grain included, and the carving is drawn on it by the material's detail maps (the "Carving" UV set goes
    # along in the mesh).
    for ob in bpy.data.objects:
        for mod in ob.modifiers:
            if mod.type == "DISPLACE" and mod.name == "Carve":
                mod.show_viewport = False
    bpy.context.view_layer.update()

    links = link_collections()
    exported_meshes = {}
    objects = []
    trees = []
    forest = bpy.data.collections.get("Forest")
    for ob in bpy.data.objects:
        if not exported(ob):
            continue
        key = ob.data.name
        if key not in exported_meshes:
            # instances share mesh data with a prototype; export the prototype's mesh once
            vcount, tris, mats = write_omesh(os.path.join(meshes_dir, key + ".omesh"), ob)
            exported_meshes[key] = dict(name=key, verts=vcount, tris=tris, materials=mats)
            print("exported", key, vcount, "verts", tris, "tris")
        if forest is not None and forest in ob.users_collection and "lod1" in ob.data:
            trees.append(ob)            # the forest goes to Unity as LODGroups (tree_layout), not as objects
            continue
        loc, rot, scl = ob.matrix_world.decompose()
        group = "Mirrors" if ob.name in MIRROR_ONLY else sorted({c.name for c in ob.users_collection} - links)[0]
        entry = dict(name=ob.name, mesh=key, group=group, pos=u_vec(loc), rot=u_quat(rot),
                     scale=[round(scl.x, 5), round(scl.z, 5), round(scl.y, 5)],
                     collider=group in ("Terrain", "Props", "Village", "Blockers") and key not in NO_COLLIDER)
        if "follows_camera" in ob:
            # what stands at infinity (the moon) keeps this offset from the camera: Unity hangs it on the sky
            # dome, which follows the camera
            entry["sky_offset"] = u_vec(ob["follows_camera"])
        if group == BLOCKERS:
            entry.update(render=False, layer=int(ob.get("unity_layer", 0)), box=key == BLOCKER_BOX)
        objects.append(entry)
    sky_dome(os.path.join(meshes_dir, "SkyDome.omesh"))
    forest_layout = tree_layout(trees, meshes_dir, exported_meshes)

    on_models = sorted({m for e in exported_meshes.values() for m in e["materials"] if m in MATSPEC})
    textures = used_textures(on_models)
    for f in textures:
        if f == TREE_ATLAS:
            # drawn by build_scene.py into the scene, not made by texgen.py
            atlas = bpy.data.images[TREE_ATLAS]
            atlas.file_format = "PNG"
            atlas.save(filepath=os.path.join(tex_dir, f), save_copy=True)
        else:
            shutil.copy(os.path.join(HERE, "textures", f), os.path.join(tex_dir, f))
    lights, cookies, groups = export_lights(tex_dir)

    cam = SCENE.camera
    fwd = cam.matrix_world.to_3x3() @ Vector((0, 0, -1))
    up = cam.matrix_world.to_3x3() @ Vector((0, 1, 0))
    sensor_h = cam.data.sensor_width * 9 / 16
    vfov = math.degrees(2 * math.atan(sensor_h / 2 / cam.data.lens))
    player = LAYOUT["player"]
    layout = dict(
        version=1,
        objects=objects,
        trees=forest_layout,
        lights=lights,
        # the things lamps light alone or leave alone, in groups that can share one light layer each
        link_groups=groups,
        camera=dict(pos=u_vec(cam.matrix_world.translation), forward=u_vec(fwd), up=u_vec(up), fov=round(vfov, 3)),
        player=dict(pos=u_vec(player["pos"]), yaw_deg=round(-math.degrees(player["yaw"]), 3)),
        # wrapped in objects because Unity's JsonUtility cannot read nested arrays
        smoke=[dict(p=u_vec(p)) for p in LAYOUT["smoke"]],
        mist=dict(center=u_vec(MIST_CENTER), size=u_vec(MIST_SIZE)),
        # the thinner mist over the pool below the village: strength is its density beside the river mist's
        pool_mist=dict(center=u_vec(POOL_MIST_CENTER), size=u_vec(POOL_MIST_SIZE),
                       strength=round(POOL_MIST_DENSITY / MIST_DENSITY, 3)),
        # the river's centre line within the zone square, from the lake down into the gorge (beyond the square
        # the gorge turns east, out of sight): its two ends give Crest's waves their heading
        river=[dict(p=u_vec((x, y, 0.0))) for x, y in RIVER
               if ZONE_X[0] <= x <= ZONE_X[1] and ZONE_Y[0] <= y <= ZONE_Y[1]],
        # where the river's water is seen from close by: the zone square. Crest's depth cache covers it (the
        # water runs on far beyond it down the gorge, where the depth matters little)
        river_area=dict(center=u_vec(((ZONE_X[0] + ZONE_X[1]) / 2, (ZONE_Y[0] + ZONE_Y[1]) / 2, 0.0)),
                        size=round(max(ZONE_X[1] - ZONE_X[0], ZONE_Y[1] - ZONE_Y[0]) + 20.0, 2)),
        meshes=list(exported_meshes.values()),
        materials=[dict(name=k, **{kk: (vv if vv is not None else ([] if kk == "emission" else ""))
                                   for kk, vv in MATSPEC[k].items()}) for k in on_models],
        exposure=SCENE.view_settings.exposure,
        white_level=list(SCENE.view_settings.curve_mapping.white_level),
        sky_strength=SCENE.world.node_tree.nodes["Background"].inputs["Strength"].default_value,
        # what mirrors see of the sky's strength (glossy rays in the Blender world)
        water_sky=WATER_SKY,
        # all values are linear and before exposure, like the Blender render; Unity applies the same exposure
        fog=haze_layout(tex_dir),
        ambient=dict(sky=[c * AMBIENT_STRENGTH for c in AMBIENT], equator=[c * AMBIENT_STRENGTH * 0.8 for c in AMBIENT],
                     ground=[c * AMBIENT_STRENGTH * 0.35 for c in AMBIENT]),
        bloom=dict(threshold=BLOOM_THRESHOLD, strength=BLOOM_STRENGTH),
    )
    shares, typical = ambient_shares(layout["ambient"])
    # the trees' cards are never in a Blender render: they stand for whole crowns, whose snow is most of what
    # shows of them, so they take the snow's share
    shares.setdefault("SpruceCards", shares.get("SpruceSnow", typical))
    for m in layout["materials"]:
        m["ambient_share"] = shares.get(m["name"], typical)
    layout["stamp"] = stamp(layout, ((tex_dir, textures + cookies + ["haze_noise.bytes"]),
                                     (meshes_dir, [m + ".omesh" for m in exported_meshes] + ["SkyDome.omesh"])))
    with open(os.path.join(OUT, "hearthfield_ford.json"), "w") as fh:
        json.dump(layout, fh, indent=1)
    print("wrote layout with", len(objects), "objects,", len(trees), "trees,", len(exported_meshes), "meshes,",
          len(lights), "lights,", len(textures), "textures,", len(cookies), "cookies, stamp", layout["stamp"])


main()
