"""Summer broadleaf trees (style sheet: broad canopies of clustered, painted leaf masses on thick trunks): a trunk with
a limb to each leaf mass, the masses as lumpy spheres in the painted foliage, and clumps of leaves on cards round
their edges. The forest stands where the winter builder's plan puts it (W.forest_plan), thinned towards the
village and the farmland, as broadleaf kinds."""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector, noise

import build_scene as W
from materials import MATS

PROTO_H = 12.0          # every prototype is built this tall; instances are scaled to their plan's height
HILL_WOOD = 7.0         # north of the river, ground this many metres up is wooded hillside, not farmland


def _tube(bm, uv, a, b, r0, r1, segs=8):
    axis = (b - a)
    q = axis.to_track_quat("Z", "Y")
    rings = []
    for k, (p, r) in enumerate(((a, r0), (b, r1))):
        ring = []
        for i in range(segs):
            t = 2 * math.pi * i / segs
            ring.append(bm.verts.new(p + q @ Vector((math.cos(t) * r, math.sin(t) * r, 0.0))))
        rings.append(ring)
    faces = []
    for i in range(segs):
        j = (i + 1) % segs
        f = bm.faces.new((rings[0][i], rings[0][j], rings[1][j], rings[1][i]))
        f.material_index = 0
        f.smooth = True
        for loop, (u, v) in zip(f.loops, ((i / segs, 0), ((i + 1) / segs, 0), ((i + 1) / segs, 1), (i / segs, 1))):
            loop[uv].uv = (u, v * axis.length / (2 * math.pi * r0))
        faces.append(f)
    return faces


def broadleaf(name, seed, spread=0.6, clumps=11, cards=9, trunk=0.45, flat=0.8, subs=6):
    """One tree, PROTO_H tall: spread is the crown's width as a share of the height, trunk where it forks. Each leaf
    mass is a cluster: a core and subs smaller puffs heaped on its upper, outer side, so that the crown reads as
    clumps of leaves with dark hollows between them (the "shade" colour attribute: dark deep in the crown and on
    the undersides, light on the outer, upper puffs), and leaf cards on the puffs break its outline."""
    rng = random.Random(seed)
    h = PROTO_H
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    shade = bm.verts.layers.float_color.new("shade")
    # "cn": the normal the leaves are shaded with, half the puff's own and half the crown's as a whole, stored as
    # a colour (n + 1) / 2, so that every puff and its cards shade together as one soft clump
    cn = bm.verts.layers.float_color.new("cn")
    r0 = 0.03 * h + 0.06
    top = Vector((rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), h * trunk))
    for f in _tube(bm, uv, Vector((0, 0, -0.4)), top, r0 * 1.15, r0 * 0.75, 10):
        for v in f.verts:
            v[shade] = (0.5, 0.5, 0.5, 1.0)
            v[cn] = (0.5, 0.5, 1.0, 1.0)
    cz, rx, rz = h * 0.64, h * spread * 0.5, h * 0.24
    masses = [(Vector((0, 0, h * 0.86 - h * 0.12)), h * 0.2)]
    for i in range(clumps - 1):
        a = 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / (clumps - 1)
        e = rng.uniform(-0.55, 0.75)
        rr = rng.uniform(0.6, 1.0) * math.sqrt(max(0.15, 1 - e * e))
        masses.append((Vector((math.cos(a) * rx * rr, math.sin(a) * rx * rr, cz + e * rz)), h * rng.uniform(0.14, 0.2)))
    for c, s in masses[1:]:
        mid = top.lerp(c, 0.55) + Vector((0, 0, h * 0.04))
        for f in _tube(bm, uv, top, mid, r0 * 0.6, r0 * 0.38, 6) + _tube(bm, uv, mid, c, r0 * 0.38, r0 * 0.15, 5):
            for v in f.verts:
                v[shade] = (0.5, 0.5, 0.5, 1.0)
                v[cn] = (0.5, 0.5, 1.0, 1.0)
    ph = Vector((seed * 7.1, seed * 3.3, 0))
    ext = Vector((rx + h * 0.2, rx + h * 0.2, rz + h * 0.2))
    centre = Vector((0, 0, cz))

    def soft(p, own):
        rel = p - centre
        whole = Vector((rel.x / ext.x, rel.y / ext.y, rel.z / ext.z)).normalized()
        nn = (own.normalized() * 0.5 + whole * 0.5 + Vector((0, 0, 0.15))).normalized()
        return (nn.x * 0.5 + 0.5, nn.y * 0.5 + 0.5, nn.z * 0.5 + 0.5, 1.0)

    def puff(c, s, subdiv):
        res = bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=s, matrix=Matrix.Translation(c),
                                         calc_uvs=True)
        for v in res["verts"]:
            d = (v.co - c).normalized()
            k = 1.0 + 0.13 * noise.noise(v.co * 1.3 + ph) + 0.05 * noise.noise(v.co * 3.4 + ph)
            v.co = c + d * s * k
            v.co.z = c.z + (v.co.z - c.z) * flat
            rel = v.co - centre
            out = min(1.15, Vector((rel.x / ext.x, rel.y / ext.y, rel.z / ext.z)).length)
            g = max(0.12, min(1.0, 0.1 + 0.62 * out + 0.28 * d.z))
            v[shade] = (g, g, g, 1.0)
            v[cn] = soft(v.co, d)
        for f in {f for v in res["verts"] for f in v.link_faces}:
            f.material_index = 1
            f.smooth = True

    tips = []
    for c, s in masses:
        puff(c, s * 0.8, 2)
        out = Vector((c.x, c.y, 0.0))
        out = out.normalized() if out.length > 1e-3 else Vector((0, 0, 0))
        for k in range(subs):
            a = 2 * math.pi * (k + rng.uniform(-0.25, 0.25)) / subs
            e = rng.uniform(-0.15, 1.0)
            d = (Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))) + out * 0.55).normalized()
            sc = c + d * s * 0.62
            ss = s * rng.uniform(0.42, 0.58)
            puff(sc, ss, 2)
            tips.append((sc, ss, d))
    # leaf cards round every puff, most facing out of it and some across it, so that the crown's surface and its
    # outline are leaves rather than a smooth skin
    for sc, ss, d0 in tips:
        for k in range(cards):
            d = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1) + 0.35)) + d0 * 0.8
            d = d.normalized()
            p = sc + d * ss * rng.uniform(0.8, 1.0)
            p.z = sc.z + (p.z - sc.z) * flat
            nrm = d if k % 3 else Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 0.6))).normalized()
            q = nrm.to_track_quat("Z", "Y") @ Matrix.Rotation(rng.uniform(0, 6.28), 3, "Z").to_quaternion()
            w = ss * rng.uniform(0.55, 0.8)
            vs = [bm.verts.new(p + q @ Vector((x * w, y * w, 0))) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            rel = p - centre
            g = max(0.35, min(1.0, 0.25 + 0.55 * Vector((rel.x / ext.x, rel.y / ext.y, rel.z / ext.z)).length
                              + 0.2 * d.z))
            for v in vs:
                v[shade] = (g, g, g, 1.0)
                v[cn] = soft(p, d)
            f = bm.faces.new(vs)
            f.material_index = 2
            for loop, t in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
                loop[uv].uv = t
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in (MATS["bark"], MATS["foliage"], MATS["leafcard"]):
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    W.coll("TreeProtos").objects.link(ob)
    ob.location = (0, -900 - seed * 25, 0)
    ob.hide_render = True
    print("tree %s: %d faces" % (name, len(me.polygons)))
    return ob


def forest():
    """The winter plan's trees, as broadleaves, fewer of them north of the lane (the village and the farmland
    beyond it, as the summer target shows) and round the houses."""
    protos = [broadleaf("Oak_A", 1, spread=0.75, clumps=12), broadleaf("Oak_B", 2, spread=0.7, clumps=11),
              broadleaf("Ash_A", 3, spread=0.5, clumps=9, trunk=0.5), broadleaf("Birch_A", 4, spread=0.38, clumps=7,
                                                                             trunk=0.55, flat=0.9)]
    young = broadleaf("Young_A", 5, spread=0.6, clumps=6, cards=7, trunk=0.3)
    probe = W.TerrainProbe()
    plan = W.forest_plan(probe, W.OpenGround())
    rng = random.Random(4242)
    kept = hill = 0
    village = Vector((16.0, 42.0))
    for name, x, y, h, rot, cls, walk in plan:
        p = Vector((x, y))
        near_village = (p - village).length
        # the forest of the south bank stays; north of the river the village and the farmland on the benches
        # beyond it are open, with a tree here and there
        keep = 0.7 if y < 5 else (0.03 if near_village < 160 else (0.07 if near_village < 380 else 0.3))
        if y >= 5 and near_village > 55 and W.ground_height(x, y) > HILL_WOOD:
            keep = max(keep, 0.5)
            hill += 1
        if rng.random() > keep:
            continue
        if any((Vector((hh["x"], hh["y"])) - p).length < max(hh["W"], hh["D"]) / 2 + 6.0 for hh in W.HOUSES):
            continue
        if name == "Spruce_Young":
            proto, hh = young, h * 0.9
        else:
            proto = protos[int(abs(x * 13.7 + y * 7.3)) % len(protos)]
            hh = h * rng.uniform(0.62, 0.8)
        s = hh / PROTO_H
        W.instance(proto, (x, y, W.ground_height(x, y) - 0.25), rot, s, coll_name="Forest")
        kept += 1
    print("summer forest: %d of %d planned trees (%d planned on the wooded hills)" % (kept, len(plan), hill))
    hill_wood(protos + [young])
    frame = broadleaf("Oak_Wide", 6, spread=0.95, clumps=14, trunk=0.58, flat=0.75)
    hero_trees(protos + [young, frame])
    return protos + [young, frame]


HILL = ((35.0, 230.0), (40.0, 240.0))    # the box (x, y ranges) of the hill north-east of the village
HILL_SPACING = 8.5


def hill_wood(protos):
    """Broadleaf wood on the hill north-east of the village where its ground rises over HILL_WOOD metres, from
    a fixed seed: a tree every HILL_SPACING metres or so, none on a lane or by a house."""
    rng = random.Random(911)
    (x0, x1), (y0, y1) = HILL
    n = 0
    x = x0
    while x < x1:
        y = y0
        while y < y1:
            px, py = x + rng.uniform(-0.45, 0.45) * HILL_SPACING, y + rng.uniform(-0.45, 0.45) * HILL_SPACING
            y += HILL_SPACING
            g = W.ground_height(px, py)
            if g < HILL_WOOD or rng.random() < 0.18:
                continue
            import models
            if models.lane_distance(px, py) < 4.0 or any(
                    (Vector((h["x"], h["y"])) - Vector((px, py))).length < max(h["W"], h["D"]) / 2 + 6 for h in W.HOUSES):
                continue
            proto = protos[rng.randrange(len(protos))]
            W.instance(proto, (px, py, g - 0.25), rng.uniform(0, 6.28), rng.uniform(9.0, 15.0) / PROTO_H,
                       coll_name="Forest")
            n += 1
        x += HILL_SPACING
    print("hill wood: %d trees" % n)


# big trees where the summer target shows them: (name, where, height, prototype). Their feet are hidden in the
# target, so those round the houses stand a few metres behind a house as the camera sees it: (house, metres behind,
# metres to the right); the oak that frames the top left stands just outside the picture's left edge, on the bank,
# and the one on the right edge where the target shows its foot
HERO = [("Oak_Frame", ("edge", -0.08, 16.0), 15.0, 5), ("Bush_Corner", ("edge", -0.03, 10.5), 3.2, 4), ("Ash_Right", (0.985, 0.40), 13.0, 2),
        ("Oak_Inn", ("LongHouse", 9.0, 9.0), 16.0, 1), ("Oak_Cottages", ("LongHouse", 9.0, -6.0), 11.0, 1),
        ("Oak_Pool", ("PoolHouse", 8.0, 0.0), 10.0, 0), ("Birch_Hut", ("PoolHut", 7.0, 3.0), 9.0, 3),
        ("Oak_Back", ("BackHouse", 8.0, 2.0), 11.0, 0)]


def hero_trees(protos):
    import models
    eye, _ = models.view_ray(0.5, 0.5)
    for name, where, h, k in HERO:
        if where[0] == "edge":
            # at the picture's edge: where[1] across it (fx), where[2] metres out from the camera
            _, ray = models.view_ray(where[1], 0.5)
            p = eye.xy + Vector((ray.x, ray.y)).normalized() * where[2]
        elif where[0] == "near":
            # beside the camera, out of the picture: where[1] metres ahead of it, where[2] metres to its left
            _, fwd = models.view_ray(0.5, 0.5)
            ahead = Vector((fwd.x, fwd.y)).normalized()
            p = eye.xy + ahead * where[1] - Vector((ahead.y, -ahead.x)) * where[2]
        elif isinstance(where[0], str):
            hh = next(x for x in W.HOUSES if x["name"] == where[0])
            c = Vector((hh["x"], hh["y"]))
            away = (c - eye.xy).normalized()
            p = c + away * where[1] + Vector((away.y, -away.x)) * where[2]
        else:
            p = models.on_ground(*where).xy
        if models.lane_distance(p.x, p.y) < 2.5 or any(
                (Vector((hh["x"], hh["y"])) - p).length < max(hh["W"], hh["D"]) / 2 + 2.5 for hh in W.HOUSES):
            print("hero tree %s would stand in a lane or a house at (%.1f, %.1f): left out" % (name, p.x, p.y))
            continue
        ob = W.instance(protos[k], (p.x, p.y, W.ground_height(p.x, p.y) - 0.3), (p.x * 0.7) % 6.28, h / PROTO_H,
                        coll_name="Forest")
        ob.name = name
        print("hero tree %s at (%.1f, %.1f), %.0f m, ground %.2f" % (name, p.x, p.y, h, W.ground_height(p.x, p.y)))
