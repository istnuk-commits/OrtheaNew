"""Grass tufts, wild flowers and reeds on cut-out cards (style sheet: flowers along the lanes, the walls and the
water's edge, lupins and daisies in patches, reeds in the shallows), scattered over the village meadows and the
bank below the landing from a fixed seed, so that every view and the game see the same plants. The plants are
painted by paint.py (tuft, daisy, lupin, buttercup, reed); each kind is one mesh of crossed cards."""
import math
import random

import bmesh
import bpy
from mathutils import Vector, noise

import build_scene as W
import land
import materials
import models

# kind: (texture, width and height in metres, crossed cards)
KINDS = {"tuft": ("tuft.png", 0.6, 0.5, 2), "daisy": ("daisy.png", 0.7, 0.55, 2), "lupin": ("lupin.png", 0.7, 1.1, 2),
         "buttercup": ("buttercup.png", 0.65, 0.5, 2), "reed": ("reed.png", 0.8, 1.6, 3)}
CENTRE, RADIUS = Vector((12.0, 38.0)), 62.0     # the meadows round the village and the bank below the landing
SPACING = 0.85          # metres between the scatter's candidate spots
LANE_CLEAR = 1.7        # metres from a lane's middle that stay bare (the lanes are 3 m wide)
SEED = 77


def meadow():
    rng = random.Random(SEED)
    houses = [(Vector((h["x"], h["y"])), max(h["W"], h["D"]) / 2 + 0.5) for h in W.HOUSES]
    props = [(Vector(i["pos"][:2]), 0.9) for i in W.LAYOUT["instances"]
             if i["proto"].startswith("Tripo_") and i["proto"] not in ("Tripo_inn", "Tripo_cottage", "Tripo_fisher_cottage")]
    spots = {k: [] for k in KINDS}
    n = int(2 * RADIUS / SPACING)
    for i in range(n):
        for j in range(n):
            x = CENTRE.x - RADIUS + (i + rng.random()) * SPACING
            y = CENTRE.y - RADIUS + (j + rng.random()) * SPACING
            p = Vector((x, y))
            if (p - CENTRE).length > RADIUS:
                continue
            g = W.ground_height(x, y)
            wet = g - W.WATER_LEVEL
            if wet < -0.45:
                continue
            lane = models.lane_distance(x, y)
            if lane < LANE_CLEAR:
                continue
            house = min((p - c).length - r for c, r in houses)
            if house < 0 or any((p - c).length < r for c, r in props):
                continue
            r = rng.random()
            on_bank = land.bank_distance(x, y) > 0.0
            if wet < 0.2 and on_bank:
                continue                    # the trodden bank below the landing has no reeds
            if wet < 0.2:
                # reeds in clumps in the shallows and at the water's edge
                clump = noise.noise(Vector((x * 0.12, y * 0.12, 9.1)))
                kind = "reed" if clump > 0.15 and r < 0.7 else None
            else:
                # thick along the lanes' edges, the water's edge and the walls of the houses, thin on the open lawn
                edge = max(0.0, 1.0 - (lane - LANE_CLEAR) / 2.2, 1.0 - (wet - 0.2) / 0.8, 1.0 - house / 2.5,
                           0.8 if on_bank else 0.0)
                if rng.random() > 0.08 + 0.75 * edge:
                    continue
                patch_a = noise.noise(Vector((x * 0.09, y * 0.09, 1.7)))
                patch_b = noise.noise(Vector((x * 0.07, y * 0.07, 5.3)))
                if patch_b > 0.15 and r < 0.5:
                    kind = "lupin"
                elif patch_a > 0.0 and r < 0.6:
                    kind = "daisy"
                elif r < 0.3:
                    kind = "buttercup"
                else:
                    kind = "tuft"
            if kind:
                spots[kind].append((x, y, g))
    for kind, pts in spots.items():
        cards(kind, pts, rng)
    print("meadow: " + ", ".join("%d %s" % (len(v), k) for k, v in spots.items()))


def cards(kind, pts, rng):
    tex, w, h, planes = KINDS[kind]
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    for x, y, g in pts:
        s = rng.uniform(0.75, 1.3)
        a0 = rng.uniform(0, math.pi)
        z = g - 0.04
        for k in range(planes):
            a = a0 + math.pi * k / planes
            dx, dy = math.cos(a) * w * s / 2, math.sin(a) * w * s / 2
            vs = [bm.verts.new(v) for v in ((x - dx, y - dy, z), (x + dx, y + dy, z), (x + dx, y + dy, z + h * s),
                                            (x - dx, y - dy, z + h * s))]
            f = bm.faces.new(vs)
            for loop, t in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
                loop[uv].uv = t
    me = bpy.data.meshes.new("Meadow_" + kind)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(materials.cutout("Summer" + kind.title(), tex))
    ob = bpy.data.objects.new("Meadow_" + kind.title(), me)
    ob.visible_shadow = False           # small plants cast no shadows (as Unity's detail meshes don't)
    W.coll("Meadow").objects.link(ob)
    return ob
