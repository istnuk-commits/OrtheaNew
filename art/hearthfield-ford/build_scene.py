"""Builds the Hearthfield Ford mood scene in Blender.

    python build_scene.py --textures textures --render out.png [--res 960] [--samples 64] [--save scene.blend]

Runs inside Blender's Python (the `bpy` module, or `blender -b -P build_scene.py -- ...`).
Every model is real geometry with UVs and image-texture materials, so the same
assets export unchanged to Unity (see export_unity.py). Units are metres, Z up;
the camera looks along +Y towards the village on the far bank.
"""
import argparse
import json
import math
import os
import random
import sys

import bpy  # noqa: E402  (must come before bmesh/mathutils when running as the bpy module)
import bmesh
from mathutils import Euler, Matrix, Vector, noise

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tilevariants  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument("--textures", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures"))
ap.add_argument("--render", default=None)
ap.add_argument("--res", type=int, default=960)
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--save", default=None)
ap.add_argument("--plan", action="store_true", help="render a top-down plan view for layout work")
ap.add_argument("--layout", default=None, help="write the instance layout JSON used by the Unity builder")
ap.add_argument("--plain-tiles", action="store_true",
                help="repeat one tile everywhere instead of mixing the versions from the tile sheets (for comparison)")
ARGS = ap.parse_args(argv)
TEX = os.path.abspath(ARGS.textures)

random.seed(7)

# tile sheets made by tileset.py: several versions of a tile that fit next to each other in any order
TILESETS = {}
if os.path.exists(os.path.join(TEX, "tilesets.json")) and not ARGS.plain_tiles:
    with open(os.path.join(TEX, "tilesets.json")) as _fh:
        TILESETS = json.load(_fh)

# ============================================================== scene reset
bpy.ops.wm.read_factory_settings(use_empty=True)
SCENE = bpy.context.scene
COLL = {}


def coll(name):
    if name not in COLL:
        c = bpy.data.collections.new(name)
        SCENE.collection.children.link(c)
        COLL[name] = c
    return COLL[name]


# ============================================================== materials
# One spec per material. export_unity.py writes the same specs to JSON so the
# Unity builder creates matching materials.
MATSPEC = {}
_MATS = {}


def image(name, color=True):
    key = ("img", name)
    if key in _MATS:
        return _MATS[key]
    img = bpy.data.images.load(os.path.join(TEX, name), check_existing=True)
    if not color:
        img.colorspace_settings.name = "Non-Color"
    _MATS[key] = img
    return img


def tile_cells(mat):
    """Tile cells per UV unit of a material that mixes tile versions; 0 for a plain repeating texture."""
    spec = MATSPEC.get(mat.name) if mat is not None else None
    sheet = spec.get("tiles") if spec else None
    return sheet["cells"] if sheet else 0


def material(name, albedo=None, normal=None, tint=(1, 1, 1), rough=0.8, metal=0.0, normal_strength=1.0,
             emission=None, emission_strength=0.0, alpha=False, transmission=0.0, ior=1.45, spec=0.5,
             rough_map=None, coat=0.0, tiles=None, tile_seed=0):
    """tiles names a tile sheet from tileset.py ("snow", "granite", ...). The material then mixes the
    sheet's versions of the tile instead of repeating albedo/normal, which stay as the fallback for a
    texture folder without sheets."""
    if name in _MATS:
        return _MATS[name]
    sheet = TILESETS.get(tiles) if tiles else None
    if sheet:
        albedo, normal = sheet["albedo"], sheet.get("normal")
    MATSPEC[name] = dict(albedo=albedo, normal=normal, tint=list(tint), rough=rough, metal=metal,
                         normal_strength=normal_strength, emission=list(emission) if emission else None,
                         emission_strength=emission_strength, alpha=alpha, transmission=transmission,
                         tiles=dict(cols=sheet["cols"], rows=sheet["rows"], cells=sheet["cells"], seed=tile_seed)
                         if sheet else None)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Specular IOR Level"].default_value = spec
    if coat:
        bsdf.inputs["Coat Weight"].default_value = coat
    uv = nodes.new("ShaderNodeUVMap")
    uv_out = uv.outputs["UV"]
    if sheet:
        pick = nodes.new("ShaderNodeGroup")
        pick.node_tree = tilevariants.uv_node_group()
        for label, value in (("Cols", sheet["cols"]), ("Rows", sheet["rows"]), ("Cells", sheet["cells"]), ("Seed", tile_seed)):
            pick.inputs[label].default_value = value
        links.new(uv.outputs["UV"], pick.inputs["UV"])
        uv_out = pick.outputs["UV"]
    if albedo:
        t = nodes.new("ShaderNodeTexImage")
        t.image = image(albedo)
        links.new(uv_out, t.inputs["Vector"])
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        links.new(t.outputs["Color"], mix.inputs[6])
        mix.inputs[7].default_value = (*tint, 1)
        links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        if alpha:
            links.new(t.outputs["Alpha"], bsdf.inputs["Alpha"])
    else:
        bsdf.inputs["Base Color"].default_value = (*tint, 1)
    if normal:
        tn = nodes.new("ShaderNodeTexImage")
        tn.image = image(normal, color=False)
        links.new(uv_out, tn.inputs["Vector"])
        nm = nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal_strength
        links.new(tn.outputs["Color"], nm.inputs["Color"])
        links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if rough_map:
        tr = nodes.new("ShaderNodeTexImage")
        tr.image = image(rough_map, color=False)
        links.new(uv.outputs["UV"], tr.inputs["Vector"])     # a plain texture, not a tile sheet
        links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
        if albedo and not alpha:
            links.new(mix.outputs[2], bsdf.inputs["Emission Color"])
    if transmission:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    _MATS[name] = m
    return m


def lin(hexstr):
    """sRGB hex -> linear RGB tuple."""
    h = hexstr.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


M = {}


def build_materials():
    # tiles="..." mixes several versions of the tile (see tileset.py); the named textures are the fallback
    M["snow"] = material("Snow", "astra_snow_albedo.png", "astra_snow_normal.png", tint=(0.03, 0.058, 0.21), rough=0.6,
                         normal_strength=0.6, rough_map=None, spec=0.35, tiles="snow")
    M["snowfar"] = material("SnowVillage", "astra_snow_albedo.png", "astra_snow_normal.png", tint=(0.15, 0.105, 0.12),
                            rough=0.6, normal_strength=0.6, spec=0.35, tiles="snow")
    M["snowcap"] = material("SnowCap", "astra_snow_albedo.png", "astra_snow_normal.png", tint=lin("5a6a9a"), rough=0.55,
                            normal_strength=0.4, spec=0.35, tiles="snow")
    M["logwall"] = material("TarredLog", "astra_log_albedo.png", "astra_log_normal.png", tint=(0.42, 0.36, 0.3), rough=0.8,
                            normal_strength=1.0, tiles="log")
    M["logend"] = material("LogEnd", "endgrain_albedo.png", None, tint=lin("7a6a5c"), rough=0.85, tiles="endgrain")
    M["roof"] = material("RoofThatch", "astra_roofsnow_albedo.png", "astra_roofsnow_normal.png", tint=lin("6a78a4"), rough=0.7,
                         normal_strength=1.0, tiles="roofsnow")
    M["bark"] = material("Bark", "astra_bark_albedo.png", "astra_bark_normal.png", tint=(0.53, 0.46, 0.35), rough=0.9,
                         tiles="bark")
    M["firewood"] = material("Firewood", "astra_bark_albedo.png", "astra_bark_normal.png", tint=(0.28, 0.21, 0.14), rough=0.9,
                             tiles="bark")
    M["planks"] = material("Planks", "planks_albedo.png", "planks_normal.png", tint=lin("a89a8a"), rough=0.85)
    M["darkwood"] = material("DarkWood", "planks_albedo.png", "planks_normal.png", tint=lin("5e4c3e"), rough=0.8)
    M["stone"] = material("Stone", "astra_granite_albedo.png", "astra_granite_normal.png", tint=lin("a5a39d"), rough=0.85,
                          normal_strength=1.2, tiles="granite")
    M["wallstone"] = material("WallStone", "astra_granite_albedo.png", "astra_granite_normal.png", tint=(0.85, 0.85, 0.95),
                              rough=0.85, normal_strength=1.4, tiles="granite")
    M["runestone"] = material("RuneStone", "astra_granite_albedo.png", "astra_granite_normal.png", tint=(0.026, 0.019, 0.016), rough=0.85,
                              normal_strength=1.4)
    M["wetstone"] = material("WetStone", "astra_granite_albedo.png", "astra_granite_normal.png", tint=lin("4a5262"), rough=0.35,
                             normal_strength=1.0, tiles="granite")
    M["wool"] = material("CloakWool", "wool_albedo.png", "wool_normal.png", tint=lin("1a1c24"), rough=0.95, spec=0.04)
    M["fur"] = material("FurTrim", "fur_albedo.png", "fur_normal.png", tint=(0.12, 0.11, 0.1), rough=1.0, spec=0.05)
    M["leather"] = material("Leather", "wool_albedo.png", "wool_normal.png", tint=lin("2a1d15"), rough=0.6, spec=0.2)
    M["skin"] = material("Skin", None, None, tint=lin("3a2c24"), rough=0.6, spec=0.1)
    M["hair"] = material("Hair", "fur_albedo.png", None, tint=lin("0e0c0b"), rough=0.7, spec=0.04)
    M["iron"] = material("Iron", None, None, tint=lin("2a2a2c"), rough=0.45, metal=1.0)
    M["steel"] = material("Steel", None, None, tint=lin("b9bec4"), rough=0.22, metal=1.0)
    M["ice"] = material("Ice", "ice_albedo.png", "ice_normal.png", tint=lin("5a7f9a"), rough=0.3,
                        transmission=0.45, ior=1.31, normal_strength=0.8, emission=lin("8fe0ff"), emission_strength=0.04)
    M["iceshelf"] = material("IceShelf", "ice_albedo.png", "ice_normal.png", tint=lin("2c4a5c"), rough=0.15,
                             transmission=0.5, ior=1.31, normal_strength=0.8)
    M["water"] = material("RiverWater", None, "water_normal.png", tint=lin("1c3040"), rough=0.04, spec=0.8, emission=lin("1a3a5c"), emission_strength=0.7,
                          normal_strength=0.35)
    M["window"] = material("WindowGlow", "window_albedo.png", None, tint=(1, 1, 1), rough=0.4,
                           emission=lin("ffb35c"), emission_strength=45.0)
    M["flame"] = material("LanternFlame", None, None, tint=lin("ffcc77"), emission=lin("ffb049"),
                          emission_strength=60.0)
    M["glass"] = material("LanternGlass", None, None, tint=lin("ffd9a0"), rough=0.1, transmission=0.9,
                          emission=lin("ffae4a"), emission_strength=3.0)
    M["needles"] = material("SpruceNeedles", "spruce_branch.png", None, tint=lin("3e5044"), rough=0.8, alpha=True)
    M["needlesnow"] = material("SpruceSnow", "spruce_snow.png", None, tint=(1, 1, 1), rough=0.6, alpha=True)
    M["mountain"] = material("MountainSnow", "snow_albedo.png", "stone_normal.png", tint=lin("6a7498"), rough=0.8,
                             normal_strength=0.5)
    M["moon"] = material("Moon", "moon.png", None, tint=(1, 1, 1), emission=lin("fff4dc"), emission_strength=8.0,
                         alpha=True)
    M["snowflake"] = material("Snowflake", None, None, tint=(1, 1, 1), emission=lin("dfe8ff"),
                              emission_strength=0.08)


# ============================================================== mesh building helpers
_UV_SEQ = [0]


def uv_rng():
    """Random numbers for UV offsets. They come from their own sequence, so adding or removing an
    offset never changes where anything in the scene is placed."""
    _UV_SEQ[0] += 1
    return random.Random(7919 * _UV_SEQ[0])


class Builder:
    """Accumulates geometry into one bmesh with per-face materials and UVs."""

    def __init__(self):
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")
        self.mats = []
        # every object starts its box-mapped UVs a whole number of tiles away from the others, so two
        # houses built from the same code still get different tile versions on their roofs and stones
        r = uv_rng()
        self.uv_off = (r.randrange(64), r.randrange(64))

    def mi(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def finish(self, name, collection="Props", loc=(0, 0, 0), rot=(0, 0, 0), smooth=True, scale=(1, 1, 1)):
        me = bpy.data.meshes.new(name)
        self.bm.normal_update()
        self.bm.to_mesh(me)
        self.bm.free()
        for m in self.mats:
            me.materials.append(m)
        if smooth:
            me.shade_smooth()
        ob = bpy.data.objects.new(name, me)
        ob.location = loc
        ob.rotation_euler = rot
        ob.scale = scale
        coll(collection).objects.link(ob)
        return ob

    # -- primitives ---------------------------------------------------------
    def cylinder(self, p0, p1, r0, r1=None, segs=12, side=None, cap=None, tile=1.0, jitter=0.0, seed=0,
                 rings=1, face=None):
        """face: for a lying log whose side texture is a picture of a log seen from the side (a course
        of a log wall). The picture is laid on both sides of the log from its top line down to its
        bottom line, the way a slide falls on a wall, so the moss gaps at the picture's edges end up
        where the logs touch. face is the length of log that one picture covers, in metres. It only
        applies to materials that mix tile versions; others keep the plain wrap-around mapping."""
        r1 = r0 if r1 is None else r1
        p0 = Vector(p0)
        p1 = Vector(p1)
        axis = p1 - p0
        length = axis.length
        z = axis.normalized()
        x = z.orthogonal().normalized()
        around = (2 * math.pi * r0) / tile
        u0 = v0 = 0.0
        cells = tile_cells(side)
        face = face if cells and abs(z.z) < 0.9 else None
        if cells:
            # a material that mixes tile versions: the texture closes around the log on a cell border,
            # and every log starts in a different cell and at a different place along its length
            around = max(1, round(around * cells)) / cells
            start = uv_rng()
            u0 = float(start.randrange(64))
            v0 = start.randrange(64) + start.random()
        if face:
            x = (Vector((0, 0, 1)) - z * z.z).normalized()     # the first corner is the top line of the log
            tile = face
        y = z.cross(x)
        rng = random.Random(seed)
        ring_verts = []
        for k in range(rings + 1):
            t = k / rings
            r = r0 + (r1 - r0) * t
            c = p0 + axis * t
            ring = []
            for i in range(segs):
                a = 2 * math.pi * i / segs
                rr = r * (1 + jitter * (rng.random() - 0.5))
                ring.append(self.bm.verts.new(c + (x * math.cos(a) + y * math.sin(a)) * rr))
            ring_verts.append(ring)
        sm = self.mi(side)
        for k in range(rings):
            for i in range(segs):
                j = (i + 1) % segs
                f = self.bm.faces.new((ring_verts[k][i], ring_verts[k][j], ring_verts[k + 1][j], ring_verts[k + 1][i]))
                f.material_index = sm
                back = 1.0 if (i + 0.5) / segs >= 0.5 else 0.0      # the far side shows the next tile cell
                for loop, (ii, kk) in zip(f.loops, ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))):
                    if face:
                        u = u0 + back + 0.5 * (1 - math.cos(2 * math.pi * ii / segs))   # 0 at the top, 1 at the bottom
                    else:
                        u = u0 + ii / segs * around
                    loop[self.uv].uv = (u, v0 + kk / rings * length / tile)
        if cap is not None:
            cm = self.mi(cap)
            for k, flip in ((0, True), (rings, False)):
                ring = ring_verts[k]
                f = self.bm.faces.new(list(reversed(ring)) if flip else ring)
                f.material_index = cm
                f.smooth = False
                ou = ov = turn = 0.0
                if tile_cells(cap):
                    # a material that mixes tile versions: every log end shows another version, turned another way
                    end = uv_rng()
                    ou, ov, turn = float(end.randrange(64)), float(end.randrange(64)), end.random() * 2 * math.pi
                for loop in f.loops:
                    i = ring.index(loop.vert)
                    a = 2 * math.pi * i / segs + turn
                    loop[self.uv].uv = (ou + 0.5 + 0.48 * math.cos(a), ov + 0.5 + 0.48 * math.sin(a))
        return ring_verts

    def box(self, center, size, mat, rot=(0, 0, 0), tile=1.0, bevel=0.0):
        mat_i = self.mi(mat)
        before = set(self.bm.faces)
        res = bmesh.ops.create_cube(self.bm, size=1.0)
        verts = res["verts"]
        R = Euler(rot).to_matrix().to_4x4()
        Mx = Matrix.Translation(Vector(center)) @ R @ Matrix.Diagonal((*size, 1))
        bmesh.ops.transform(self.bm, matrix=Mx, verts=verts)
        if bevel > 0:
            edges = list({e for v in verts for e in v.link_edges})
            bmesh.ops.bevel(self.bm, geom=verts + edges, offset=bevel, segments=2, affect="EDGES", profile=0.5)
        faces = [f for f in self.bm.faces if f not in before]
        verts = list({v for f in faces for v in f.verts})
        for f in faces:
            f.material_index = mat_i
        box_uv(self.bm, self.uv, faces, tile, self.uv_off)
        return verts

    def blob(self, center, radii, mat, subdiv=3, rough=0.15, seed=0, flat_bottom=False, tile=1.0, nscale=1.6):
        """Displaced ico-sphere: rocks, snow heaps, snow caps."""
        mat_i = self.mi(mat)
        res = bmesh.ops.create_icosphere(self.bm, subdivisions=subdiv, radius=1.0)
        verts = res["verts"]
        off = Vector((seed * 13.1, seed * 7.7, seed * 3.3))
        for v in verts:
            n = v.co.normalized()
            d = 1 + rough * noise.noise(n * nscale + off) + rough * 0.4 * noise.noise(n * nscale * 3 + off)
            co = Vector((n.x * radii[0], n.y * radii[1], n.z * radii[2])) * d
            if flat_bottom and co.z < 0:
                co.z *= 0.15
            v.co = co + Vector(center)
        faces = list({f for v in verts for f in v.link_faces})
        for f in faces:
            f.material_index = mat_i
        box_uv(self.bm, self.uv, faces, tile, self.uv_off)
        return verts

    def quad_strip(self, pts, widths, normals, mat, v_len=None, tile_u=1.0):
        """A ribbon through pts (list of Vector), width per point, side direction per point. UV u across, v along."""
        mat_i = self.mi(mat)
        left = []
        right = []
        for p, w, s in zip(pts, widths, normals):
            left.append(self.bm.verts.new(p - s * w * 0.5))
            right.append(self.bm.verts.new(p + s * w * 0.5))
        n = len(pts)
        for i in range(n - 1):
            f = self.bm.faces.new((left[i], right[i], right[i + 1], left[i + 1]))
            f.material_index = mat_i
            v0 = i / (n - 1)
            v1 = (i + 1) / (n - 1)
            uvs = ((0, v0), (1, v0), (1, v1), (0, v1))
            for loop, uv in zip(f.loops, uvs):
                loop[self.uv].uv = uv
        return left, right


def box_uv(bm, uvl, faces, tile=1.0, off=(0, 0)):
    for f in faces:
        n = f.normal if f.normal.length > 0 else Vector((0, 0, 1))
        ax = max(range(3), key=lambda i: abs(n[i]))
        for loop in f.loops:
            c = loop.vert.co
            if ax == 0:
                uv = (c.y, c.z)
            elif ax == 1:
                uv = (c.x, c.z)
            else:
                uv = (c.x, c.y)
            loop[uvl].uv = (uv[0] / tile + off[0], uv[1] / tile + off[1])


# ============================================================== terrain
RIVER = [(-70, 44), (-40, 37), (-14, 31), (2, 24), (9, 14), (15, 4), (23, -10), (30, -22)]


def river_info(x, y):
    """Distance to the river centreline and the parameter along it (0 lake end .. 1 downstream)."""
    best = (1e9, 0.0, 0.0)
    total = len(RIVER) - 1
    for i in range(total):
        ax, ay = RIVER[i]
        bx, by = RIVER[i + 1]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
        px, py = ax + dx * t, ay + dy * t
        d = math.hypot(x - px, y - py)
        side = (dx * (y - ay) - dy * (x - ax))
        if d < best[0]:
            best = (d, (i + t) / total, side)
    return best


NEAR_BULGE = 3.5


def river_half_width(s, near=False):
    # widening downstream; on the near (camera) side the water swings in towards the path
    w = 3.5 + 9.0 * s ** 1.2 + 0.6 * math.sin(s * 11)
    if not near:
        # the village bank pushes out into the river below the houses
        w -= 5.6 * smoothstep(0.36, 0.48, s) * (1 - smoothstep(0.62, 0.72, s))
    if near:
        w += NEAR_BULGE * smoothstep(0.4, 0.58, s) * (1 - 0.85 * smoothstep(0.6, 0.7, s))
    return w


def ground_height(x, y):
    d, s, side = river_info(x, y)
    w = river_half_width(s, near=side <= 0)
    base = 0.3 + 0.18 * noise.noise(Vector((x * 0.08, y * 0.08, 0.3))) + 0.08 * noise.noise(Vector((x * 0.4, y * 0.4, 1.7)))
    if -12 < x < 16 and -8 < y < 20:
        base += 0.05 * noise.noise(Vector((x * 1.3, y * 1.3, 2.2))) + 0.02 * noise.noise(Vector((x * 4.0, y * 4.0, 3.1)))
        base -= footprints(x, y)
    # far bank (left of the flow direction) rises to the village shelf and the forest hill
    far = side > 0
    if far:
        # a raised snow shelf held by the dry-stone wall, then the gentle rise to the forest
        base += 1.9 * smoothstep(w - 0.7, w + 0.3, d) + 0.35 * smoothstep(w + 0.3, w + 4.0, d) + 0.4 * smoothstep(w + 9, w + 26, d)
        base += (max(0.0, (y - 58)) * 0.22 + max(0.0, (y - 85)) * 0.25) * smoothstep(8, 40, x)
    else:
        base += max(0.0, (y - 28)) * 0.25 * smoothstep(-6, -16, x)
        base += max(0.0, -x - 9) * 0.12
    bank = smoothstep(w - 1.2, w - 0.4, d) if far else smoothstep(w - 3.0, w + 2.5, d)
    bed = -1.4 + 0.3 * noise.noise(Vector((x * 0.2, y * 0.2, 4)))
    return bed * (1 - bank) + base * bank


def river_frame(s):
    """Point and unit tangent on the centreline at parameter s (0..1)."""
    total = len(RIVER) - 1
    f = max(0.0, min(0.999999, s)) * total
    i = int(f)
    t = f - i
    a = Vector((*RIVER[i], 0))
    b = Vector((*RIVER[i + 1], 0))
    return a.lerp(b, t), (b - a).normalized()


def bank(s, inset=0.0, near=True):
    """Point on the near (camera) or far (village) bank; inset > 0 moves it into the water."""
    p, tg = river_frame(s)
    right = Vector((tg.y, -tg.x, 0))  # right of the flow = near bank
    n = right if near else -right
    q = p + n * (river_half_width(s, near) - inset)
    return q


FOOTPRINTS = []


def _make_footprints():
    rng = random.Random(4)
    # a meandering trail that comes up from behind the camera to the wanderer, plus an older one to the stone
    for (x0, y0, x1, y1, n) in ((0.4, -7.0, -0.75, 2.6, 22), (-1.6, -6.0, -2.6, 5.4, 22), (-0.2, 2.8, 2.4, 6.6, 9)):
        for i in range(n):
            t = i / (n - 1)
            x = x0 + (x1 - x0) * t + 0.25 * math.sin(t * 5)
            y = y0 + (y1 - y0) * t
            side = 0.13 if i % 2 else -0.13
            ang = math.atan2(y1 - y0, x1 - x0)
            FOOTPRINTS.append((x + side * math.sin(ang), y - side * math.cos(ang), ang, rng.uniform(0.05, 0.08)))


def footprints(x, y):
    if not FOOTPRINTS:
        _make_footprints()
    dmax = 0.0
    for (fx, fy, ang, depth) in FOOTPRINTS:
        dx = x - fx
        dy = y - fy
        if dx * dx + dy * dy > 0.25:
            continue
        u = dx * math.cos(ang) + dy * math.sin(ang)
        v = -dx * math.sin(ang) + dy * math.cos(ang)
        r = (u / 0.16) ** 2 + (v / 0.07) ** 2
        if r < 1:
            dmax = max(dmax, depth * (1 - r))
    return dmax


def smoothstep(a, b, x):
    if a == b:
        return 1.0 if x >= b else 0.0
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def build_terrain():
    b = Builder()
    mi = b.mi(M["snow"])
    mi_far = b.mi(M["snowfar"])
    # denser near the camera; three nested grids keep the vert count sane
    regions = [((-14, 18), (-4, 26), 0.25), ((-60, 70), (-25, 160), 1.5)]
    # single grid with non-uniform spacing
    xs = sorted(set([round(-80 + i * 1.6, 3) for i in range(101)] + [round(-14 + i * 0.12, 3) for i in range(268)]))
    ys = sorted(set([round(-25 + i * 1.6, 3) for i in range(141)] + [round(-8 + i * 0.12, 3) for i in range(160)] + [round(11.2 + i * 0.25, 3) for i in range(60)]))
    xs = [x for x in xs if -80 <= x <= 80]
    ys = [y for y in ys if -25 <= y <= 200]
    grid = []
    for y in ys:
        row = []
        for x in xs:
            row.append(b.bm.verts.new((x, y, ground_height(x, y))))
        grid.append(row)
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            f = b.bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            cx, cy = xs[i], ys[j]
            # the village bank catches the warm village light: a less saturated snow there
            f.material_index = mi_far if (river_info(cx, cy)[2] > 0 and cy > 6) else mi
            for loop in f.loops:
                c = loop.vert.co
                loop[b.uv].uv = (c.x / 3.0, c.y / 3.0)
    return b.finish("Terrain", "Terrain")


def build_water():
    b = Builder()
    mi = b.mi(M["water"])
    v = [b.bm.verts.new(p) for p in ((-80, -25, -0.05), (80, -25, -0.05), (80, 200, -0.05), (-80, 200, -0.05))]
    f = b.bm.faces.new(v)
    f.material_index = mi
    for loop in f.loops:
        c = loop.vert.co
        # ripples are compressed along the view direction so lights stretch into long vertical streaks
        loop[b.uv].uv = (c.x / 12, c.y / 2.5)
    return b.finish("RiverWater", "Terrain", smooth=False)


# ============================================================== props near the camera
def build_runestone():
    b = Builder()
    mi = b.mi(M["runestone"])
    # tapered, slightly leaning slab, built from stacked rings so it can be carved
    rings = 28
    segs = 24
    H = 3.0
    verts = []
    for k in range(rings + 1):
        t = k / rings
        w = 0.68 * (1 - 0.25 * t) * (1 - 0.6 * max(0, t - 0.82) / 0.18)
        dth = 0.30 * (1 - 0.15 * t)
        ring = []
        for i in range(segs):
            a = 2 * math.pi * i / segs
            # superellipse cross section
            cx = math.copysign(abs(math.cos(a)) ** 0.6, math.cos(a)) * w
            cy = math.copysign(abs(math.sin(a)) ** 0.6, math.sin(a)) * dth
            nz = noise.noise(Vector((cx * 2, cy * 2, t * 3)))
            co = Vector((cx * (1 + 0.06 * nz), cy * (1 + 0.06 * nz), t * H + 0.05 * nz))
            co.x += 0.08 * t * t  # lean
            ring.append(b.bm.verts.new(co))
        verts.append(ring)
    for k in range(rings):
        for i in range(segs):
            j = (i + 1) % segs
            f = b.bm.faces.new((verts[k][i], verts[k][j], verts[k + 1][j], verts[k + 1][i]))
            f.material_index = mi
    top = b.bm.faces.new(verts[-1])
    top.material_index = mi
    bmesh.ops.recalc_face_normals(b.bm, faces=b.bm.faces)
    # UVs: front face (towards -Y, the camera) gets the carving texture space 0..1
    faces = list(b.bm.faces)
    for f in faces:
        for loop in f.loops:
            c = loop.vert.co
            loop[b.uv].uv = (c.x / 1.1 + 0.5, c.z / H)
    ob = b.finish("RuneStone", "Props")
    # carve the serpent knot into the front with a displacement driven by the runes mask
    sub = ob.modifiers.new("Subdiv", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 3
    tex = bpy.data.textures.new("RunesMask", "IMAGE")
    tex.image = image("runes_mask.png", color=False)
    tex.extension = "CLIP"
    disp = ob.modifiers.new("Carve", "DISPLACE")
    disp.texture = tex
    disp.texture_coords = "UV"
    disp.strength = -0.035
    disp.mid_level = 0.0
    vg = ob.vertex_groups.new(name="front")
    me = ob.data
    for v in me.vertices:
        if v.normal.y < -0.5:
            vg.add([v.index], 1.0, "REPLACE")
    disp.vertex_group = "front"
    # darker grooves: add the mask as a second image multiplied into the stone colour
    m = M["runestone"]
    nt = m.node_tree
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = image("runes_mask.png", color=False)
    t.extension = "CLIP"
    uvn = [n for n in nt.nodes if n.type == "UVMAP"][0]
    nt.links.new(uvn.outputs["UV"], t.inputs["Vector"])
    bsdf = nt.nodes["Principled BSDF"]
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MIX"
    src = bsdf.inputs["Base Color"].links[0].from_socket
    nt.links.new(src, mix.inputs[6])
    mix.inputs[7].default_value = (*lin("2a2018"), 1)
    nt.links.new(t.outputs["Color"], mix.inputs["Factor"])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    MATSPEC["RuneStone"]["detail_mask"] = "runes_mask.png"
    return ob


def build_lantern(pos):
    """Iron bracket from the stone plus a hanging lantern. pos = bracket root on the stone's side."""
    b = Builder()
    p = Vector(pos)
    tip = p + Vector((0.62, -0.04, 0.02))
    b.cylinder(p, tip, 0.022, segs=8, side=M["iron"], cap=M["iron"])
    # scroll under the arm
    prev = p + Vector((0.05, -0.02, -0.02))
    for i in range(1, 13):
        a = i / 12 * math.pi * 1.6
        q = p + Vector((0.05 + 0.25 * (1 - math.cos(a * 0.7)), -0.02, -0.02 - 0.18 * math.sin(a)))
        b.cylinder(prev, q, 0.012, segs=6, side=M["iron"])
        prev = q
    # curl at the tip
    prev = tip
    for i in range(1, 10):
        a = i / 9 * math.pi * 1.5
        q = tip + Vector((0.07 * math.sin(a), 0, 0.07 * (1 - math.cos(a))))
        b.cylinder(prev, q, 0.014, segs=6, side=M["iron"])
        prev = q
    hook = tip + Vector((-0.06, 0, 0))
    lt = hook + Vector((0, 0, -0.38))  # lantern top
    b.cylinder(hook, lt + Vector((0, 0, 0.05)), 0.008, segs=6, side=M["iron"])
    # ring
    for i in range(10):
        a0 = i / 10 * 2 * math.pi
        a1 = (i + 1) / 10 * 2 * math.pi
        c = lt + Vector((0, 0, 0.08))
        b.cylinder(c + Vector((0.045 * math.cos(a0), 0, 0.045 * math.sin(a0))),
                   c + Vector((0.045 * math.cos(a1), 0, 0.045 * math.sin(a1))), 0.007, segs=5, side=M["iron"])
    # roof cone and base
    b.cylinder(lt, lt + Vector((0, 0, 0.06)), 0.12, 0.03, segs=8, side=M["iron"], cap=M["iron"])
    b.cylinder(lt + Vector((0, 0, -0.02)), lt, 0.12, 0.12, segs=8, side=M["iron"], cap=M["iron"])
    base = lt + Vector((0, 0, -0.32))
    b.cylinder(base + Vector((0, 0, -0.03)), base, 0.10, 0.11, segs=8, side=M["iron"], cap=M["iron"])
    # glass body and posts
    b.cylinder(base, lt + Vector((0, 0, -0.02)), 0.085, 0.1, segs=8, side=M["glass"], cap=None)
    for i in range(4):
        a = i / 4 * 2 * math.pi + math.pi / 4
        b.cylinder(base + Vector((0.1 * math.cos(a), 0.1 * math.sin(a), 0)),
                   lt + Vector((0.11 * math.cos(a), 0.11 * math.sin(a), -0.02)), 0.009, segs=5, side=M["iron"])
    # flame
    b.blob(base + Vector((0, 0, 0.12)), (0.025, 0.025, 0.05), M["flame"], subdiv=2, rough=0.05)
    b.cylinder(base, base + Vector((0, 0, 0.07)), 0.022, segs=8, side=M["snowcap"], cap=M["snowcap"])
    # swing the bracket forward so the lantern hangs in front of the carved face
    swing = Matrix.Translation(p) @ Matrix.Rotation(-0.75, 4, "Z") @ Matrix.Translation(-p)
    bmesh.ops.transform(b.bm, matrix=swing, verts=list(b.bm.verts))
    ob = b.finish("Lantern", "Props")
    ob.visible_shadow = False  # the candle light must pass through the glass and cage
    light_pos = swing @ (base + Vector((0, 0, 0.13)))
    return ob, light_pos


def build_woodpile(origin, rows=6, cols=8, length=1.05):
    b = Builder()
    o = Vector(origin)
    rng = random.Random(3)
    r = 0.058
    rows, cols, length = rows + 6, cols + 9, length * 0.8
    for k in range(rows):
        n = cols - (k % 2)
        for i in range(n):
            if k == rows - 1 and i in (0, n - 1):
                continue
            rr = r * rng.uniform(0.82, 1.12)
            x = (i + (k % 2) * 0.5) * 2 * r * 0.98
            z = r + k * 2 * r * 0.86
            yj = rng.uniform(-0.06, 0.06)
            p0 = o + Vector((x, -length / 2 + yj, z))
            p1 = o + Vector((x, length / 2 + yj, z))
            b.cylinder(p0, p1, rr, segs=10, side=M["firewood"], cap=M["logend"], tile=0.8, jitter=0.12,
                       seed=k * 31 + i)
    # snow along the top
    w = cols * 2 * r
    top = r + (rows - 1) * 2 * r * 0.86 + r
    for i in range(5):
        b.blob(o + Vector((w * (i + 0.5) / 5, 0, top + 0.02)), (w / 5 * 0.62, length * 0.42, 0.075), M["snowcap"],
               subdiv=3, rough=0.2, seed=40 + i, flat_bottom=True)
    # a skirt of snow at the base
    b.blob(o + Vector((w / 2, -0.1, 0)), (w * 0.62, length * 0.7, 0.18), M["snowcap"], subdiv=3, rough=0.2, seed=50,
           flat_bottom=True)
    return b.finish("Woodpile", "Props")


def build_fence(points, height=1.15, seed=0):
    b = Builder()
    rng = random.Random(seed)
    pts = [Vector(p) for p in points]
    for p in pts:
        top = p + Vector((rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), height + rng.uniform(-0.05, 0.1)))
        b.cylinder(p + Vector((0, 0, -0.3)), top, 0.07, 0.06, segs=8, side=M["bark"], cap=M["logend"], tile=0.6)
        b.blob(top + Vector((0, 0, 0.03)), (0.08, 0.08, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=rng.randint(0, 99))
    for a, c in zip(pts[:-1], pts[1:]):
        for h in (0.35, 0.68, 1.0):
            z0 = Vector((0, 0, h * height + rng.uniform(-0.05, 0.05)))
            z1 = Vector((0, 0, h * height + rng.uniform(-0.05, 0.05)))
            d = (c - a).normalized() * 0.12
            b.cylinder(a + z0 - d, c + z1 + d, 0.045, segs=7, side=M["planks"], cap=M["logend"], tile=0.8, jitter=0.15,
                       seed=rng.randint(0, 999))
            mid = (a + c) / 2 + (z0 + z1) / 2 + Vector((0, 0, 0.045))
            L = (c - a).length
            ang = math.atan2((c - a).y, (c - a).x)
            vs = b.blob(Vector((0, 0, 0)), (L * 0.5, 0.06, 0.035), M["snowcap"], subdiv=2, rough=0.25,
                        seed=rng.randint(0, 99), flat_bottom=True)
            R = Matrix.Translation(mid) @ Matrix.Rotation(ang, 4, "Z")
            bmesh.ops.transform(b.bm, matrix=R, verts=vs)
    return b.finish("Fence_%d" % seed, "Props")


def build_stepping_stones(path):
    b = Builder()
    rng = random.Random(11)
    for i, (x, y, s) in enumerate(path):
        rx = s * rng.uniform(0.9, 1.15)
        ry = s * rng.uniform(0.7, 0.9)
        rot = rng.uniform(-0.4, 0.4)
        vs = b.box((0, 0, -0.1), (rx * 2.1, ry * 1.5, 1.05), M["wetstone"], tile=0.7, bevel=0.09)
        off = Vector((i * 3.1, i * 1.7, 0))
        for v in vs:
            v.co += Vector((0.05 * noise.noise(v.co * 3 + off), 0.05 * noise.noise(v.co * 3 + off + Vector((5, 0, 0))),
                            0.04 * noise.noise(v.co * 3 + off + Vector((0, 9, 0)))))
        R = Matrix.Translation((x, y, 0.0)) @ Matrix.Rotation(rot, 4, "Z") @ Matrix.Rotation(rng.uniform(-0.06, 0.06), 4, "X")
        bmesh.ops.transform(b.bm, matrix=R, verts=vs)
        if True:
            # every block carries an irregular crust of snow, as in the reference shot
            cap = b.blob((rng.uniform(-0.1, 0.1) * rx, 0, 0), (rx * rng.uniform(0.75, 1.0), ry * rng.uniform(0.55, 0.75), 0.06),
                         M["snowcap"], subdiv=3, rough=0.45, seed=80 + i,
                         flat_bottom=True)
            bmesh.ops.transform(b.bm, matrix=Matrix.Translation((x + 0.1, y, 0.44)) @ Matrix.Rotation(rot, 4, "Z"),
                                verts=cap)
    return b.finish("SteppingStones", "Props")


def build_bridge():
    """The broken log bridge between the stepping stones and the far bank."""
    b = Builder()
    rng = random.Random(21)
    # intact far end: deck of logs on two stringers, posts in the water
    a = Vector((8.0, 15.2, 0.0))
    c = Vector((14.5, 19.5, 0.0))
    d = (c - a).normalized()
    side = Vector((-d.y, d.x, 0))
    for k in (-1, 1):
        b.cylinder(a + side * 0.9 * k + Vector((0, 0, 0.55)), c + side * 0.9 * k + Vector((0, 0, 0.9)), 0.13,
                   segs=10, side=M["bark"], cap=M["logend"], tile=0.8, jitter=0.1, seed=k + 5)
    n = 22
    for i in range(n):
        t = i / (n - 1)
        p = a.lerp(c, t) + Vector((0, 0, 0.72 + 0.35 * t))
        if t < 0.25 and rng.random() < 0.6:
            continue
        b.cylinder(p - side * 1.25, p + side * 1.25, 0.09, segs=8, side=M["planks"], cap=M["logend"], tile=0.8,
                   jitter=0.12, seed=100 + i)
    for t in (0.05, 0.4, 0.75):
        p = a.lerp(c, t)
        for k in (-1, 1):
            q = p + side * 1.0 * k
            b.cylinder(q + Vector((0, 0, -1.2)), q + Vector((rng.uniform(-0.1, 0.1), 0, 1.1 + rng.uniform(0, 0.4))),
                       0.1, segs=8, side=M["bark"], cap=M["logend"], tile=0.8, jitter=0.1, seed=200 + int(t * 10) + k)
    # collapsed near end: tilted logs and planks in the current
    wreck = [((5.2, 12.6, -0.6), (8.6, 15.0, 0.75)), ((6.0, 11.8, -0.4), (9.2, 13.4, 0.55)),
             ((6.8, 10.5, -0.2), (10.4, 13.8, 1.3)), ((4.6, 13.8, -0.3), (7.4, 14.6, 0.45)),
             ((7.6, 9.6, 0.05), (11.6, 10.6, 0.25)), ((9.0, 11.0, -0.3), (12.4, 15.6, 0.9)),
             ((10.8, 9.4, -0.2), (13.2, 12.6, 1.1))]
    for i in range(16):
        cx = rng.uniform(6.0, 12.5)
        cy = rng.uniform(9.5, 14.5)
        ang = rng.uniform(0, math.pi)
        L = rng.uniform(1.6, 3.8)
        dz = rng.uniform(-0.3, 0.9)
        d = Vector((math.cos(ang), math.sin(ang), 0)) * L / 2
        wreck.append(((cx - d.x, cy - d.y, rng.uniform(-0.3, 0.2)), (cx + d.x, cy + d.y, dz)))
    for i, (p0, p1) in enumerate(wreck):
        b.cylinder(p0, p1, rng.uniform(0.1, 0.16), segs=10, side=M["bark"], cap=M["logend"], tile=0.8, jitter=0.12,
                   seed=300 + i)
        mid = (Vector(p0) + Vector(p1)) / 2
        if mid.z > 0.1:
            vs = b.blob((0, 0, 0), ((Vector(p1) - Vector(p0)).length * 0.35, 0.09, 0.05), M["snowcap"], subdiv=2,
                        rough=0.2, seed=320 + i, flat_bottom=True)
            dd = Vector(p1) - Vector(p0)
            R = Matrix.Translation(mid + Vector((0, 0, 0.11))) @ Matrix.Rotation(math.atan2(dd.y, dd.x), 4, "Z") @ \
                Matrix.Rotation(-math.atan2(dd.z, dd.xy.length), 4, "Y")
            bmesh.ops.transform(b.bm, matrix=R, verts=vs)
    # broken posts sticking up
    for i, (x, y, h) in enumerate([(7.2, 11.4, 1.1), (9.6, 12.2, 1.5), (11.8, 11.0, 0.9), (13.6, 10.8, 1.7),
                                   (6.2, 14.4, 0.8)]):
        b.cylinder((x, y, -1.0), (x + rng.uniform(-0.15, 0.15), y, h), 0.09, segs=8, side=M["bark"], cap=M["logend"],
                   tile=0.8, seed=400 + i)
    return b.finish("BrokenBridge", "Props")


def build_ice_shards(path, count=150):
    b = Builder()
    rng = random.Random(31)
    pts = [Vector((p[0], p[1], 0.02)) for p in path]
    segs = list(zip(pts[:-1], pts[1:]))
    total = sum((q - p).length for p, q in segs)
    for i in range(count):
        s = rng.random() * total
        for p, q in segs:
            L = (q - p).length
            if s <= L:
                base = p.lerp(q, s / L)
                tangent = (q - p).normalized()
                break
            s -= L
        out = Vector((tangent.y, -tangent.x, 0))  # towards the water
        base = base + out * rng.uniform(-0.25, 0.3) + Vector((0, 0, 0.0))
        size = 0.85 * math.exp(rng.gauss(0.0, 0.45))
        mi = b.mi(M["ice"])
        if rng.random() < 0.0:
            # a broken plate of shelf ice: an irregular slab lying almost flat, a few tipped up
            mi = b.mi(M["iceshelf"])
            k = rng.randint(5, 7)
            r0 = rng.uniform(0.14, 0.3) * size
            th = rng.uniform(0.06, 0.14)
            tipped = rng.random() < 0.15
            R = (Euler((0, 0, rng.uniform(0, 6.28))).to_matrix() @
                 Euler((rng.uniform(-0.12, 0.12) + (rng.uniform(0.4, 0.9) if tipped else 0.0), rng.uniform(-0.12, 0.12), 0)).to_matrix())
            angs = sorted(rng.uniform(0, 2 * math.pi) for _ in range(k))
            prof = [(r0 * rng.uniform(0.55, 1.0) * math.cos(a), r0 * rng.uniform(0.55, 1.0) * math.sin(a)) for a in angs]
            c0 = base + Vector((0, 0, rng.uniform(-0.02, 0.04)))
            top = [b.bm.verts.new(c0 + R @ Vector((x, y, th))) for x, y in prof]
            bot = [b.bm.verts.new(c0 + R @ Vector((x * 0.96, y * 0.96, 0))) for x, y in prof]
            for f in (b.bm.faces.new(top), b.bm.faces.new(list(reversed(bot)))):
                f.material_index = mi
            for j in range(k):
                f = b.bm.faces.new((bot[j], bot[(j + 1) % k], top[(j + 1) % k], top[j]))
                f.material_index = mi
            continue
        else:
            # low ragged crest of frozen spray
            h = min(0.5, rng.uniform(0.18, 0.4) * size)
            w = rng.uniform(0.1, 0.28) * size
            lean = rng.uniform(0.25, 0.7)
        tilt = Euler((0, 0, math.atan2(out.y, out.x))).to_matrix() @ Euler((0, lean, 0)).to_matrix() @ Euler((0, 0, rng.uniform(0, 6.28))).to_matrix()
        tilt = tilt.to_euler()
        mi = b.mi(M["ice"])
        k = rng.choice((3, 4))
        R = tilt.to_matrix()
        ring = [b.bm.verts.new(base + R @ Vector((w * math.cos(a), w * 0.3 * math.sin(a), 0)))
                for a in [2 * math.pi * j / k + rng.uniform(-0.3, 0.3) for j in range(k)]]
        tip = b.bm.verts.new(base + R @ Vector((rng.uniform(-w * 0.6, w * 0.6), 0, h)))
        for j in range(k):
            f = b.bm.faces.new((ring[j], ring[(j + 1) % k], tip))
            f.material_index = mi
        f = b.bm.faces.new(list(reversed(ring)))
        f.material_index = mi
    # one continuous jagged crest of frozen spray riding the edge of the shelf
    mi = b.mi(M["ice"])
    fine = []
    for p, q in segs:
        n = max(2, int((q - p).length / 0.09))
        fine += [p.lerp(q, j / n) for j in range(n)]
    prev = None
    for j, c in enumerate(fine):
        k = min(j + 1, len(fine) - 1)
        tg = (fine[k] - fine[max(j - 1, 0)]).normalized()
        out = Vector((tg.y, -tg.x, 0))
        h = 0.16 + 0.3 * abs(noise.noise(Vector((j * 0.17, 0.5, 0.0)))) + (rng.uniform(0.1, 0.35) if rng.random() < 0.3 else 0.0)
        base = c + out * 0.45
        wob = out * (0.18 * noise.noise(Vector((j * 0.33, 3.0, 0.0))))
        ring = (b.bm.verts.new(base + wob - out * rng.uniform(0.16, 0.3)), b.bm.verts.new(base + wob + out * rng.uniform(0.14, 0.28)),
                b.bm.verts.new(base + wob + out * rng.uniform(-0.1, 0.16) + Vector((0, 0, h))))
        if prev is not None:
            for a0, a1 in ((0, 2), (2, 1), (1, 0)):
                b.bm.faces.new((prev[a0], ring[a0], ring[a1], prev[a1])).material_index = mi
        prev = ring
    # two tall splash fins, as in the reference shot
    for fx, fy, fh in ((2.61, 2.09, 0.75), (3.41, 0.08, 0.6)):
        mi = b.mi(M["ice"])
        base = Vector((fx, fy, 0.0))
        for j in range(5):
            R = (Euler((0, 0, rng.uniform(0, 6.28))).to_matrix() @ Euler((0, rng.uniform(-0.35, 0.35), 0)).to_matrix())
            w = rng.uniform(0.08, 0.16)
            h = fh * rng.uniform(0.5, 1.0)
            o = Vector((rng.uniform(-0.25, 0.25), rng.uniform(-0.2, 0.2), 0))
            ring = [b.bm.verts.new(base + o + R @ Vector((w * math.cos(a), w * 0.35 * math.sin(a), 0)))
                    for a in (0.0, 2.1, 4.2)]
            tip = b.bm.verts.new(base + o + R @ Vector((rng.uniform(-w, w), 0, h)))
            for k in range(3):
                b.bm.faces.new((ring[k], ring[(k + 1) % 3], tip)).material_index = mi
            b.bm.faces.new(list(reversed(ring))).material_index = mi
    # a shelf of rim ice along the bank (left out: the reference shows open dark water up to the crest)
    for p, q in segs[:0]:
        L = (q - p).length
        n = max(2, int(L / 0.6))
        for j in range(n):
            c = p.lerp(q, (j + 0.5) / n)
            tangent = (q - p).normalized()
            out = Vector((tangent.y, -tangent.x, 0))
            vs = b.blob((0, 0, 0), (L / n * 0.75, rng.uniform(0.3, 0.45), 0.04), M["iceshelf"], subdiv=2, rough=0.3,
                        seed=500 + j)
            R = Matrix.Translation(c + out * 0.5 + Vector((0, 0, 0.02))) @ Matrix.Rotation(math.atan2(tangent.y, tangent.x), 4, "Z")
            bmesh.ops.transform(b.bm, matrix=R, verts=vs)
    bmesh.ops.recalc_face_normals(b.bm, faces=b.bm.faces)
    faces = list(b.bm.faces)
    box_uv(b.bm, b.uv, faces, 0.8)
    return b.finish("IceShards", "Props", smooth=False)


def build_rocks(spots):
    b = Builder()
    for i, (x, y, z, s) in enumerate(spots):
        b.blob((x, y, z), (s, s * 0.8, s * 0.55), M["wetstone"], subdiv=3, rough=0.3, seed=600 + i)
        if s < 0.25:
            continue  # small stones stay bare and dark
        b.blob((x, y + 0.05, z + s * 0.5), (s * 0.55, s * 0.42, s * 0.1), M["snowcap"], subdiv=3, rough=0.4,
               seed=650 + i, flat_bottom=True)
    return b.finish("BankRocks", "Props")


# ============================================================== the player character (seen from behind)
def build_character(pos, yaw):
    b = Builder()
    # boots and legs
    for sx in (-0.11, 0.11):
        b.cylinder((sx, 0.02, 0.0), (sx, 0.0, 0.42), 0.075, 0.07, segs=10, side=M["leather"], cap=M["leather"])
        b.blob((sx, 0.06, 0.04), (0.07, 0.13, 0.05), M["leather"], subdiv=2, rough=0.05)
    # cloak: lathed, flared, with folds and a ragged hem
    segs = 48
    rings = 18
    cloak_rings = []
    for k in range(rings + 1):
        t = k / rings
        z = 0.32 + t * 1.18
        r = 0.46 - 0.24 * t ** 0.8
        ring = []
        for i in range(segs):
            a = 2 * math.pi * i / segs
            fold = 1 + 0.07 * math.sin(a * 11 + 0.5) * (1 - t) + 0.03 * math.sin(a * 23) * (1 - t)
            hem = 0.0
            if k == 0:
                hem = 0.05 * noise.noise(Vector((math.cos(a) * 3, math.sin(a) * 3, 0.5)))
            sx = 1.25 if t > 0.75 else 1.0 + 0.25 * t / 0.75
            co = Vector((math.cos(a) * r * fold * sx, math.sin(a) * r * fold * 0.82, z + hem))
            # opening at the front (+Y side faces away from camera)
            ring.append(b.bm.verts.new(co))
        cloak_rings.append(ring)
    mi = b.mi(M["wool"])
    for k in range(rings):
        for i in range(segs):
            j = (i + 1) % segs
            a = 2 * math.pi * (i + 0.5) / segs
            if math.sin(a) > 0.93 and k < rings - 3:
                continue  # front slit
            f = b.bm.faces.new((cloak_rings[k][i], cloak_rings[k][j], cloak_rings[k + 1][j], cloak_rings[k + 1][i]))
            f.material_index = mi
            for loop, (ii, kk) in zip(f.loops, ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))):
                loop[b.uv].uv = (ii / segs * 3, kk / rings * 1.5)
    # shoulders cap
    top = b.bm.faces.new(cloak_rings[-1])
    top.material_index = mi
    # fur collar and gathered hood
    for i in range(16):
        a = 2 * math.pi * i / 16
        b.blob((0.2 * math.cos(a), 0.15 * math.sin(a) - 0.01, 1.47 + 0.02 * math.sin(a * 3)), (0.09, 0.08, 0.07), M["fur"],
               subdiv=2, rough=0.35, seed=700 + i)
    b.blob((0, -0.12, 1.42), (0.2, 0.09, 0.13), M["wool"], subdiv=3, rough=0.12, seed=720)  # hood bunched at the back
    # head
    b.blob((0, 0.02, 1.66), (0.1, 0.11, 0.125), M["skin"], subdiv=3, rough=0.03, seed=730)
    b.blob((0, -0.012, 1.675), (0.118, 0.124, 0.128), M["hair"], subdiv=3, rough=0.3, seed=731, nscale=3.0)
    # hood thrown back onto the shoulders
    b.blob((0, -0.1, 1.5), (0.17, 0.11, 0.11), M["wool"], subdiv=3, rough=0.25, seed=732)
    b.cylinder((0, 0.01, 1.48), (0, 0.01, 1.58), 0.05, segs=8, side=M["skin"])
    # right arm out of the cloak
    b.cylinder((0.27, 0.02, 1.38), (0.33, 0.06, 1.0), 0.06, 0.05, segs=10, side=M["wool"], cap=M["wool"])
    b.cylinder((0.33, 0.06, 1.0), (0.34, 0.12, 0.8), 0.045, 0.04, segs=10, side=M["leather"], cap=M["leather"])
    b.blob((0.34, 0.13, 0.76), (0.035, 0.03, 0.05), M["leather"], subdiv=2, rough=0.1)
    # sword across the back: hilt over the right shoulder, blade down to the left
    hilt_top = Vector((0.26, -0.27, 1.86))
    guard = Vector((0.16, -0.26, 1.62))
    tip = Vector((-0.24, -0.2, 0.7))
    b.blob(hilt_top, (0.03, 0.03, 0.03), M["iron"], subdiv=2, rough=0.05)
    b.cylinder(hilt_top, guard, 0.018, segs=8, side=M["leather"])
    gd = (guard - hilt_top).normalized()
    gx = gd.cross(Vector((0, 1, 0))).normalized()
    b.cylinder(guard - gx * 0.1, guard + gx * 0.1, 0.014, segs=6, side=M["iron"], cap=M["iron"])
    # scabbard then exposed blade tip below the cloak
    b.cylinder(guard, tip, 0.03, 0.022, segs=8, side=M["leather"], cap=M["leather"])
    blade_end = tip + (tip - guard).normalized() * 0.32
    b.cylinder(tip, blade_end, 0.02, 0.002, segs=4, side=M["steel"], cap=M["steel"])
    # belt strap
    b.cylinder(Vector((0.28, -0.2, 1.45)), Vector((-0.25, -0.24, 0.95)), 0.022, segs=6, side=M["leather"])
    ob = b.finish("Wanderer", "Character")
    sub = ob.modifiers.new("Subdiv", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    ob.location = pos
    ob.rotation_euler = (0, 0, yaw)
    return ob


# ============================================================== houses
LOG_PICTURE = 1.8     # metres of log covered by one picture of a log course (the paintings show 0.3 m thick logs)


def build_house(name, W=6.0, D=8.0, wall_h=2.6, pitch=40, dragon=False, balcony=False, chimney=True,
                windows=((0, 1.3),), door=True, seed=0):
    """Norwegian log house. Ridge runs along local Y; the front gable faces local -Y."""
    b = Builder()
    rng = random.Random(seed)
    r = 0.15
    step = 2 * r * 0.9
    over = 0.32
    n = int(wall_h / step)
    # eave walls (along Y at x=+-W/2) and gable walls (along X at y=+-D/2). The courses of the gable walls sit
    # half a log higher than those of the eave walls, so the logs cross at the corners like a notched log house
    for k in range(n):
        z = r + k * step
        for sx in (-1, 1):
            b.cylinder((sx * W / 2, -D / 2 - over, z), (sx * W / 2, D / 2 + over, z), r * rng.uniform(0.92, 1.05),
                       segs=10, side=M["logwall"], cap=M["logend"], tile=1.2, jitter=0.05, seed=rng.randint(0, 9999),
                       face=LOG_PICTURE)
        for sy in (-1, 1):
            b.cylinder((-W / 2 - over, sy * D / 2, z + step / 2), (W / 2 + over, sy * D / 2, z + step / 2),
                       r * rng.uniform(0.92, 1.05), segs=10, side=M["logwall"], cap=M["logend"], tile=1.2, jitter=0.05,
                       seed=rng.randint(0, 9999), face=LOG_PICTURE)
    for sy in (-1, 1):      # sill logs under the gable walls, half sunk into the footing
        b.cylinder((-W / 2 - over, sy * D / 2, r - step / 2), (W / 2 + over, sy * D / 2, r - step / 2), r,
                   segs=10, side=M["logwall"], cap=M["logend"], tile=1.2, seed=rng.randint(0, 9999), face=LOG_PICTURE)
    top = r + n * step
    # gable triangles: shortening logs, in step with the gable walls below them
    tanp = math.tan(math.radians(pitch))
    ridge_h = top + (W / 2) * tanp
    z = top + step / 2
    while z < ridge_h - 0.2:
        half = (ridge_h - z) / tanp
        for sy in (-1, 1):
            b.cylinder((-half, sy * D / 2, z), (half, sy * D / 2, z), r * 0.95, segs=10, side=M["logwall"],
                       cap=M["logend"], tile=1.2, seed=rng.randint(0, 9999), face=LOG_PICTURE)
        z += step
    # roof slabs (thatch/turf under a thick snow blanket)
    eave = 0.65
    gable_over = 0.55
    slope_len = (W / 2 + eave) / math.cos(math.radians(pitch))
    th = 0.28
    for sx in (-1, 1):
        cx = sx * (W / 2 + eave) / 2 - sx * 0.0
        cz = ridge_h - ((W / 2 + eave) / 2) * tanp + th / 2
        rot = (0, sx * math.radians(pitch), 0)
        b.box((cx * 0.98, 0, cz), (slope_len, D + 2 * gable_over, th), M["roof"], rot=rot, tile=1.6, bevel=0.03)
        # snow blanket, slightly narrower, rounded
        nrm = Vector((sx * math.sin(math.radians(pitch)), 0, math.cos(math.radians(pitch))))
        cen = Vector((cx * 0.98, 0, cz)) + nrm * (th / 2 + 0.09)
        vs = b.blob((0, 0, 0), (slope_len * 0.5, (D + 2 * gable_over) * 0.5, 0.16), M["snowcap"], subdiv=4, rough=0.08,
                    seed=rng.randint(0, 999), nscale=2.5)
        for v in vs:
            v.co.x = max(-slope_len * 0.5, min(slope_len * 0.5, v.co.x * 1.15))
            v.co.y = max(-(D + 2 * gable_over) * 0.5, min((D + 2 * gable_over) * 0.5, v.co.y * 1.12))
        R = Matrix.Translation(cen) @ Matrix.Rotation(sx * math.radians(pitch), 4, "Y")
        bmesh.ops.transform(b.bm, matrix=R, verts=vs)
    # barge boards and crossed gable ends (dragon heads on the grand house)
    for sy in (-1, 1):
        y = sy * (D / 2 + gable_over + 0.05)
        for sx in (-1, 1):
            p0 = Vector((sx * (W / 2 + eave), y, ridge_h - (W / 2 + eave) * tanp + th + 0.05))
            p1 = Vector((0, y, ridge_h + th + 0.05))
            ext = (p1 - p0).normalized()
            p2 = p1 + ext * (1.1 if dragon else 0.45)
            b.box((p0 + p2) / 2, ((p2 - p0).length, 0.07, 0.24), M["darkwood"],
                  rot=(0, -math.atan2(ext.z, ext.x), 0), tile=1.0)
            if dragon:
                # curling neck and head
                prev = p2
                ang = math.atan2(ext.z, ext.x)
                for i in range(1, 9):
                    ang += sx * -0.0 + (0.32 if sx < 0 else -0.32) * -1
                    d = Vector((math.cos(ang), 0, math.sin(ang)))
                    q = prev + d * 0.13
                    b.cylinder(prev, q, 0.08 - i * 0.004, segs=8, side=M["darkwood"], cap=M["darkwood"])
                    prev = q
                b.blob(prev, (0.16, 0.07, 0.09), M["darkwood"], subdiv=2, rough=0.2, seed=rng.randint(0, 99))
                b.blob(prev + Vector((0, 0, 0.1)), (0.12, 0.08, 0.05), M["snowcap"], subdiv=2, rough=0.2,
                       seed=rng.randint(0, 99))
    # windows (front gable and eave sides) and door
    lights = []
    front_y = -D / 2 - r - 0.02
    for (wx, wz) in windows:
        for side in ("front",):
            c = Vector((wx, front_y, wz))
            b.box(c + Vector((0, 0.04, 0)), (0.62, 0.06, 0.62), M["darkwood"], tile=1.0)
            b.box(c + Vector((0, 0.0, 0)), (0.5, 0.03, 0.5), M["window"], tile=0.5)
            b.box(c + Vector((0, -0.08, -0.32)), (0.75, 0.16, 0.06), M["darkwood"], tile=1.0)
            b.blob(c + Vector((0, -0.08, -0.27)), (0.38, 0.09, 0.04), M["snowcap"], subdiv=2, rough=0.2,
                   seed=rng.randint(0, 99), flat_bottom=True)
            lights.append(c + Vector((0, -0.9, 0)))
    # side windows
    for sx in (-1, 1):
        for wy in (-D / 4, D / 4):
            if rng.random() < 0.6:
                c = Vector((sx * (W / 2 + r + 0.02), wy, 1.35))
                b.box(c, (0.06, 0.62, 0.6), M["darkwood"], tile=1.0)
                b.box(c + Vector((sx * 0.02, 0, 0)), (0.03, 0.5, 0.48), M["window"], tile=0.5)
                lights.append(c + Vector((sx * 0.9, 0, 0)))
    if door:
        dx = -W / 4 if windows and windows[0][0] >= 0 else W / 4
        c = Vector((dx, front_y - 0.02, 1.0))
        b.box(c, (0.95, 0.08, 2.0), M["darkwood"], tile=1.0)
        b.box(c + Vector((0, -0.05, 1.05)), (1.2, 0.18, 0.14), M["darkwood"], tile=1.0)
        # warm lamp by the door
        lamp = c + Vector((0.65, -0.18, 0.55))
        b.box(lamp, (0.2, 0.2, 0.3), M["window"], tile=0.2)
        lights.append(lamp + Vector((0, -0.3, 0)))
        # steps
        for i in range(2):
            b.box(c + Vector((0, -0.35 - i * 0.3, -0.95 - i * 0.12)), (1.3, 0.35, 0.16), M["darkwood"], tile=1.0)
    if balcony:
        z0 = top - 0.1
        y0 = -D / 2 - 1.1
        b.box((0, y0 + 0.5, z0), (W + 0.6, 1.3, 0.12), M["planks"], tile=1.0)
        for i in range(9):
            x = -W / 2 - 0.2 + i * (W + 0.4) / 8
            b.cylinder((x, y0 - 0.1, 0), (x, y0 - 0.1, z0 + 1.0), 0.07, segs=8, side=M["darkwood"], cap=M["darkwood"])
        b.box((0, y0 - 0.1, z0 + 1.0), (W + 0.6, 0.12, 0.12), M["darkwood"], tile=1.0)
        b.box((0, y0 - 0.1, z0 + 0.5), (W + 0.6, 0.06, 0.06), M["darkwood"], tile=1.0)
        b.blob((0, y0 - 0.1, z0 + 1.08), ((W + 0.6) / 2, 0.1, 0.05), M["snowcap"], subdiv=3, rough=0.2, seed=rng.randint(0, 99),
               flat_bottom=True)
        b.blob((0, y0 + 0.5, z0 + 0.1), ((W + 0.4) / 2, 0.6, 0.06), M["snowcap"], subdiv=3, rough=0.2, seed=rng.randint(0, 99),
               flat_bottom=True)
        for wx in (-W / 4, W / 4):
            c = Vector((wx, front_y, z0 + 0.9))
            b.box(c + Vector((0, 0.04, 0)), (0.6, 0.06, 0.62), M["darkwood"], tile=1.0)
            b.box(c, (0.48, 0.03, 0.5), M["window"], tile=0.5)
            lights.append(c + Vector((0, -0.8, 0)))
    chimney_top = None
    if chimney:
        cx = W * 0.18 * (1 if rng.random() < 0.5 else -1)
        cy = D * 0.2
        zt = ridge_h + 0.9
        b.box((cx, cy, (ridge_h - 1.0 + zt) / 2), (0.7, 0.7, zt - ridge_h + 1.0), M["stone"], tile=0.8, bevel=0.04)
        b.box((cx, cy, zt + 0.05), (0.9, 0.9, 0.1), M["stone"], tile=0.8)
        b.blob((cx, cy, zt + 0.12), (0.42, 0.42, 0.06), M["snowcap"], subdiv=2, rough=0.2, seed=rng.randint(0, 99),
               flat_bottom=True)
        chimney_top = Vector((cx, cy, zt + 0.2))
    # snow banked against the walls
    for sx in (-1, 1):
        b.blob((sx * (W / 2 + 0.2), 0, 0.0), (0.5, D / 2 + 0.6, 0.35), M["snowcap"], subdiv=3, rough=0.25,
               seed=rng.randint(0, 99), flat_bottom=True)
    b.blob((0, D / 2 + 0.2, 0.0), (W / 2 + 0.5, 0.5, 0.3), M["snowcap"], subdiv=3, rough=0.25, seed=rng.randint(0, 99),
           flat_bottom=True)
    # stone footing
    b.box((0, 0, -0.15), (W + 0.5, D + 0.5, 0.5), M["stone"], tile=0.8, bevel=0.05)
    ob = b.finish(name, "Village")
    return ob, lights, chimney_top


# ============================================================== spruce trees
def build_spruce(name, height=14.0, seed=0, lod=1.0, narrow=1.0, start=1.6):
    b = Builder()
    rng = random.Random(seed)
    b.cylinder((0, 0, -0.5), (0, 0, height), 0.22 * height / 14, 0.02, segs=10, side=M["bark"], cap=None, tile=1.0,
               rings=4)
    z = start + rng.uniform(0, 0.6)
    whorl = 0
    while z < height - 0.3:
        t = (z - 1.0) / (height - 1.0)
        length = ((0.2 + 0.8 * (1 - t) ** 1.1) * height * 0.17 + 0.3) * narrow
        count = max(5, int((9 + 6 * (1 - t)) * lod))
        for i in range(count):
            a = 2 * math.pi * (i + rng.random() * 0.5) / count + whorl * 0.7
            d = Vector((math.cos(a), math.sin(a), 0))
            s = Vector((-d.y, d.x, 0))
            droop = rng.uniform(0.25, 0.45) + 0.2 * (1 - t)
            pts = []
            widths = []
            sides = []
            nseg = 4
            for k in range(nseg + 1):
                u = k / nseg
                p = Vector((0, 0, z)) + d * (u * length) + Vector((0, 0, -droop * length * (u ** 1.6) + 0.15 * u * length))
                pts.append(p)
                widths.append(length * 0.42 * (0.5 + 0.5 * math.sin(math.pi * min(1, u * 0.85 + 0.15))))
                sides.append(s)
            left, right = b.quad_strip(pts, widths, sides, M["needles"])
            # snow sits on the upper surface of every branch from mid-height up
            if rng.random() < 0.55:
                spts = [p + Vector((0, 0, 0.05 + 0.02 * k)) for k, p in enumerate(pts)]
                b.quad_strip(spts, [w * 0.7 for w in widths], sides, M["needlesnow"])
        z += rng.uniform(0.3, 0.45) * (height / 14) ** 0.5
        whorl += 1
    # tip
    b.cylinder((0, 0, height - 0.3), (0, 0, height + 0.6), 0.03, 0.005, segs=6, side=M["bark"])
    ob = b.finish(name, "TreeProtos", smooth=False)
    return ob


# ============================================================== backdrop
def build_mountains():
    b = Builder()
    mi = b.mi(M["mountain"])
    nx, ny = 160, 40
    verts = []
    for j in range(ny + 1):
        row = []
        for i in range(nx + 1):
            x = -500 + i * 1000 / nx
            y = 260 + j * 260 / ny
            ridge = 38 + 25 * noise.noise(Vector((x * 0.004, 0.5, 0))) + 15 * noise.noise(Vector((x * 0.012, 1.5, 0)))
            ridge += 120 * math.exp(-((x - 170) / 140) ** 2)  # the big shoulder on the right
            ridge *= 0.3 + 0.7 * smoothstep(-100, 200, x)  # low hills on the left let the afterglow through
            ridge += 58 * math.exp(-((x - 25) / 65) ** 2)  # the snowy peak seen straight down the valley
            prof = math.sin(min(1.0, j / ny) * math.pi * 0.5)
            zz = ridge * prof + 8 * noise.noise(Vector((x * 0.05, y * 0.05, 3)))
            row.append(b.bm.verts.new((x, y, zz - 5)))
        verts.append(row)
    for j in range(ny):
        for i in range(nx):
            f = b.bm.faces.new((verts[j][i], verts[j][i + 1], verts[j + 1][i + 1], verts[j + 1][i]))
            f.material_index = mi
            for loop in f.loops:
                c = loop.vert.co
                loop[b.uv].uv = (c.x / 40, c.z / 40)
    return b.finish("Mountains", "Backdrop")


def build_moon():
    b = Builder()
    mi = b.mi(M["moon"])
    c = Vector((-64, 441, 90))
    s = 6.0
    v = [b.bm.verts.new(c + Vector(p)) for p in ((-s, 0, -s), (s, 0, -s), (s, 0, s), (-s, 0, s))]
    f = b.bm.faces.new(v)
    f.material_index = mi
    for loop, uv in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop[b.uv].uv = uv
    return b.finish("Moon", "Backdrop", smooth=False)


# ============================================================== layout
LAYOUT = {"instances": [], "lights": [], "smoke": [], "camera": {}, "player": {}}


def instance(proto, loc, rot_z=0.0, scale=1.0, coll_name="Forest"):
    ob = bpy.data.objects.new(proto.name + "_i", proto.data)
    ob.location = loc
    ob.rotation_euler = (0, 0, rot_z)
    ob.scale = (scale, scale, scale)
    coll(coll_name).objects.link(ob)
    LAYOUT["instances"].append(dict(proto=proto.name, pos=list(loc), rot_z=rot_z, scale=scale))
    return ob


def point_light(name, loc, energy, color, radius=0.1, coll_name="Lights"):
    ld = bpy.data.lights.new(name, "POINT")
    ld.energy = energy
    ld.color = color
    ld.shadow_soft_size = radius
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    coll(coll_name).objects.link(ob)
    LAYOUT["lights"].append(dict(name=name, pos=list(loc), energy=energy, color=list(color), kind="point"))
    return ob


def place_forest(protos):
    rng = random.Random(99)
    houses_xy = [(h[0], h[1]) for h in HOUSES]
    placed = []

    def ok(x, y, mind):
        for hx, hy in houses_xy:
            if abs(x - hx) < 7 and abs(y - hy) < 8:
                return False
        d, s, side = river_info(x, y)
        if d < river_half_width(s, True) + 2.5:
            return False
        for px, py, pr in placed:
            if (x - px) ** 2 + (y - py) ** 2 < (mind * 0.5 + pr * 0.5) ** 2:
                return False
        return True

    regions = [
        # (xmin, xmax, ymin, ymax, count, min_dist, hmin, hmax)
        (15, 90, 60, 170, 380, 4.2, 12, 22),   # hill behind the village (gaps show the snowy slope)
        (-70, 15, 75, 150, 260, 3.4, 5, 9),     # low far shore forest under the afterglow
        (-90, -35, 75, 170, 200, 3.4, 6, 12),  # far left shore
        (30, 80, 20, 60, 160, 3.2, 12, 22),     # right of the village
        (-11, -8, 9, 17, 3, 3.0, 22, 28, -1),   # tall trees on the near left
        (-30, -9, 0, 30, 60, 3.5, 12, 22),      # near left woods
        (2, 32, 28, 58, 22, 4.0, 4, 8),         # young spruces between the houses
    ]
    for reg in regions:
        (x0, x1, y0, y1, count, mind, h0, h1) = reg[:8]
        only = reg[8] if len(reg) > 8 else None
        tries = 0
        n = 0
        while n < count and tries < count * 12:
            tries += 1
            x = rng.uniform(x0, x1)
            y = rng.uniform(y0, y1)
            if not ok(x, y, mind):
                continue
            h = rng.uniform(h0, h1)
            proto = protos[only] if only is not None else protos[rng.randrange(len(protos) - 1)]
            sc = h / 18.0
            instance(proto, (x, y, ground_height(x, y) - 0.2), rng.uniform(0, 6.28), sc)
            placed.append((x, y, mind))
            n += 1


HOUSES = [
    # (x, y, rot_z, W, D, wall_h, pitch, dragon, balcony)
    (21.0, 29.0, -0.45, 8.6, 10.0, 3.5, 46, True, True),
    (23.5, 19.0, -0.7, 6.5, 8.0, 2.7, 40, True, False),
    (10.0, 35.5, -0.25, 7.0, 9.0, 3.3, 48, True, False),
    (4.5, 41.5, 0.35, 4.2, 5.0, 2.1, 34, False, False),

    (16.0, 38.0, -0.3, 5.0, 6.0, 2.4, 38, False, False),
    (30.0, 14.0, -0.9, 6.0, 8.0, 2.6, 40, False, False),
]


def build_far_bank_props():
    """The village side of the ford: a rail fence along the bank top, old pier posts in the water,
    snow-covered stones on the slope and a few lanterns hung on the fence."""
    rng = random.Random(123)
    pts = []
    n = 16
    for i in range(n):
        s = 0.36 + 0.27 * i / (n - 1)
        q = bank(s, -1.4 + rng.uniform(-0.15, 0.15), False)
        pts.append((q.x, q.y, ground_height(q.x, q.y)))
    build_fence(pts, height=1.05, seed=7)
    b = Builder()
    # pier posts: two short rows sticking out of the water, leaning, with snow on top
    for row, (s0, s1, inset) in enumerate(((0.38, 0.47, 2.2), (0.5, 0.58, 2.8))):
        for k in range(5):
            s = s0 + (s1 - s0) * k / 4
            q = bank(s, inset + rng.uniform(-0.3, 0.3), False)
            h = rng.uniform(0.6, 1.4)
            top = Vector((q.x + rng.uniform(-0.12, 0.12), q.y + rng.uniform(-0.12, 0.12), h))
            b.cylinder((q.x, q.y, -1.0), top, 0.11, 0.09, segs=9, side=M["darkwood"], cap=M["logend"], tile=0.6)
            b.blob(top + Vector((0, 0, 0.03)), (0.11, 0.11, 0.06), M["snowcap"], subdiv=2, rough=0.25,
                   seed=rng.randint(0, 999))
    # snow-covered stones and drifts on the slope below the fence
    for k in range(22):
        s = rng.uniform(0.36, 0.63)
        q = bank(s, rng.uniform(-2.6, -1.4), False)
        z = ground_height(q.x, q.y)
        r = rng.uniform(0.25, 0.7)
        b.blob((q.x, q.y, z - r * 0.25), (r, r * 0.8, r * 0.45), M["stone"], subdiv=2, rough=0.3, seed=rng.randint(0, 999))
        b.blob((q.x, q.y + 0.03, z + r * 0.12), (r * 0.9, r * 0.75, r * 0.3), M["snowcap"], subdiv=2, rough=0.35,
               seed=rng.randint(0, 999), flat_bottom=True)
    # lanterns hung on three fence posts
    for idx in (3, 8, 13):
        x, y, z = pts[idx]
        c = Vector((x, y, z + 1.25))
        b.box(c, (0.18, 0.18, 0.26), M["glass"], tile=1.0)
        b.box(c + Vector((0, 0, 0.16)), (0.24, 0.24, 0.05), M["iron"], tile=1.0)
        point_light("FenceLantern_%d" % idx, c, 450.0, (1.0, 0.55, 0.2), 0.08)
    return b.finish("FarBankProps", "Village")


def build_bank_lanterns(s0=0.45, s1=0.62, n=4):
    """Lanterns on posts along the village bank: warm points that streak down the river."""
    b = Builder()
    for i in range(n):
        s = s0 + (s1 - s0) * i / (n - 1)
        q = bank(s, -3.2, False)
        z = ground_height(q.x, q.y)
        b.cylinder((q.x, q.y, z - 0.2), (q.x, q.y, z + 1.0), 0.07, 0.06, segs=8, side=M["darkwood"], cap=M["logend"])
        b.box((q.x, q.y, z + 1.16), (0.2, 0.2, 0.28), M["glass"], tile=1.0)
        b.box((q.x, q.y, z + 1.33), (0.26, 0.26, 0.05), M["iron"], tile=1.0)
        b.blob((q.x, q.y, z + 1.37), (0.16, 0.16, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=900 + i, flat_bottom=True)
        point_light("BankLantern_%d" % i, (q.x, q.y, z + 1.16), 140.0, (1.0, 0.55, 0.2), 0.1)
    return b.finish("BankLanterns", "Village")


def build_bank_wall(s0=0.3, s1=0.8):
    """Dry-stone retaining wall along the village bank, with a flight of steps down to the water."""
    b = Builder()
    rng = random.Random(77)
    n = 70
    prev = None
    for i in range(n + 1):
        s = s0 + (s1 - s0) * i / n
        q = bank(s, 0.25, False)
        if prev is None:
            prev = q
            continue
        d = q - prev
        ang = math.atan2(d.y, d.x)
        shelf = bank(s, -0.9, False)
        top = ground_height(shelf.x, shelf.y) + 0.12
        z = -0.6
        course = 0
        while z < top:
            h = rng.uniform(0.32, 0.45)
            L = d.length * rng.uniform(1.0, 1.25)
            c = prev.lerp(q, 0.5) + Vector((0, 0, z + h / 2))
            off = Vector((-d.y, d.x, 0)).normalized() * (course * 0.06)
            b.box(c + off, (L, 0.55, h), M["wallstone"], rot=(0, 0, ang + rng.uniform(-0.05, 0.05)), tile=0.9, bevel=0.05)
            z += h
            course += 1
        b.blob(prev.lerp(q, 0.5) + Vector((0, 0, z + 0.02)), (d.length * 0.7, 0.35, 0.08), M["snowcap"], subdiv=2,
               rough=0.2, seed=i, flat_bottom=True)
        prev = q
    # drifts banked against the foot of the wall, so the face reads as a snowy slope with stone showing through
    for i in range(46):
        s = s0 + (s1 - s0) * (i + rng.uniform(-0.3, 0.3)) / 46
        q = bank(s, rng.uniform(0.7, 1.1), False)
        r = rng.uniform(0.9, 1.7)
        b.blob((q.x, q.y, rng.uniform(-0.15, 0.2)), (r, r * 0.75, rng.uniform(0.5, 1.15)), M["snowfar"], subdiv=3,
               rough=0.25, seed=900 + i)
    # steps down to the water below the grand house
    s = 0.5
    q = bank(s, 0.6, False)
    p2, tg = river_frame(s)
    inward = (q - p2).normalized()
    top = ground_height(q.x, q.y) + 0.3
    k = 0
    z = top
    while z > -0.2:
        c = q - inward * (0.4 + k * 0.38) + Vector((0, 0, z - 0.12))
        b.box(c, (1.6, 0.42, 0.26), M["stone"], rot=(0, 0, math.atan2(tg.y, tg.x)), tile=0.9, bevel=0.04)
        b.blob(c + Vector((0, 0.0, 0.14)), (0.7, 0.18, 0.04), M["snowcap"], subdiv=2, rough=0.2, seed=100 + k,
               flat_bottom=True)
        z -= 0.28
        k += 1
    return b.finish("BankWall", "Village")


def build_village():
    lights = []
    smoke = []
    for i, (x, y, rz, W, D, wh, pitch, dragon, balcony) in enumerate(HOUSES):
        W, D, wh = W * 0.82, D * 0.82, wh * 0.85
        z = ground_height(x, y)
        windows = ((W / 4, 1.35),) if i % 2 == 0 else ((-W / 4, 1.35), (W / 4, 1.35))
        ob, ls, chim = build_house("House_%d" % i, W, D, wh, pitch, dragon, balcony, True, windows, True, seed=i * 17)
        ob.location = (x, y, z)
        ob.rotation_euler = (0, 0, rz)
        mw = ob.matrix_world
        LAYOUT["instances"].append(dict(proto=ob.name, pos=[x, y, z], rot_z=rz, scale=1.0, unique=True))
        for j, lp in enumerate(ls):
            point_light("HouseLight_%d_%d" % (i, j), mw @ lp, 480.0, (1.0, 0.6, 0.28), 0.3)
        if chim is not None:
            smoke.append(mw @ chim)
    return smoke


def build_smoke(points):
    """Thin volumetric chimney smoke columns."""
    for i, p in enumerate(points):
        me = bpy.data.meshes.new("Smoke_%d" % i)
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.4, radius2=1.6, depth=9.0)
        bmesh.ops.translate(bm, vec=(0, 0, 4.5), verts=bm.verts)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new("Smoke_%d" % i, me)
        ob.location = p
        ob.rotation_euler = (0.12, -0.18, 0)
        coll("Atmosphere").objects.link(ob)
        m = bpy.data.materials.get("SmokeVolume")
        if m is None:
            m = bpy.data.materials.new("SmokeVolume")
            m.use_nodes = True
            nt = m.node_tree
            nt.nodes.remove(nt.nodes["Principled BSDF"])
            vol = nt.nodes.new("ShaderNodeVolumePrincipled")
            vol.inputs["Color"].default_value = (0.8, 0.8, 0.88, 1)
            tc = nt.nodes.new("ShaderNodeTexCoord")
            nz = nt.nodes.new("ShaderNodeTexNoise")
            nz.inputs["Scale"].default_value = 1.2
            nz.inputs["Detail"].default_value = 4
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
            nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
            fade = nt.nodes.new("ShaderNodeMapRange")
            fade.inputs["From Min"].default_value = 0
            fade.inputs["From Max"].default_value = 9
            fade.inputs["To Min"].default_value = 1
            fade.inputs["To Max"].default_value = 0
            nt.links.new(sep.outputs["Z"], fade.inputs["Value"])
            ramp = nt.nodes.new("ShaderNodeMapRange")
            ramp.inputs["From Min"].default_value = 0.45
            ramp.inputs["From Max"].default_value = 0.75
            nt.links.new(nz.outputs["Fac"], ramp.inputs["Value"])
            mul = nt.nodes.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            nt.links.new(ramp.outputs["Result"], mul.inputs[0])
            nt.links.new(fade.outputs["Result"], mul.inputs[1])
            # radial falloff so the column has soft sides
            ln = nt.nodes.new("ShaderNodeVectorMath")
            ln.operation = "LENGTH"
            xy = nt.nodes.new("ShaderNodeCombineXYZ")
            nt.links.new(sep.outputs["X"], xy.inputs["X"])
            nt.links.new(sep.outputs["Y"], xy.inputs["Y"])
            nt.links.new(xy.outputs["Vector"], ln.inputs[0])
            rad = nt.nodes.new("ShaderNodeMath")
            rad.operation = "MULTIPLY_ADD"
            rad.inputs[1].default_value = 0.13
            rad.inputs[2].default_value = 0.4
            nt.links.new(sep.outputs["Z"], rad.inputs[0])
            div = nt.nodes.new("ShaderNodeMath")
            div.operation = "DIVIDE"
            nt.links.new(ln.outputs["Value"], div.inputs[0])
            nt.links.new(rad.outputs[0], div.inputs[1])
            soft = nt.nodes.new("ShaderNodeMapRange")
            soft.inputs["From Min"].default_value = 0.2
            soft.inputs["From Max"].default_value = 1.0
            soft.inputs["To Min"].default_value = 1
            soft.inputs["To Max"].default_value = 0
            nt.links.new(div.outputs[0], soft.inputs["Value"])
            mulr = nt.nodes.new("ShaderNodeMath")
            mulr.operation = "MULTIPLY"
            nt.links.new(mul.outputs[0], mulr.inputs[0])
            nt.links.new(soft.outputs["Result"], mulr.inputs[1])
            mul = mulr
            mul2 = nt.nodes.new("ShaderNodeMath")
            mul2.operation = "MULTIPLY"
            mul2.inputs[1].default_value = 1.4
            nt.links.new(mul.outputs[0], mul2.inputs[0])
            nt.links.new(mul2.outputs[0], vol.inputs["Density"])
            nt.links.new(vol.outputs["Volume"], nt.nodes["Material Output"].inputs["Volume"])
        ob.data.materials.append(m)
        LAYOUT["smoke"].append(list(p))


def build_mist():
    """Low mist over the water plus a faint distance haze."""
    def vol_box(name, center, size, density, color, falloff_h):
        me = bpy.data.meshes.new(name)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        ob.location = center
        ob.scale = size
        coll("Atmosphere").objects.link(ob)
        m = bpy.data.materials.new(name + "Mat")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        vol = nt.nodes.new("ShaderNodeVolumeScatter")
        vol.inputs["Color"].default_value = (*color, 1)
        vol.inputs["Anisotropy"].default_value = 0.3
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
        # object coords: -0.5..0.5 (create_cube size 1 -> +-0.5) ; fade with height
        fade = nt.nodes.new("ShaderNodeMapRange")
        fade.inputs["From Min"].default_value = -0.5
        fade.inputs["From Max"].default_value = -0.5 + falloff_h
        fade.inputs["To Min"].default_value = 1
        fade.inputs["To Max"].default_value = 0
        nt.links.new(sep.outputs["Z"], fade.inputs["Value"])
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 3.0
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(fade.outputs["Result"], mul.inputs[0])
        nt.links.new(nz.outputs["Fac"], mul.inputs[1])
        mul2 = nt.nodes.new("ShaderNodeMath")
        mul2.operation = "MULTIPLY"
        mul2.inputs[1].default_value = density
        nt.links.new(mul.outputs[0], mul2.inputs[0])
        nt.links.new(mul2.outputs[0], vol.inputs["Density"])
        nt.links.new(vol.outputs["Volume"], nt.nodes["Material Output"].inputs["Volume"])
        ob.data.materials.append(m)
        return ob

    vol_box("RiverMist", (-5, 30, 0.7), (70, 50, 1.6), 0.09, (0.75, 0.8, 0.95), 1.0)
    vol_box("DistanceHaze", (0, 120, 25), (400, 220, 60), 0.012, (0.55, 0.55, 0.75), 1.0)


def build_snowfall(cam_loc, count=5000):
    b = Builder()
    mi = b.mi(M["snowflake"])
    rng = random.Random(5)
    for i in range(count):
        d = rng.uniform(1.5, 30)
        x = rng.uniform(-0.75, 0.75) * d
        z = rng.uniform(-0.4, 0.55) * d
        p = Vector(cam_loc) + Vector((x, d, z))
        s = rng.uniform(0.0008, 0.0016) * (1 + d * 0.04)
        vs = [b.bm.verts.new(p + Vector(q) * s) for q in ((-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1))]
        f = b.bm.faces.new(vs)
        f.material_index = mi
    return b.finish("Snowfall", "Atmosphere", smooth=False)


# ============================================================== world, camera, render
CAM_XY = (0.7, -4.3)
CAM_H = 2.5
CAM_PITCH_DOWN = 9.6
CAM_YAW_RIGHT = 6.0


def cam_place(angle_right_deg, dist):
    """World XY of a point seen angle_right_deg to the right of the view axis at a horizontal distance."""
    a = math.radians(CAM_YAW_RIGHT + angle_right_deg)
    return CAM_XY[0] + math.sin(a) * dist, CAM_XY[1] + math.cos(a) * dist


AMBIENT = lin("5a6aa8")
AMBIENT_STRENGTH = 0.75


def setup_bloom():
    """Soft bloom around the lantern, the windows and the moon (the Unity camera does the same in OrtheaPostFX)."""
    ng = bpy.data.node_groups.new("Bloom", "CompositorNodeTree")
    SCENE.compositing_node_group = ng
    SCENE.render.compositor_device = "CPU"
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = ng.nodes.new("CompositorNodeRLayers")
    glare = ng.nodes.new("CompositorNodeGlare")
    glare.inputs["Type"].default_value = "Bloom"
    glare.inputs["Threshold"].default_value = 1.6
    glare.inputs["Strength"].default_value = 0.28
    glare.inputs["Size"].default_value = 0.6
    out = ng.nodes.new("NodeGroupOutput")
    ng.links.new(rl.outputs["Image"], glare.inputs["Image"])
    ng.links.new(glare.outputs["Image"], out.inputs[0])


def setup_world():
    w = bpy.data.worlds.new("DuskSky")
    SCENE.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = image("sky_pano.png")
    mp = nt.nodes.new("ShaderNodeMapping")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    # pano centre (lon 0) looks along +Y
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(-90))
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.95
    # the camera sees the painted sky; everything else is lit by a cold blue dusk ambient
    amb = nt.nodes.new("ShaderNodeBackground")
    amb.inputs["Color"].default_value = (*AMBIENT, 1)
    amb.inputs["Strength"].default_value = AMBIENT_STRENGTH
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    # camera rays and mirror-like reflections (the river) see the painted sky
    both = nt.nodes.new("ShaderNodeMath")
    both.operation = "MAXIMUM"
    nt.links.new(lp.outputs["Is Camera Ray"], both.inputs[0])
    nt.links.new(lp.outputs["Is Glossy Ray"], both.inputs[1])
    nt.links.new(both.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(amb.outputs["Background"], mix.inputs[1])
    nt.links.new(bg.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], nt.nodes["World Output"].inputs["Surface"])


def setup_lights(lantern_light):
    # moonlight: cool, soft, from the upper left behind the camera
    sd = bpy.data.lights.new("Moonlight", "SUN")
    sd.energy = 0.45
    sd.color = (0.5, 0.6, 1.0)
    sd.angle = math.radians(2)
    so = bpy.data.objects.new("Moonlight", sd)
    # art over physics: the moon light comes from behind the camera so the far bank and the house fronts read
    so.rotation_euler = (math.radians(62), 0, math.radians(-25))
    coll("Lights").objects.link(so)
    LAYOUT["lights"].append(dict(name="Moonlight", kind="sun", energy=sd.energy, color=list(sd.color),
                                 rot=list(so.rotation_euler)))
    # afterglow rim from the horizon on the left
    sd2 = bpy.data.lights.new("Afterglow", "SUN")
    sd2.energy = 0.08
    sd2.color = (1.0, 0.55, 0.35)
    sd2.angle = math.radians(8)
    so2 = bpy.data.objects.new("Afterglow", sd2)
    so2.rotation_euler = (math.radians(86), 0, math.radians(140))
    coll("Lights").objects.link(so2)
    for o in (so, so2):
        o.visible_glossy = False  # no hard sun glints in the river
    LAYOUT["lights"].append(dict(name="Afterglow", kind="sun", energy=sd2.energy, color=list(sd2.color),
                                 rot=list(so2.rotation_euler)))
    point_light("LanternLight", lantern_light, 1000.0, (1.0, 0.5, 0.16), 0.08)
    # village glow on the far bank: a broad warm spot standing in for all the windows and door lamps
    target = Vector((13.0, 15.5, 0.0))
    src = Vector((9.0, 3.0, 7.0))
    ld = bpy.data.lights.new("BankGlow", "SPOT")
    ld.energy = 34000.0
    ld.color = (1.0, 0.78, 0.6)
    ld.spot_size = math.radians(62)
    ld.spot_blend = 0.8
    ld.shadow_soft_size = 2.0
    ob = bpy.data.objects.new("BankGlow", ld)
    ob.location = src
    ob.rotation_euler = (target - src).to_track_quat("-Z", "Y").to_euler()
    ob.visible_glossy = False
    ob["throw"] = (target - src).length
    coll("Lights").objects.link(ob)
    LAYOUT["lights"].append(dict(name="BankGlow", kind="spot", energy=ld.energy, color=list(ld.color),
                                 pos=list(src), dir=list((target - src).normalized()), angle=62.0))


def setup_camera():
    cd = bpy.data.cameras.new("PlayerCam")
    cd.lens = 24
    cd.sensor_width = 36
    co = bpy.data.objects.new("PlayerCam", cd)
    co.location = (CAM_XY[0], CAM_XY[1], ground_height(*CAM_XY) + CAM_H)
    co.rotation_euler = (math.radians(90 - CAM_PITCH_DOWN), 0, math.radians(-CAM_YAW_RIGHT))
    SCENE.collection.objects.link(co)
    SCENE.camera = co
    cd.clip_end = 2000
    LAYOUT["camera"] = dict(pos=list(co.location), rot=list(co.rotation_euler), lens=cd.lens, sensor=cd.sensor_width)
    return co


def setup_render():
    r = SCENE.render
    r.engine = "CYCLES"
    SCENE.cycles.device = "CPU"
    SCENE.cycles.samples = ARGS.samples
    SCENE.cycles.use_denoising = True
    SCENE.cycles.max_bounces = 6
    SCENE.cycles.diffuse_bounces = 2
    SCENE.cycles.glossy_bounces = 2
    SCENE.cycles.transmission_bounces = 4
    SCENE.cycles.transparent_max_bounces = 16
    SCENE.cycles.volume_bounces = 1
    SCENE.cycles.volume_step_rate = 4.0
    r.resolution_x = ARGS.res
    r.resolution_y = int(ARGS.res * 9 / 16)
    r.resolution_percentage = 100
    SCENE.view_settings.view_transform = "Standard"
    SCENE.view_settings.look = "None"
    SCENE.view_settings.exposure = -1.75
    SCENE.view_settings.use_curve_mapping = True
    SCENE.view_settings.curve_mapping.white_level = (1.62, 1.1, 0.8)
    setup_bloom()


# ============================================================== main
def main():
    build_materials()
    setup_world()
    build_terrain()
    build_water()
    stone = build_runestone()
    sx, sy = cam_place(-27.0, 7.6)
    stone.location = (sx, sy, ground_height(sx, sy) - 0.15)
    stone.rotation_euler = (0, 0.045, -0.1)
    stone.scale = (0.84, 0.84, 1.08)
    lantern, lpos = build_lantern((0.5, 0.0, 2.3))
    lantern.parent = stone
    lantern_world = stone.matrix_world @ lpos
    bpy.context.view_layer.update()
    lantern_world = stone.matrix_world @ lpos
    wx, wy = cam_place(-26.5, 6.2)
    wrot = 0.25
    ox = wx - math.cos(wrot) * 2.08
    oy = wy - math.sin(wrot) * 2.08
    wp = build_woodpile((ox, oy, ground_height(ox, oy) - 0.05))
    wp.rotation_euler = (0, 0, wrot)
    build_fence([(-9.5, 5.0, ground_height(-9.5, 5.0)), (-7.6, 5.4, ground_height(-7.6, 5.4)),
                 (-5.8, 5.9, ground_height(-5.8, 5.9)), (-4.2, 6.6, ground_height(-4.2, 6.6))], seed=1)
    near = bank(0.6, 0.9, True)
    far = bank(0.56, 0.9, False)
    # a causeway of thick stones stepping out from the ice towards the broken bridge
    stones = []
    a, c = Vector((1.13, 3.03, 0)), Vector((4.3, 7.4, 0))
    for i in range(6):
        q = a.lerp(c, i / 5) + Vector((0.12 * math.sin(i * 2.3), 0.1 * math.cos(i * 1.7), 0))
        stones.append((q.x, q.y, 0.52 - i * 0.025))
    build_stepping_stones(stones)
    br = build_bridge()
    # the bridge was authored from (8, 15.2) (broken end) to (14.5, 19.5) (far bank); re-seat it on this river
    a0 = Vector((8.0, 15.2, 0))
    c0 = Vector((14.5, 19.5, 0))
    a1 = near.lerp(far, 0.62)
    c1 = bank(0.56, -1.5, False)
    ang = math.atan2((c1 - a1).y, (c1 - a1).x) - math.atan2((c0 - a0).y, (c0 - a0).x)
    br.matrix_world = Matrix.Translation(a1) @ Matrix.Rotation(ang, 4, "Z") @ Matrix.Translation(-a0)
    ice = [bank(0.62 + i * 0.03, 0.35, True) for i in range(10)]
    build_ice_shards([(q.x, q.y) for q in ice])
    rocks = []
    for i, (s_, ins, sz) in enumerate([(0.72, -0.9, 0.55), (0.78, -0.5, 0.7), (0.84, -0.4, 0.6),
                                       (0.5, 0.4, 0.5), (0.62, 0.8, 0.5), (0.7, 0.7, 0.45)]):
        q = bank(s_, ins, near=(i < 3))
        rocks.append((q.x, q.y, 0.15, sz))
    # two big boulders on the near bank, by the ice (bottom right of the shot), and small stones by the stone
    for x, y, sz in ((2.5, -0.1, 0.45), (2.8, -0.9, 0.5), (1.5, -0.6, 0.3), (-1.6, 2.3, 0.18), (-1.2, 2.0, 0.12),
                     (-1.9, 1.8, 0.14)):
        rocks.append((x, y, ground_height(x, y) - sz * 0.25, sz))
    build_rocks(rocks)
    px, py = cam_place(-14.3, 4.81)
    build_character((px, py, ground_height(px, py) - 0.02), math.radians(14))
    LAYOUT["player"] = dict(pos=[px, py, ground_height(px, py)], yaw=math.radians(14))
    build_bank_wall()
    build_far_bank_props()
    smoke = build_village()
    build_smoke(smoke)
    protos = [build_spruce("Spruce_A", 18, seed=1), build_spruce("Spruce_B", 18, seed=2),
              build_spruce("Spruce_C", 18, seed=3, lod=0.8), build_spruce("Spruce_Tall", 18, seed=4, narrow=0.34, start=3.0)]
    for i, p in enumerate(protos):
        p.location = (0, -500 - i * 20, 0)  # prototypes parked out of view
    place_forest(protos)
    build_mountains()
    build_moon()
    build_mist()
    setup_lights(lantern_world)
    # the wanderer stays a dark silhouette: the near lantern does not light the figure
    excl = bpy.data.collections.new("LanternExcludes")
    excl.objects.link(bpy.data.objects["Wanderer"])
    lamp = bpy.data.objects["LanternLight"]
    lamp.light_linking.receiver_collection = excl
    for item in excl.collection_objects:
        item.light_linking.link_state = "EXCLUDE"
    cam = setup_camera()
    build_snowfall(cam.location)
    setup_render()
    if ARGS.layout:
        with open(ARGS.layout, "w") as fh:
            json.dump(dict(layout=LAYOUT, materials=MATSPEC), fh, indent=1)
    if ARGS.save:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(ARGS.save))
    if ARGS.plan:
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = 70
        cam.location = (2, 25, 150)
        cam.rotation_euler = (0, 0, 0)
        for n in ("Atmosphere", "Forest"):
            coll(n).hide_render = True
        SCENE.cycles.samples = 8
    if ARGS.render:
        SCENE.render.filepath = os.path.abspath(ARGS.render)
        bpy.ops.render.render(write_still=True)


main()
