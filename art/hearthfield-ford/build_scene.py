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
from mathutils import Euler, Matrix, Quaternion, Vector, noise

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tilevariants  # noqa: E402
from grade import BLOOM_STRENGTH, BLOOM_THRESHOLD, EXPOSURE, SKY_STRENGTH, WHITE_LEVEL  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument("--textures", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures"))
ap.add_argument("--render", default=None)
ap.add_argument("--res", type=int, default=960)
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--save", default=None)
ap.add_argument("--plan", action="store_true", help="render a top-down plan view for layout work")
ap.add_argument("--border", default=None,
                help="render only this part of the picture: x0,y0,x1,y1 as fractions of it, y from the top")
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


WINDOW_AMBER = (1.0, 0.45, 0.16)
ICE_GLOW = 0.42          # how strongly the splash ice glows (its frosted tips a little more than its body)
SNOW_WHITE = (0.80, 0.82, 0.86)   # snow is white; the dusk colours come from the light


def build_materials():
    # tiles="..." mixes several versions of the tile (see tileset.py); the named textures are the fallback
    M["snow"] = material("Snow", "astra_snow_albedo.png", "astra_snow_normal.png", tint=SNOW_WHITE, rough=0.6,
                         normal_strength=2.0, rough_map=None, spec=0.35, tiles="snow")
    # the boot prints in the trodden snow, drawn finer than the terrain's grid (see print_maps): a bump that
    # gives them their steep walls and rims, and snow packed by boots, darker than the loose snow round it and
    # bluer, as ice is. Boots also bring up earth into the snow of the path (see path_earth). The terrain's
    # "prints" and "earth" attributes say where; they are 0 on every other mesh with this material
    nt = M["snow"].node_tree
    bsdf = nt.nodes["Principled BSDF"]
    x0, y0, step, w, h = PRINT_MAP
    where = nt.nodes.new("ShaderNodeTexCoord")
    onto = nt.nodes.new("ShaderNodeMapping")       # the terrain's own coordinates are the world's
    onto.inputs["Location"].default_value = (-x0 / (w * step), -y0 / (h * step), 0.0)
    onto.inputs["Scale"].default_value = (1.0 / (w * step), 1.0 / (h * step), 1.0)
    nt.links.new(where.outputs["Object"], onto.inputs["Vector"])
    maps = []
    for picture in print_maps():
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = picture
        t.extension = "CLIP"
        nt.links.new(onto.outputs["Vector"], t.inputs["Vector"])
        maps.append(t)
    prints = nt.nodes.new("ShaderNodeAttribute")
    prints.attribute_name = "prints"
    packed = nt.nodes.new("ShaderNodeMath")
    packed.operation = "MULTIPLY"
    nt.links.new(maps[1].outputs["Color"], packed.inputs[0])
    nt.links.new(prints.outputs["Fac"], packed.inputs[1])
    earth = nt.nodes.new("ShaderNodeAttribute")
    earth.attribute_name = "earth"
    for fac, tint in ((packed.outputs[0], (0.55, 0.68, 0.8)), (earth.outputs["Fac"], (0.22, 0.17, 0.13))):
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        nt.links.new(fac, mix.inputs["Factor"])
        nt.links.new(bsdf.inputs["Base Color"].links[0].from_socket, mix.inputs[6])
        mix.inputs[7].default_value = (*tint, 1)
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.7     # the terrain's own dents carry the rest of the depth
    nt.links.new(prints.outputs["Fac"], bump.inputs["Strength"])
    nt.links.new(maps[0].outputs["Color"], bump.inputs["Height"])
    nt.links.new(bsdf.inputs["Normal"].links[0].from_socket, bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    M["snowfar"] = material("SnowVillage", "astra_snow_albedo.png", "astra_snow_normal.png", tint=(0.65, 0.59, 0.54),
                            rough=0.6, normal_strength=0.6, spec=0.35, tiles="snow")
    M["earth"] = material("FrozenEarth", "stone_albedo.png", "stone_normal.png", tint=(1.0, 0.82, 0.66), rough=0.95,
                          normal_strength=1.6, spec=0.2)
    M["snowcap"] = material("SnowCap", "astra_snow_albedo.png", "astra_snow_normal.png", tint=SNOW_WHITE, rough=0.55,
                            normal_strength=0.4, spec=0.35, tiles="snow")
    M["logwall"] = material("TarredLog", "astra_log_albedo.png", "astra_log_normal.png", tint=(0.22, 0.14, 0.07), rough=0.8,
                            normal_strength=1.0, tiles="log")
    M["woodend"] = material("FirewoodEnd", "endgrain_albedo.png", None, tint=(0.72, 0.56, 0.4), rough=0.85, tiles="endgrain")
    M["logend"] = material("LogEnd", "endgrain_albedo.png", None, tint=lin("7a6a5c"), rough=0.85, tiles="endgrain")
    # roofs: thatch dusted with snow. The top of a slope shows one picture of a whole slope (texgen.roofslope);
    # the snow modelled on the ridge and the barge boards is the painted roof snow. The bare straw of the edges
    # and the eave is dark even where the lamps below light it
    M["roof"] = material("RoofSnow", "astra_roofsnow_albedo.png", "astra_roofsnow_normal.png", tint=(0.85, 0.96, 0.96), rough=0.6,
                         normal_strength=1.0, spec=0.35, tiles="roofsnow")
    M["thatch"] = material("RoofThatch", "roofslope_albedo.png", "roofslope_normal.png", tint=(0.94, 0.97, 1.0), rough=0.75,
                           normal_strength=1.4, spec=0.25)
    # the same picture on the older roofs of the other houses: in the reference their straw is grey-brown and
    # their snow lilac-grey, where the great hall's snow is blue-white
    M["thatchold"] = material("RoofThatchOld", "roofslope_albedo.png", "roofslope_normal.png", tint=(1.0, 0.95, 0.82),
                              rough=0.75, normal_strength=1.4, spec=0.25)
    M["thatchbare"] = material("RoofThatchBare", "thatch_albedo.png", "thatch_normal.png", tint=(0.5, 0.5, 0.5), rough=0.9,
                               normal_strength=1.4, spec=0.2)
    M["oldlog"] = material("WeatheredLog", "astra_bark_albedo.png", "astra_bark_normal.png", tint=(0.55, 0.52, 0.5), rough=0.9,
                           tiles="bark")
    M["bark"] = material("Bark", "astra_bark_albedo.png", "astra_bark_normal.png", tint=(0.32, 0.25, 0.17), rough=0.9,
                         tiles="bark")
    M["firewood"] = material("Firewood", "astra_bark_albedo.png", "astra_bark_normal.png", tint=(0.28, 0.21, 0.14), rough=0.9,
                             tiles="bark")
    M["planks"] = material("Planks", "planks_albedo.png", "planks_normal.png", tint=(0.24, 0.16, 0.1), rough=0.85)
    M["darkwood"] = material("DarkWood", "planks_albedo.png", "planks_normal.png", tint=(0.075, 0.042, 0.02), rough=0.8)
    M["stone"] = material("Stone", "astra_granite_albedo.png", "astra_granite_normal.png", tint=lin("a5a39d"), rough=0.85,
                          normal_strength=1.2, tiles="granite")
    M["wallstone"] = material("WallStone", "astra_granite_albedo.png", "astra_granite_normal.png", tint=(0.5, 0.5, 0.58),
                              rough=0.85, normal_strength=1.4, tiles="granite")
    # the rune stone has its own picture of the rock, with moss, lichen and rain streaks on it (texgen.runestone)
    M["runestone"] = material("RuneStone", "runestone_albedo.png", "runestone_normal.png", tint=(0.5, 0.44, 0.36), rough=0.9,
                              normal_strength=1.8, spec=0.25)
    # the boulders and slabs by the ford: the granite as it was painted, which is dark enough under a dusk sky
    M["boulder"] = material("Boulder", "astra_granite_albedo.png", "astra_granite_normal.png", tint=(0.62, 0.58, 0.58), rough=0.9,
                            normal_strength=1.8, spec=0.25, tiles="granite")
    # the rocks half buried on the near bank by the ice are brown-grey, stained by the earth they lie in
    M["bankrock"] = material("BankRock", "astra_granite_albedo.png", "astra_granite_normal.png", tint=(0.95, 0.74, 0.55),
                             rough=0.9, normal_strength=1.8, spec=0.25, tiles="granite", tile_seed=3)
    # dry grass sticking out of the trodden snow along the path to the ford
    M["drygrass"] = material("DryGrass", None, None, tint=(0.2, 0.13, 0.065), rough=0.9, spec=0.2)
    M["wetstone"] = material("WetStone", "astra_granite_albedo.png", "astra_granite_normal.png", tint=lin("4a5262"), rough=0.35,
                             normal_strength=1.0, tiles="granite")
    M["wool"] = material("CloakWool", "cloak_albedo.png", "cloak_normal.png", tint=(1.0, 1.0, 1.0), rough=0.9, spec=0.12,
                         normal_strength=1.5)
    M["fur"] = material("FurTrim", "fur_albedo.png", "fur_normal.png", tint=(0.95, 0.85, 0.8), rough=1.0, spec=0.05,
                        normal_strength=2.0)
    # worn brown leather: plain colour, with the wool's weave as a fine grain (that picture is too dark for it)
    M["leather"] = material("Leather", None, "wool_normal.png", tint=lin("4e3a2c"), rough=0.6, spec=0.2)
    # skin and hair are dark: the back of the head is in shadow, and only the lantern's side of it catches light
    M["skin"] = material("Skin", None, None, tint=lin("2e2019"), rough=0.6, spec=0.1)
    M["hair"] = material("Hair", "fur_albedo.png", None, tint=(0.07, 0.032, 0.012), rough=0.8, spec=0.05)
    M["iron"] = material("Iron", None, None, tint=lin("2a2a2c"), rough=0.45, metal=1.0)
    # the wanderer's old blade and fittings: worn dull, so they only take a grey-blue sheen from the sky
    M["steel"] = material("Steel", None, None, tint=(0.42, 0.4, 0.36), rough=0.35, metal=1.0)
    # splash ice: milky and half clear, with frost on its tips. Ice gathers the light of the whole sky and
    # stands out pale against dark water at dusk; a little glow of its own stands in for that here
    M["ice"] = material("Ice", "ice_clear_albedo.png", "ice_normal.png", tint=(0.8, 0.92, 1.0), rough=0.1,
                        transmission=0.7, ior=1.31, normal_strength=0.6, emission=lin("c9dcec"), emission_strength=ICE_GLOW * 1.5)
    M["icefrost"] = material("IceFrost", "ice_albedo.png", "ice_normal.png", tint=(1.0, 1.0, 1.0), rough=0.4,
                             ior=1.31, normal_strength=1.2, emission=lin("d6e4f0"), emission_strength=ICE_GLOW * 2.2)
    M["iceshelf"] = material("IceShelf", "ice_albedo.png", "ice_normal.png", tint=(0.86, 0.92, 1.0), rough=0.35,
                             ior=1.31, normal_strength=0.8, emission=lin("c9dcec"), emission_strength=0.25)
    M["water"] = material("RiverWater", None, "water_normal.png", tint=(0.008, 0.03, 0.045), rough=0.04, spec=0.8,
                          normal_strength=0.7)
    # below the stepping stones the river runs fast and broken: there the water is rough and mirrors little,
    # while the pool above them stays a mirror for the village lights
    nt = M["water"].node_tree
    bsdf = nt.nodes["Principled BSDF"]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = (RAPIDS_ACROSS[0], RAPIDS_ACROSS[1], 0.0)
    nt.links.new(geo.outputs["Position"], dot.inputs[0])
    fast = nt.nodes.new("ShaderNodeMapRange")
    fast.interpolation_type = "SMOOTHSTEP"
    fast.inputs["From Min"].default_value = RAPIDS_FROM
    fast.inputs["From Max"].default_value = RAPIDS_FROM + 3.5
    nt.links.new(dot.outputs["Value"], fast.inputs["Value"])
    for socket, calm, wild in (("Roughness", 0.04, 0.16), ("Specular IOR Level", 0.8, 0.25)):
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = calm
        mr.inputs["To Max"].default_value = wild
        nt.links.new(fast.outputs["Result"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs[socket])
    M["shade"] = material("ForestShade", None, None, tint=(0.004, 0.006, 0.009), rough=1.0, spec=0.0)
    M["foam"] = material("RapidsFoam", "rapids_foam.png", None, tint=(0.3, 0.33, 0.37), rough=0.5, alpha=True)
    # amber, not lemon: in Blender the glow is the picture times the tint, and Unity gets the same colour as emission
    M["window"] = material("WindowGlow", "window_albedo.png", None, tint=WINDOW_AMBER, rough=0.4,
                           emission=WINDOW_AMBER, emission_strength=6.5)
    M["flame"] = material("LanternFlame", None, None, tint=lin("ffcc77"), emission=(1.0, 0.5, 0.16),
                          emission_strength=6.0)
    M["glass"] = material("LanternGlass", None, None, tint=lin("ffb060"), rough=0.1, transmission=0.9,
                          emission=(1.0, 0.36, 0.09), emission_strength=2.6)
    # a lamp's reflection lying on the pool: nothing but its own light (see build_reflections)
    M["reflection"] = material("LampReflection", "lamp_reflection.png", None, tint=(0.0, 0.0, 0.0), rough=1.0, spec=0.0,
                               emission=(1.0, 0.42, 0.16), emission_strength=2.0, alpha=True)
    M["needles"] = material("SpruceNeedles", "spruce_branch.png", None, tint=(0.014, 0.024, 0.017), rough=0.8, alpha=True)
    M["needlesnear"] = material("SpruceNeedlesNear", "spruce_branch.png", None, tint=(0.05, 0.075, 0.065), rough=0.8,
                                alpha=True)
    M["needlesnow"] = material("SpruceSnow", "spruce_snow.png", None, tint=(0.62, 0.64, 0.68), rough=0.6, alpha=True)
    # the far mountain has a picture of its own (texgen.mountain): snow and forest in daylight colours, which this
    # tint turns to dusk. The dusk ambient lights the slope well enough, so it has no glow of its own; the haze in
    # front of it sets how dark its forest can get
    M["mountain"] = material("MountainSnow", "mountain_albedo.png", "mountain_normal.png", tint=(0.32, 0.42, 0.50),
                             rough=0.85, normal_strength=1.0, spec=0.0)
    # the camera's grade shifts everything towards blue, so a moon that shows as warm ivory is orange here
    M["moon"] = material("Moon", "moon.png", None, tint=(1, 1, 1), emission=(1.0, 0.55, 0.33), emission_strength=5.0,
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
        self.uv_off = self.part_off()
        self.bevelled = False

    def part_off(self):
        """A whole-tile UV offset of its own. Every object gets one, and so does a part that is modelled at
        the origin and moved afterwards (a stepping stone, the snow on a roof): without it all such
        parts of an object would show the same tile cells."""
        r = uv_rng()
        return (r.randrange(64), r.randrange(64))

    def fixed_order(self):
        """bmesh hands back whatever is added after a bevel in an order that differs from run to run. The
        exporter writes meshes in bmesh order and stamps their bytes, so an unchanged scene would carry a
        new stamp every time. This puts vertices and faces in an order that depends on the geometry alone."""
        bm, uv = self.bm, self.uv
        rank = {v: i for i, v in enumerate(sorted(bm.verts, key=lambda v: tuple(v.co)))}
        bm.verts.sort(key=lambda v: rank[v])
        bm.verts.index_update()

        def where(f):
            return f.material_index, sorted((tuple(l.vert.co), tuple(l[uv].uv)) for l in f.loops)

        rank = {f: i for i, f in enumerate(sorted(bm.faces, key=where))}
        bm.faces.sort(key=lambda f: rank[f])
        bm.faces.index_update()

    def mi(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def finish(self, name, collection="Props", loc=(0, 0, 0), rot=(0, 0, 0), smooth=True, scale=(1, 1, 1)):
        me = bpy.data.meshes.new(name)
        if self.bevelled:
            self.fixed_order()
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
                 rings=1, face=None, roll=0.0):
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
        along = 1.0
        cells = tile_cells(side)
        face = face if cells and abs(z.z) < 0.9 else None
        if cells:
            # a material that mixes tile versions: the texture closes around the log on a cell border,
            # and every log starts in a different cell and at a different place along its length
            exact = around
            around = max(1, round(around * cells)) / cells
            if not face:
                along = around / exact      # stretched around a thin post, so stretched along it as well
            start = uv_rng()
            u0 = float(start.randrange(64))
            v0 = start.randrange(64) + start.random()
        if face:
            x = (Vector((0, 0, 1)) - z * z.z).normalized()     # the first corner is the top line of the log
            tile = face
        if roll and not face:
            x = Quaternion(z, roll) @ x           # split wood: every piece is turned its own way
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
                    loop[self.uv].uv = (u, v0 + kk / rings * length / tile * along)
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

    def box(self, center, size, mat, rot=(0, 0, 0), tile=1.0, bevel=0.0, uv_off=None):
        mat_i = self.mi(mat)
        before = set(self.bm.faces)
        res = bmesh.ops.create_cube(self.bm, size=1.0)
        verts = res["verts"]
        R = Euler(rot).to_matrix().to_4x4()
        Mx = Matrix.Translation(Vector(center)) @ R @ Matrix.Diagonal((*size, 1))
        bmesh.ops.transform(self.bm, matrix=Mx, verts=verts)
        if bevel > 0:
            self.bevelled = True
            edges = list({e for v in verts for e in v.link_edges})
            bmesh.ops.bevel(self.bm, geom=verts + edges, offset=bevel, segments=2, affect="EDGES", profile=0.5)
        faces = [f for f in self.bm.faces if f not in before]
        verts = list({v for f in faces for v in f.verts})
        for f in faces:
            f.material_index = mat_i
        box_uv(self.bm, self.uv, faces, tile, uv_off or self.uv_off)
        return verts

    def blob(self, center, radii, mat, subdiv=3, rough=0.15, seed=0, flat_bottom=False, tile=1.0, nscale=1.6,
             uv_off=None):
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
            f.normal_update()       # the stored normals still belong to the round ball the blob was made from
        box_uv(self.bm, self.uv, faces, tile, uv_off or self.uv_off)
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


# The two shores, each as a line of points from upstream to downstream. Where the hero camera sees them, the
# points were measured from the reference shot through that camera.
# The camera-side shore: the south side of the pool, the bank below the rune stone where the stepping stones
# start, and the bank with the ice.
NEAR_SHORE = [(-95, 45.5), (-71, 39.9), (-50.2, 33.9), (-31, 28.8), (-21.9, 26.5), (-14.9, 24.6), (-9.8, 22.4),
              (-6.7, 20.0), (-4.24, 15.53), (-2.84, 11.62), (-1.89, 8.96), (-0.08, 6.72), (0.51, 5.94), (1.03, 5.25),
              (1.22, 4.66), (1.57, 4.00), (2.09, 3.20), (2.55, 2.61), (2.99, 2.23), (3.32, 1.69), (3.55, 1.11),
              (3.75, 0.62), (3.97, 0.28), (4.22, 0.04), (4.46, -0.17), (4.67, -0.37), (5.06, -0.73), (5.7, -1.8),
              (6.9, -5.3), (12.5, -16.2), (18.7, -28.6), (22, -36)]
_NEAR_LAND = NEAR_SHORE + [(22, -400), (-400, -400), (-400, 45.5)]
_NEAR_SEGS = []
# The village shore: the far side of the wide misty pool, the west and south sides of the village's point of
# land, and the spit that carried the bridge.
FAR_SHORE = [(-90, 52), (-45, 53), (-17, 53.8), (-2, 54.0), (2.6, 51.6), (6.0, 47.8), (7.6, 41.0), (7.3, 32.5),
             (6.2, 25.5), (6.5, 22.4), (7.8, 20.8), (9.5, 20.2), (11.0, 20.0), (12.4, 18.3), (13.3, 16.0), (13.0, 13.0),
             (12.2, 10.6), (12.3, 8.4), (13.2, 7.0), (15.5, 7.2), (18.5, 8.8), (21.5, 9.6), (24.5, 8.0), (26.7, 4.7),
             (30.9, -1.9), (34.7, -8.0), (40.3, -16.0), (48, -32)]
# the village land as a closed outline: the shore, closed far outside the terrain
_FAR_LAND = FAR_SHORE + [(300, -32), (300, 400), (-90, 400)]
_FAR_SEGS = []


def _shore(x, y, line, land, segs):
    """Metres inland from a shore line (negative over the water), and how far along the line the nearest
    point lies, in metres from its upstream end. land is the shore closed into an outline of its land."""
    if not segs:
        run = 0.0
        for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
            L = math.hypot(bx - ax, by - ay)
            segs.append((ax, ay, bx - ax, by - ay, L * L, run, L))
            run += L
    best = 1e18
    along = 0.0
    for ax, ay, dx, dy, L2, run, L in segs:
        t = ((x - ax) * dx + (y - ay) * dy) / L2
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        ex = x - ax - dx * t
        ey = y - ay - dy * t
        d2 = ex * ex + ey * ey
        if d2 < best:
            best = d2
            along = run + L * t
    inside = False
    n = len(land)
    for i in range(n):
        ax, ay = land[i]
        bx, by = land[(i + 1) % n]
        if (ay > y) != (by > y) and x < ax + (bx - ax) * (y - ay) / (by - ay):
            inside = not inside
    d = math.sqrt(best)
    return (d if inside else -d), along


def far_shore(x, y):
    """Metres inland from the village shore (negative over the water and on the camera side), and how
    far along the shore the nearest point lies."""
    return _shore(x, y, FAR_SHORE, _FAR_LAND, _FAR_SEGS)


def near_shore(x, y):
    """Metres inland from the camera-side shore (negative over the water and on the village side)."""
    return _shore(x, y, NEAR_SHORE, _NEAR_LAND, _NEAR_SEGS)[0]


def far_point(along, inland=0.0):
    """The point at a distance along the village shore, moved inland by some metres (negative = into the water)."""
    if not _FAR_SEGS:
        far_shore(0.0, 0.0)
    for ax, ay, dx, dy, L2, run, L in _FAR_SEGS:
        if along <= run + L or (ax + dx, ay + dy) == FAR_SHORE[-1]:
            t = (along - run) / L
            # the land lies to the left of the direction of travel
            return Vector((ax + dx * t - dy / L * inland, ay + dy * t + dx / L * inland, 0.0))


def far_along(x, y):
    return far_shore(x, y)[1]


# level ground under the houses: (x, y, radius, height, width of the slope around it). Filled in from HOUSES
PADS = []


def ground_height(x, y):
    base = 0.3 + 0.18 * noise.noise(Vector((x * 0.08, y * 0.08, 0.3))) + 0.08 * noise.noise(Vector((x * 0.4, y * 0.4, 1.7)))
    if -12 < x < 16 and -8 < y < 20:
        base += snow_relief(x, y)
    bed = -1.4 + 0.3 * noise.noise(Vector((x * 0.2, y * 0.2, 4)))
    e = far_shore(x, y)[0]
    far_land = smoothstep(-2.5, 1.5, e)
    near_land = smoothstep(-2.6, 1.0, near_shore(x, y))     # the bank drops into the water over a few steps
    if far_land >= near_land:
        # the village side: a snow slope from the water up to the houses, then the forest hill behind them
        land = base + 0.35 * smoothstep(0, 6, e) + 0.45 * smoothstep(4, 14, e) + 0.3 * smoothstep(12, 24, e)
        # the forest hill rises behind the hall only: seen from the ford (the hero camera's place), the
        # reference keeps the mountain and the sky open to the left of it
        bearing = math.atan2(x - 0.7, y + 4.3)
        land += (max(0.0, (y - 58)) * 0.22 + max(0.0, (y - 85)) * 0.25) * smoothstep(0.27, 0.41, bearing)
        for px, py, pr, pz, blend in PADS:
            dd = math.hypot(x - px, y - py)
            if dd < pr + blend:
                k = 1.0 - smoothstep(pr, pr + blend, dd)
                land = land * (1 - k) + pz * k
        return bed * (1 - far_land) + land * far_land
    land = base + max(0.0, (y - 28)) * 0.25 * smoothstep(-6, -16, x) + max(0.0, -x - 9) * 0.12
    return bed * (1 - near_land) + land * near_land


def river_frame(s):
    """Point and unit tangent on the centreline at parameter s (0..1)."""
    total = len(RIVER) - 1
    f = max(0.0, min(0.999999, s)) * total
    i = int(f)
    t = f - i
    a = Vector((*RIVER[i], 0))
    b = Vector((*RIVER[i + 1], 0))
    return a.lerp(b, t), (b - a).normalized()


FOOTPRINTS = {}       # the prints of boots in the snow, by the half metre square they lie in
PRINT_CELL = 0.5
PRINT_REACH = 0.36    # how far from its middle a print (with its rim) changes the snow
# the trodden path from the hero camera's side of the bank up to the first stepping stone
FORD_PATH = ((0.68, -1.5), (0.8, 0.0), (0.88, 1.4), (0.98, 2.8), (1.15, 4.25))
# main() stands the wanderer and the woodpile on the ground height at these points: the newer prints (those
# with an age) keep clear of them, so neither sinks into the snow
PRINTS_KEEP_CLEAR = ((0.03, 0.62), (-2.3, 1.0))


def _make_footprints():
    rng = random.Random(4)

    def put(x, y, ang, depth, age=-1.0):
        """age runs from 0, a fresh print with steep walls and a rim of pushed-up snow, to 1, an old one
        that wind and sun have worn into a shallow soft hollow. age -1 is a soft rounded print with a low
        broad rim: the prints in and round the lantern's pool have that shape (see footprints)."""
        if age >= 0.0 and any(math.hypot(x - kx, y - ky) < PRINT_REACH for kx, ky in PRINTS_KEEP_CLEAR):
            return
        for cx in range(math.floor((x - PRINT_REACH) / PRINT_CELL), math.floor((x + PRINT_REACH) / PRINT_CELL) + 1):
            for cy in range(math.floor((y - PRINT_REACH) / PRINT_CELL), math.floor((y + PRINT_REACH) / PRINT_CELL) + 1):
                FOOTPRINTS.setdefault((cx, cy), []).append((x, y, math.cos(ang), math.sin(ang), depth, age))

    def walk(x0, y0, x1, y1, stride, age, sway=0.12, seed=0):
        """A line of prints, left and right foot in turn, as one walker left them: never quite evenly spaced,
        and each foot turned its own way."""
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / stride) + 1)
        ang = math.atan2(y1 - y0, x1 - x0)
        for i in range(n):
            t = (i + rng.uniform(-0.25, 0.25)) / (n - 1)
            x = x0 + (x1 - x0) * t + sway * math.sin(t * 4.0 + seed)
            y = y0 + (y1 - y0) * t
            side = (0.12 if i % 2 else -0.12) + rng.uniform(-0.04, 0.04)
            put(x + side * math.sin(ang), y - side * math.cos(ang), ang + rng.uniform(-0.4, 0.4), rng.uniform(0.06, 0.1),
                min(1.0, max(0.0, age + rng.uniform(-0.15, 0.15))))

    # trails: up from behind the camera to the wanderer, an older one to the stone, on to the stepping
    # stones, and one in from the right along the bank
    for (x0, y0, x1, y1, n) in ((0.4, -7.0, -0.1, 0.5, 20), (-1.6, -6.0, -2.3, 3.4, 22), (0.1, 1.2, 1.0, 4.1, 8),
                                (3.6, -1.6, 0.6, 1.3, 10), (-0.6, 0.9, -1.5, 2.6, 5), (1.9, -3.2, 1.2, 0.6, 9),
                                (-0.9, -2.4, 0.3, 0.2, 7)):
        for i in range(n):
            t = i / (n - 1)
            x = x0 + (x1 - x0) * t + 0.2 * math.sin(t * 5)
            y = y0 + (y1 - y0) * t
            side = 0.13 if i % 2 else -0.13
            ang = math.atan2(y1 - y0, x1 - x0)
            put(x + side * math.sin(ang), y - side * math.cos(ang), ang + rng.uniform(-0.2, 0.2), rng.uniform(0.05, 0.085))
    # trampled ground where people stand: around the wanderer, and in front of the stone
    for cx, cy, radius, n in ((0.0, 0.9, 1.3, 34), (-1.4, 2.6, 1.2, 30), (0.9, 3.6, 0.8, 12)):
        for _ in range(n):
            a = rng.uniform(0, 2 * math.pi)
            r = radius * math.sqrt(rng.random())
            put(cx + r * math.cos(a), cy + r * math.sin(a), rng.uniform(0, 2 * math.pi), rng.uniform(0.04, 0.08))
    # the ford is the only crossing for miles: the snow in front of it is trodden all over
    for _ in range(190):
        put(rng.uniform(-2.6, 3.0), rng.uniform(-0.4, 3.7), math.radians(rng.uniform(40, 130)), rng.uniform(0.045, 0.09))
    # the path to the ford is walked up and down every day: lane over lane of prints, the oldest worn soft.
    # Near the hero camera, where the walkers come from all over the bank, it is less worn
    for k, (lane, age) in enumerate(((-0.2, 0.85), (0.18, 0.6), (-0.04, 0.35), (0.1, 0.1))):
        for (ax, ay), (bx, by) in zip(FORD_PATH[:-1], FORD_PATH[1:]):
            L = math.hypot(bx - ax, by - ay)
            nx, ny = (by - ay) / L * lane, -(bx - ax) / L * lane
            walk(ax + nx, ay + ny, bx + nx, by + ny, 0.34, age if ay >= 0.0 else min(1.0, age + 0.35), sway=0.05, seed=k)
    # and the rest of the bank between the woodpile and the rocks is crossed every which way, down to the
    # hero camera's feet: to the woodpile, to the wanderer, along the bank to the ice
    for k, (x0, y0, x1, y1, age) in enumerate(((-2.2, -1.2, -0.3, 0.5, 0.15), (-0.7, -1.4, 2.0, 0.7, 0.3), (-2.3, -0.2, 2.1, -0.9, 0.5),
                                               (1.5, -1.4, 1.7, 1.2, 0.5), (-1.3, -1.4, 0.4, 1.9, 0.2), (0.2, 0.3, 2.3, 1.5, 0.7),
                                               (-1.9, 0.4, 0.1, -1.3, 0.3), (2.2, 0.0, -0.4, -0.4, 0.4))):
        walk(x0, y0, x1, y1, 0.36, age, seed=k)
    for _ in range(120):
        put(rng.uniform(-2.4, 2.3), rng.uniform(-1.3, 1.0), rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.09), rng.random())
    # the wanderer came up from the hero camera's side and has trodden about there since, and someone has just
    # come up past the woodpile: fresh prints, which stop short of the boots
    walk(0.4, -0.9, 0.1, 0.2, 0.34, 0.0, sway=0.05, seed=8)
    walk(-0.05, -0.8, 0.3, 0.15, 0.34, 0.1, sway=0.05, seed=9)
    walk(-1.6, -0.9, -0.6, 0.45, 0.34, 0.05, seed=10)


def footprints(x, y):
    """How deep the snow is trodden in at a point (negative on the rim of snow a boot pushes up)."""
    if not FOOTPRINTS:
        _make_footprints()
    dent = 0.0
    rim = 0.0
    for (fx, fy, ca, sa, depth, age) in FOOTPRINTS.get((math.floor(x / PRINT_CELL), math.floor(y / PRINT_CELL)), ()):
        dx = x - fx
        dy = y - fy
        if dx * dx + dy * dy > PRINT_REACH * PRINT_REACH:
            continue
        if age < 0.0:
            # soft and rounded with a low broad rim: in the pool of lantern light crisp rims would catch the
            # lamp and spread the pool
            r = ((dx * ca + dy * sa) / 0.16) ** 2 + ((dy * ca - dx * sa) / 0.075) ** 2
            if r < 1.0:
                dent = max(dent, depth * (1.0 - r * r))
            elif r < 2.6:
                rim = max(rim, 0.014 * (1.0 - abs(r - 1.8) / 0.8))
            continue
        grow = 1.0 + 0.3 * age              # an old print has crumbled and spread
        u = (dx * ca + dy * sa) / (0.15 * grow)
        v = (dy * ca - dx * sa) / (0.065 * grow)
        r = u * u + v * v
        lip = 0.028 * (1.0 - age)
        if r < 1.0:
            # steep walls that the low light of the lantern and the moon can catch on a fresh print, a soft bowl
            # on an old one; the walls rise to the rim
            t = r ** (4.0 - 3.0 * age)
            h = depth * (1.0 - 0.6 * age) * (1.0 - t) - lip * t
            if h > 0.0:
                dent = max(dent, h)
            else:
                rim = max(rim, -h)
        elif r < 3.2:
            rim = max(rim, lip * (1.0 - (r - 1.0) / 2.2) ** 1.5)
    return dent if dent > 0.0 else -rim


# the prints with an age are drawn into two pictures over this stretch of ground (see print_maps): the place
# of its corner, metres per pixel, and its width and height in pixels
PRINT_MAP = (-3.0, -1.6, 0.005, 1200, 1240)


def print_maps():
    """Draws the boot prints that have an age into two pictures for the snow material, at 5 mm where the
    terrain's grid is 4 cm: their height (the dents and rims of footprints, softened by a centimetre or so),
    which the material turns into a bump that gives the prints their steep walls, and how hard boots have
    packed the snow of their floors, an old print's less. Packed snow is darker than the loose snow round it,
    which shows the prints even where the dusk light is too flat to bring out their shape. The soft prints in
    the lantern's pool are left out. Blender only: the Unity export takes neither picture, so there the prints
    show by the terrain's shape alone."""
    import numpy as np

    def ramp(a, b, x):
        t = np.clip((x - a) / (b - a), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    def soften(a):
        p = np.pad(a, 1, mode="edge")
        return sum(p[j:j + a.shape[0], i:i + a.shape[1]] for j in range(3) for i in range(3)) / 9.0

    if not FOOTPRINTS:
        _make_footprints()
    x0, y0, step, w, h = PRINT_MAP
    dent = np.zeros((h, w), np.float32)
    rim = np.zeros((h, w), np.float32)
    packed = np.zeros((h, w), np.float32)
    done = set()
    for cell in FOOTPRINTS.values():
        for p in cell:
            fx, fy, ca, sa, depth, age = p
            if age < 0.0 or p in done:
                continue
            done.add(p)
            i0, i1 = max(0, int((fx - PRINT_REACH - x0) / step)), min(w, int((fx + PRINT_REACH - x0) / step) + 2)
            j0, j1 = max(0, int((fy - PRINT_REACH - y0) / step)), min(h, int((fy + PRINT_REACH - y0) / step) + 2)
            if i0 >= i1 or j0 >= j1:
                continue
            dx, dy = np.meshgrid(x0 + (np.arange(i0, i1) + 0.5) * step - fx, y0 + (np.arange(j0, j1) + 0.5) * step - fy)
            near = dx * dx + dy * dy <= PRINT_REACH * PRINT_REACH
            # the same shape as in footprints
            grow = 1.0 + 0.3 * age
            r = ((dx * ca + dy * sa) / (0.15 * grow)) ** 2 + ((dy * ca - dx * sa) / (0.065 * grow)) ** 2
            lip = 0.028 * (1.0 - age)
            t = np.minimum(r, 1.0) ** (4.0 - 3.0 * age)
            hh = depth * (1.0 - 0.6 * age) * (1.0 - t) - lip * t
            inside = near & (r < 1.0)
            outer = lip * np.clip(1.0 - (r - 1.0) / 2.2, 0.0, 1.0) ** 1.5
            box = (slice(j0, j1), slice(i0, i1))
            np.maximum(dent[box], np.where(inside & (hh > 0.0), hh, 0.0), out=dent[box])
            np.maximum(rim[box], np.where(inside, np.maximum(-hh, 0.0), np.where(near & (r < 3.2), outer, 0.0)), out=rim[box])
            np.maximum(packed[box], np.where(near & (r < 1.0), (1.0 - 0.6 * age) * 0.7 * ramp(0.95, 0.3, r), 0.0), out=packed[box])
    pictures = []
    for name, values in (("PrintHeight", soften(soften(np.where(dent > 0.0, -dent, rim)))), ("PrintPacked", packed)):
        picture = bpy.data.images.new(name, w, h, alpha=False, float_buffer=True, is_data=True)
        px = np.ones((h, w, 4), np.float32)
        px[..., :3] = values[..., None]
        picture.pixels.foreach_set(px.ravel())
        pictures.append(picture)
    return pictures


def path_earth(x, y):
    """0..1: the specks of frozen earth that boots bring up into the snow of the path to the ford and of the
    worn patches beside it, and the earth that shows through the thin snow along the bank on either side of
    the path's end (the terrain's "earth" attribute). Near the hero camera the snow is too deep for it."""
    near = max(ford_path(x, y), bare_earth(x, y)) * smoothstep(0.8, 1.6, y)
    inland = near_shore(x, y)
    bank = smoothstep(1.5, 0.6, inland) * smoothstep(-0.05, 0.1, inland) * smoothstep(1.2, 1.9, y) * smoothstep(2.9, 2.3, x)
    if near <= 0.0 and bank <= 0.0:
        return 0.0
    n = noise.noise(Vector((x * 9.0, y * 9.0, 4.4))) + 0.5 * noise.noise(Vector((x * 23.0, y * 23.0, 7.7)))
    return max(near * smoothstep(0.1, 0.35, n), bank * smoothstep(-0.15, 0.2, n))


# Patches where the snow is worn through to frozen earth: (x, y, radius)
BARE_EARTH = ((1.0, 3.35, 0.95), (2.3, 2.0, 0.55), (-1.6, 3.0, 0.45), (0.35, 2.2, 0.4), (1.9, 0.6, 0.35))


def bare_earth(x, y):
    """0..1: how much the frozen earth shows through the snow at a point."""
    best = 0.0
    for cx, cy, radius in BARE_EARTH:
        d = math.hypot(x - cx, y - cy) / radius
        if d < 1.3:
            ragged = 0.5 + 0.5 * noise.noise(Vector((x * 3.1, y * 3.1, 8.0))) + 0.3 * noise.noise(Vector((x * 9.0, y * 9.0, 1.0)))
            best = max(best, smoothstep(0.55, 0.25, d * (0.55 + 0.6 * ragged)))
    return best


# the worn patches on the way to the stepping stones, where boots have trodden the earth into the snow
FORD_EARTH = (BARE_EARTH[0], BARE_EARTH[3])


def build_clods():
    """Where the snow is worn thin: frozen earth and small stones showing through, in ragged patches. On the
    path to the ford (FORD_EARTH) there are none: the earth there is trodden into the snow (path_earth), among
    dry grass (see build_shrubs)."""
    b = Builder()
    rng = random.Random(8)
    for cx, cy, radius in BARE_EARTH:
        flat = (cx, cy, radius) in FORD_EARTH
        for _ in range(int(4 * radius / 0.5)):
            a = rng.uniform(0, 2 * math.pi)
            d = radius * rng.random() ** 0.7
            x0, y0 = cx + d * math.cos(a), cy + d * math.sin(a)
            if near_shore(x0, y0) < 0.2:
                continue
            for _ in range(rng.randint(1, 4)):          # a few lumps run together
                x, y = x0 + rng.uniform(-0.1, 0.1), y0 + rng.uniform(-0.08, 0.08)
                r = rng.uniform(0.03, 0.07)
                # drawn for every patch, so the lumps of the other patches stay where they were
                radii = (r * rng.uniform(1.0, 1.8), r * rng.uniform(0.7, 1.2), r * rng.uniform(0.45, 0.8))
                mat = M["earth"] if rng.random() < 0.75 else M["stone"]
                seed = rng.randint(0, 999)
                if not flat:
                    b.blob((x, y, ground_height(x, y) + r * 0.12), radii, mat, subdiv=2, rough=0.6, seed=seed, nscale=3.5)
    return b.finish("BareEarth", "Props")


def stone_mound(x, y):
    """The snow is heaped against the foot of the rune stone, on the side the lantern lights."""
    return 0.3 * math.exp(-((x + 1.85) ** 2 + (y - 3.3) ** 2) / (2 * 0.7 ** 2))


def bank_mound(x, y):
    """A boulder under a deep cap of snow, on the near bank beside the ice (bottom right of the hero shot)."""
    return 0.26 * math.exp(-(((x - 2.9) / 0.62) ** 2 + ((y + 0.62) / 0.5) ** 2) / 2)


def trodden(x, y):
    """0..1: how much the snow is churned up by feet: most on the way from the hero camera to the ford."""
    return smoothstep(1.0, 0.55, math.hypot((x - 0.2) / 3.4, (y - 1.6) / 2.8))


def ford_path(x, y):
    """0..1: how much a point lies on the trodden path up to the stepping stones (FORD_PATH)."""
    if y < FORD_PATH[0][1] - 0.6 or y > FORD_PATH[-1][1] + 0.6:
        return 0.0
    best = 9.0
    for (ax, ay), (bx, by) in zip(FORD_PATH[:-1], FORD_PATH[1:]):
        dx, dy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(x - ax - dx * t, y - ay - dy * t))
    return smoothstep(0.55, 0.3, best + 0.08 * noise.noise(Vector((x * 1.7, y * 1.7, 6.1))))


def snow_relief(x, y):
    """Wind-packed, trodden snow near the ford: soft heaps, hard little clods, and the prints of boots."""
    n1 = noise.noise(Vector((x * 1.1, y * 1.1, 2.2)))
    n2 = noise.noise(Vector((x * 2.7, y * 2.7, 3.1)))
    n3 = noise.noise(Vector((x * 6.5, y * 6.5, 5.3)))
    path = ford_path(x, y)
    # kicked-up lumps where feet go, and the path itself packed down a little below the snow beside it
    churn = (0.03 * trodden(x, y) + 0.025 * path) * noise.noise(Vector((x * 8.0, y * 8.0, 9.1)))
    return (0.085 * n1 + 0.05 * (1.0 - abs(n2)) + 0.02 * n3 + churn - 0.03 * path - footprints(x, y) - 0.05 * bare_earth(x, y)
            + stone_mound(x, y) + bank_mound(x, y))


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
    # finest where the hero camera sees trodden snow close up: 4 cm, so a boot print keeps its edges
    xs = sorted(set([round(-80 + i * 1.6, 3) for i in range(101)] + [round(-14 + i * 0.12, 3) for i in range(268)]
                    + [round(-3.6 + i * 0.04, 3) for i in range(171)] + [round(3.26 + i * 0.06, 3) for i in range(36)]))
    ys = sorted(set([round(-25 + i * 1.6, 3) for i in range(141)] + [round(-8 + i * 0.12, 3) for i in range(160)]
                    + [round(11.2 + i * 0.25, 3) for i in range(60)] + [round(-1.0 + i * 0.06, 3) for i in range(10)]
                    + [round(-0.4 + i * 0.04, 3) for i in range(86)] + [round(3.06 + i * 0.06, 3) for i in range(77)]))
    xs = [x for x in xs if -80 <= x <= 80]
    ys = [y for y in ys if -25 <= y <= 200]
    # where the snow material draws the prints and the earth of the path (Blender only: the Unity export takes
    # no vertex attributes)
    prints = b.bm.verts.layers.float.new("prints")
    earth = b.bm.verts.layers.float.new("earth")
    x0, y0, step, w, h = PRINT_MAP
    grid = []
    for y in ys:
        row = []
        for x in xs:
            v = b.bm.verts.new((x, y, ground_height(x, y)))
            if x0 <= x <= x0 + w * step and y0 <= y <= y0 + h * step:
                v[prints] = 1.0
                v[earth] = path_earth(x, y)
            row.append(v)
        grid.append(row)
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            f = b.bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            cx, cy = xs[i], ys[j]
            # the village bank catches the warm village light: a less saturated snow there
            f.material_index = mi_far if far_shore(cx, cy)[0] > -3.0 else mi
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


# the white water below the ford: (middle, downstream direction, length, width) of the sheet of foam
RAPIDS = ((9.0, 4.5), (0.5, -0.866), 16.0, 14.0)
# the line of the stepping stones, as (direction across it, pointing downstream) . (x, y) = RAPIDS_FROM: the
# water turns from a mirror to broken water over a few metres below it
RAPIDS_ACROSS = (0.79, -0.61)
RAPIDS_FROM = -1.1


def build_rapids():
    """Streaks of foam and ripples on the fast water below the stepping stones. The sheet lies just on the
    water; its picture fades out towards its edges."""
    (cx, cy), (dx, dy), length, width = RAPIDS
    b = Builder()
    mi = b.mi(M["foam"])
    d = Vector((dx, dy, 0)).normalized()
    s = Vector((-d.y, d.x, 0))
    c = Vector((cx, cy, -0.035))
    corners = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
    f = b.bm.faces.new([b.bm.verts.new(c + d * (u * length) + s * (v * width)) for u, v in corners])
    f.material_index = mi
    for loop, (u, v) in zip(f.loops, corners):
        loop[b.uv].uv = (u + 0.5, v + 0.5)
    return b.finish("RapidsFoam", "Terrain", smooth=False)


def build_forest_shade():
    """The fast water below the ford mirrors the steep, dark forest that stands beyond the right edge of the hero
    shot. That hillside is not built, so a dark wall stands where it would be: only mirrors see it, neither the
    camera nor the light does. Its top rises to the right like the hill's skyline."""
    b = Builder()
    mi = b.mi(M["shade"])
    dist = 160.0
    # (bearing from the hero camera in degrees right of north, how high the skyline stands there in degrees)
    line = ((17, 0.5), (19, 14), (21, 30), (24, 45), (28, 58), (40, 66), (80, 66), (88, 1))
    top, foot = [], []
    for bearing, rise in line:
        a = math.radians(bearing)
        x, y = CAM_XY[0] + dist * math.sin(a), CAM_XY[1] + dist * math.cos(a)
        foot.append(b.bm.verts.new((x, y, -3.0)))
        top.append(b.bm.verts.new((x, y, 2.8 + dist * math.tan(math.radians(rise)))))
    for i in range(len(line) - 1):
        f = b.bm.faces.new((foot[i], foot[i + 1], top[i + 1], top[i]))
        f.material_index = mi
        for loop in f.loops:
            loop[b.uv].uv = (0.0, 0.0)
    ob = b.finish("ForestShade", "Atmosphere", smooth=False)
    ob.visible_camera = False
    ob.visible_diffuse = False
    ob.visible_shadow = False
    ob.visible_transmission = False
    ob.visible_volume_scatter = False
    return ob


def build_reflections():
    """The village lamps mirrored in the pool: columns of broken light lying on the water below the lamps,
    where the reference shot shows them. A flat mirror would give them
    for free; the pool is a rippled one under mist, where a path tracer finds only sparks, so they are laid
    on the water as pictures. They are part of the hero shot's atmosphere and stay out of the Unity scene,
    where the water makes its own."""
    b = Builder()
    mi = b.mi(M["reflection"])
    z = -0.03
    # (place across the picture, far and near end down the picture, width across the picture)
    for fx, y_far, y_near, wide in ((0.41, 0.405, 0.475, 0.017), (0.49, 0.405, 0.48, 0.017), (0.55, 0.41, 0.505, 0.021),
                                    (0.65, 0.425, 0.47, 0.015)):
        corners = (frame_point(fx - wide / 2, y_near, z), frame_point(fx + wide / 2, y_near, z),
                   frame_point(fx + wide / 2, y_far, z), frame_point(fx - wide / 2, y_far, z))
        f = b.bm.faces.new([b.bm.verts.new(q) for q in corners])
        f.material_index = mi
        for loop, uv in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
            loop[b.uv].uv = uv
    ob = b.finish("LampReflections", "Atmosphere", smooth=False)
    ob.visible_diffuse = False
    ob.visible_glossy = False
    ob.visible_shadow = False
    ob.visible_transmission = False
    ob.visible_volume_scatter = False
    return ob


# ============================================================== props near the camera
# the rune stone's outline as the reference shot shows it, in metres from the middle of its foot and seen from
# the hero camera: (height, left edge, the line the carved band follows up the face, right edge)
STONE_OUTLINE = ((-0.30, -0.62, -0.02, 0.56), (0.00, -0.58, 0.00, 0.56), (0.45, -0.51, 0.03, 0.585), (1.12, -0.44, 0.075, 0.59),
                 (1.77, -0.31, 0.115, 0.60), (2.14, -0.215, 0.14, 0.61), (2.41, -0.12, 0.158, 0.575),
                 (2.63, -0.02, 0.172, 0.535), (2.74, 0.12, 0.18, 0.50), (2.82, 0.23, 0.26, 0.46), (2.88, 0.31, 0.33, 0.42),
                 (2.92, 0.352, 0.36, 0.388))
STONE_BAND = (-0.02, 0.40, 0.06, 2.40)    # the carved band: its left edge from that line, width, lowest and highest point


def stone_outline(z):
    for (z0, l0, g0, r0), (z1, l1, g1, r1) in zip(STONE_OUTLINE[:-1], STONE_OUTLINE[1:]):
        if z <= z1:
            t = min(1.0, max(0.0, (z - z0) / (z1 - z0)))
            return l0 + (l1 - l0) * t, g0 + (g1 - g0) * t, r0 + (r1 - r0) * t
    return STONE_OUTLINE[-1][1:]


def stone_ring(z):
    """One level of the stone, seen from above: (x, y, kind) round the stone, y towards the back.
    kind: "c" the broad front, which carries the carving, "o" the ends and the back."""
    xl, xg, xr = stone_outline(z)
    xg = min(max(xg, xl + 0.012), xr - 0.012)
    w = min(1.0, max(0.12, (xr - xl) / 0.75))
    pts = []
    for i in range(15):                                   # the front: one broad face, bowed towards the camera
        s = i / 14
        pts.append((xl + (xr - xl) * s, (-0.06 - 0.13 * math.sin(math.pi * s) ** 0.7 - 0.05 * s) * w, "c"))
    pts.append((xr + 0.02 * w, 0.07 * w, "o"))            # the right end
    c, d = (xr - 0.05 * w, 0.23 * w), (xl + 0.06 * w, 0.25 * w)
    for i in range(7):                                    # the back
        s = i / 6
        pts.append((c[0] + (d[0] - c[0]) * s, c[1] + (d[1] - c[1]) * s + 0.03 * w * math.sin(math.pi * s), "o"))
    pts.append((xl - 0.015 * w, 0.14 * w, "o"))           # the left end
    return pts, xg, w


def build_runestone():
    """The rune stone: a tall rough slab that leans to the right and ends in a point. Its front is one broad
    face, as the rock split; the serpent band is cut into its right half, where the lantern hangs, and the
    left half falls away into the dusk. The stone is modelled as the hero camera sees it (x to the right,
    -y towards the camera); main() turns it to face the camera."""
    b = Builder()
    carve = b.bm.loops.layers.uv.new("Carving")
    mi_stone = b.mi(M["runestone"])
    levels = [STONE_OUTLINE[0][0] + i * (STONE_OUTLINE[-1][0] - STONE_OUTLINE[0][0]) / 38 for i in range(39)]
    gap, band_w, band_lo, band_hi = STONE_BAND
    rings = []
    for z in levels:
        pts, xg, w = stone_ring(z)
        cx = sum(p[0] for p in pts) / len(pts)
        ring = []
        around = 0.0
        prev = None
        for x, y, kind in pts:
            # rough rock all round; the front is a little smoother, so the carving reads
            out = Vector((x - cx, y - 0.0, 0)).normalized()
            n1 = noise.noise(Vector((x * 2.2, y * 2.2, z * 1.6)))
            n2 = noise.noise(Vector((x * 7.0 + 3, y * 7.0, z * 5.0)))
            amp = 0.028 if kind == "c" else 0.045
            co = Vector((x, y, z)) + out * (amp * n1 + amp * 0.5 * n2) * w
            if prev is not None:
                around += (co - prev).length
            prev = co
            v = b.bm.verts.new(co)
            ring.append((v, kind, around, ((x - xg - gap) / band_w, (z - band_lo) / (band_hi - band_lo))))
        rings.append((ring, around + (ring[0][0].co - prev).length))
    n = len(rings[0][0])
    for (r0, len0), (r1, len1) in zip(rings[:-1], rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            f = b.bm.faces.new((r0[i][0], r0[j][0], r1[j][0], r1[i][0]))
            front = r0[i][1] != "o" and r0[j][1] != "o"
            f.material_index = mi_stone
            corners = ((r0, i, len0), (r0, j, len0), (r1, j, len1), (r1, i, len1))
            for loop, (r, k, total) in zip(f.loops, corners):
                u = total if (k == 0 and i == n - 1) else r[k][2]
                # the rock picture wrapped round the stone: one sheet covers 2.2 m
                loop[b.uv].uv = (u / 2.2, loop.vert.co.z / 2.2 + 0.3)
                # the carving's picture only exists on the front: elsewhere it is parked outside the picture
                loop[carve].uv = r[k][3] if front else (-1.0, -1.0)
    top = b.bm.faces.new([v for v, _, _, _ in rings[-1][0]])
    top.material_index = mi_stone
    for loop in top.loops:
        loop[b.uv].uv = (loop.vert.co.x / 2.2, loop.vert.co.y / 2.2)
        loop[carve].uv = (-1.0, -1.0)
    bmesh.ops.recalc_face_normals(b.bm, faces=b.bm.faces)
    # a little snow has caught on the slanting shoulder, just under the point
    for k in range(7):
        z = 2.66 + 0.26 * k / 6
        xl, _, xr = stone_outline(z)
        wd = min(1.0, max(0.12, (xr - xl) / 0.75))
        b.blob((xl + 0.06, 0.07 * wd, z + 0.012), (0.12, 0.13 * wd + 0.03, 0.03), M["snowcap"], subdiv=2, rough=0.2, seed=60 + k)
    ob = b.finish("RuneStone", "Props")
    # the serpent band is cut into the dressed face by a displacement driven by the runes mask
    front = ob.vertex_groups.new(name="front")
    rock = ob.vertex_groups.new(name="rock")
    me = ob.data
    stone_slots = {i for i, m in enumerate(me.materials) if m == M["runestone"]}
    carve_uv = me.uv_layers["Carving"].data
    for poly in me.polygons:
        if poly.material_index not in stone_slots:
            continue
        rock.add(list(poly.vertices), 1.0, "REPLACE")
        if all(carve_uv[li].uv[0] > -0.5 for li in poly.loop_indices):
            front.add(list(poly.vertices), 1.0, "REPLACE")
    sub = ob.modifiers.new("Subdiv", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 3
    # the rock is rough: lumps the size of a fist and a grain over them, pushed in and out of the smooth shape
    for name, kind, size, strength in (("Lumps", "CLOUDS", 0.22, 0.07), ("Grain", "CLOUDS", 0.05, 0.016)):
        rt = bpy.data.textures.new("Rock" + name, kind)
        rt.noise_scale = size
        rt.noise_depth = 2
        rough = ob.modifiers.new("Rock" + name, "DISPLACE")
        rough.texture = rt
        rough.texture_coords = "LOCAL"
        rough.strength = strength
        rough.mid_level = 0.5
        rough.vertex_group = "rock"
    tex = bpy.data.textures.new("RunesMask", "IMAGE")
    tex.image = image("runes_mask.png", color=False)
    tex.extension = "CLIP"
    disp = ob.modifiers.new("Carve", "DISPLACE")
    disp.texture = tex
    disp.texture_coords = "UV"
    disp.uv_layer = "Carving"
    disp.strength = -0.03
    disp.mid_level = 0.0
    disp.vertex_group = "front"
    # darker grooves: the mask is multiplied into the stone colour as well
    nt = M["runestone"].node_tree
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = image("runes_mask.png", color=False)
    t.extension = "CLIP"
    uvn = nt.nodes.new("ShaderNodeUVMap")
    uvn.uv_map = "Carving"
    nt.links.new(uvn.outputs["UV"], t.inputs["Vector"])
    bsdf = nt.nodes["Principled BSDF"]
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MIX"
    src = bsdf.inputs["Base Color"].links[0].from_socket
    nt.links.new(src, mix.inputs[6])
    mix.inputs[7].default_value = (*lin("120c08"), 1)
    nt.links.new(t.outputs["Color"], mix.inputs["Factor"])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    # Unity draws the carving with the same picture as two detail maps on the "Carving" UV set (see texgen.py)
    MATSPEC["RuneStone"].update(detail_albedo="runes_detail_albedo.png", detail_normal="runes_detail_normal.png")
    return ob


def wire(b, pts, radius, segs=6, mat=None):
    """A bent iron rod through a list of points."""
    pts = [Vector(p) for p in pts]
    for p, q in zip(pts[:-1], pts[1:]):
        b.cylinder(p, q, radius, segs=segs, side=mat or M["iron"])


def build_lantern(root, hang):
    """An iron arm let into the rune stone, and a storm lantern hanging from its hook by a tall wire bail.
    root: where the arm leaves the stone. hang: the point of the arm that the lantern hangs under.
    Returns the lantern and the place of its flame (both in the stone's own coordinates)."""
    b = Builder()
    root, hang = Vector(root), Vector(hang)
    along = (hang - root).normalized()
    side = Vector((1, 0, 0))                    # the bail and the hook lie across the hero camera's view
    up = Vector((0, 0, 1))
    tip = hang + along * 0.09
    b.cylinder(root, hang, 0.021, 0.017, segs=8, side=M["iron"], cap=M["iron"])
    b.cylinder(hang, tip, 0.017, 0.006, segs=8, side=M["iron"], cap=M["iron"])           # hammered to a point
    b.cylinder(root - along * 0.02, root + along * 0.025, 0.05, 0.035, segs=10, side=M["iron"], cap=M["iron"])   # collar
    # the smith drew the end of the arm out and curled it up and back into a scroll
    centre = tip + up * 0.06
    scroll = []
    for i in range(18):
        a = -math.pi / 2 + 1.55 * 2 * math.pi * i / 17
        r = 0.06 * (1.0 - 0.7 * i / 17)
        scroll.append(centre + along * r * math.cos(a) + up * r * math.sin(a))
    wire(b, scroll, 0.009)
    # the hook: down from the arm, round and back up
    h0 = hang - along * 0.05 - up * 0.015
    hook = [h0, h0 - up * 0.07]
    centre = h0 - up * 0.07 + side * 0.045
    for i in range(1, 10):
        a = math.pi * (1.0 + 1.25 * i / 9)
        hook.append(centre + side * 0.045 * math.cos(a) - up * 0.045 * math.sin(a) * -1.0)
    wire(b, hook, 0.011)
    low = min(hook, key=lambda p: p.z)
    axis = Vector((low.x, low.y, 0))
    # heights of the lantern's parts, measured down from the hook
    z_bail = low.z + 0.012
    z_knob = z_bail - 0.20
    z_cap = z_knob - 0.05
    z_shoulder = z_cap - 0.17
    z_glass = z_shoulder - 0.30
    z_foot = z_glass - 0.10

    def at(z, r=0.0, a=0.0):
        return axis + Vector((r * math.cos(a), r * math.sin(a), z))

    # the bail: a tall wire arch from shoulder to shoulder, over the hook
    arch = []
    for i in range(15):
        a = math.pi * i / 14
        arch.append(at(z_shoulder + 0.02, 0, 0) + side * 0.098 * math.cos(a) + up * (z_bail - z_shoulder - 0.02) * math.sin(a) ** 0.8)
    wire(b, arch, 0.006, segs=5)
    # vent cap: knob, chimney, and a dome down to the shoulder ring
    b.blob(at(z_knob), (0.022, 0.022, 0.026), M["iron"], subdiv=2, rough=0.0)
    b.cylinder(at(z_cap), at(z_knob - 0.015), 0.034, 0.02, segs=10, side=M["iron"], cap=M["iron"])
    b.cylinder(at(z_cap - 0.06), at(z_cap), 0.066, 0.036, segs=12, side=M["iron"], cap=M["iron"])
    b.cylinder(at(z_shoulder + 0.015), at(z_cap - 0.06), 0.09, 0.066, segs=12, side=M["iron"], cap=M["iron"])
    b.cylinder(at(z_shoulder - 0.012), at(z_shoulder + 0.015), 0.098, 0.098, segs=12, side=M["iron"], cap=M["iron"])
    # the glass: a barrel, with wire guards round it
    mid = (z_shoulder + z_glass) / 2
    b.cylinder(at(z_glass), at(mid), 0.074, 0.088, segs=12, side=M["glass"], cap=None)
    b.cylinder(at(mid), at(z_shoulder - 0.012), 0.088, 0.074, segs=12, side=M["glass"], cap=None)
    for z, r in ((z_glass + 0.075, 0.094), (mid, 0.099), (z_shoulder - 0.085, 0.094)):
        wire(b, [at(z, r, 2 * math.pi * i / 12) for i in range(13)], 0.0045, segs=4)
    for i in range(4):
        a = 2 * math.pi * i / 4 + math.pi / 4
        wire(b, [at(z_glass, 0.085, a), at(mid, 0.099, a), at(z_shoulder - 0.012, 0.085, a)], 0.0045, segs=4)
    # the fount: a rim under the glass and a bowl below it
    b.cylinder(at(z_glass - 0.03), at(z_glass), 0.104, 0.098, segs=12, side=M["iron"], cap=M["iron"])
    b.cylinder(at(z_foot), at(z_glass - 0.03), 0.055, 0.104, segs=12, side=M["iron"], cap=M["iron"])
    # burner and flame
    b.cylinder(at(z_glass), at(z_glass + 0.06), 0.024, segs=8, side=M["iron"], cap=M["iron"])
    b.blob(at(z_glass + 0.125), (0.026, 0.026, 0.065), M["flame"], subdiv=2, rough=0.05)
    ob = b.finish("Lantern", "Props")
    ob.visible_shadow = False  # the candle light must pass through the glass and the guards
    return ob, at(z_glass + 0.14)


def build_woodpile(origin, rows=8, cols=22, length=0.85, r=0.05):
    """A stack of split firewood under snow. The pieces lie along local Y with their cut ends at y = 0, the
    side the hero camera sees: pale wedges and quarters of wood with a rim of bark, the height of a hand."""
    b = Builder()
    o = Vector(origin)
    rng = random.Random(3)
    for k in range(rows):
        n = cols - (k % 2)
        for i in range(n):
            if k == rows - 1 and rng.random() < 0.2:
                continue                # gaps in the top row, where pieces have been taken
            rr = r * rng.uniform(0.9, 1.2)
            x = (i + (k % 2) * 0.5) * 2 * r + rng.uniform(-0.012, 0.012)
            z = r + k * 2 * r * 0.84 + rng.uniform(-0.01, 0.01)
            y0 = rng.uniform(-0.08, 0.05)
            p0 = o + Vector((x, y0, z))
            p1 = o + Vector((x + rng.uniform(-0.02, 0.02), length + rng.uniform(-0.1, 0.08), z + rng.uniform(-0.015, 0.015)))
            b.cylinder(p0, p1, rr * 1.15, segs=rng.choice((3, 3, 3, 4, 4, 5)), side=M["firewood"], cap=M["woodend"], tile=0.8,
                       jitter=0.25, seed=k * 31 + i, roll=rng.uniform(0, 2 * math.pi))
    # lumpy snow on top, as it fell: a low heap on every few pieces, none of it hiding the cut ends
    w = cols * 2 * r
    top = r + (rows - 1) * 2 * r * 0.84 + r
    lumps = 15
    for i in range(lumps):
        for j, yc in enumerate((0.2, 0.5, 0.8)):
            b.blob(o + Vector((w * (i + 0.5 + 0.3 * ((j % 2) - 0.5) + rng.uniform(-0.15, 0.15)) / lumps, length * yc, top - 0.01)),
                   (w / lumps * rng.uniform(0.7, 1.05), length * rng.uniform(0.17, 0.21), rng.uniform(0.05, 0.12)),
                   M["snowcap"], subdiv=3, rough=0.45, seed=40 + i * 3 + j, flat_bottom=True)
    b.blob(o + Vector((w + 0.1, length * 0.5, 0.0)), (0.24, length * 0.55, 0.16), M["snowcap"], subdiv=3, rough=0.3, seed=50,
           flat_bottom=True)
    return b.finish("Woodpile", "Props")


def build_fence(points, height=1.15, seed=0, rails=(0.2, 0.39, 0.58, 0.77, 0.96), post=1.0, snow=(0.06, 0.035),
                thick=0.055, wood="bark"):
    """A rail fence. rails: heights of the rails as parts of the fence's height. post: how far the posts
    stand above that height. snow: half width and thickness of the snow lying on each rail. thick: the
    radius of a rail. wood: what the rails are made of."""
    b = Builder()
    rng = random.Random(seed)
    pts = [Vector(p) for p in points]
    for p in pts:
        top = p + Vector((rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), height * post + rng.uniform(-0.05, 0.1)))
        b.cylinder(p + Vector((0, 0, -0.3)), top, 0.07, 0.06, segs=8, side=M["bark"], cap=M["logend"], tile=0.6)
        b.blob(top + Vector((0, 0, 0.03)), (0.08, 0.08, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=rng.randint(0, 99))
    for a, c in zip(pts[:-1], pts[1:]):
        for h in rails:
            z0 = Vector((0, 0, h * height + rng.uniform(-0.05, 0.05)))
            z1 = Vector((0, 0, h * height + rng.uniform(-0.05, 0.05)))
            d = (c - a).normalized() * 0.12
            b.cylinder(a + z0 - d, c + z1 + d, thick, segs=7, side=M[wood], cap=M["logend"], tile=0.8, jitter=0.15,
                       seed=rng.randint(0, 999))
            mid = (a + c) / 2 + (z0 + z1) / 2 + Vector((0, 0, thick))
            L = (c - a).length
            ang = math.atan2((c - a).y, (c - a).x)
            vs = b.blob(Vector((0, 0, 0)), (L * 0.5, snow[0], snow[1]), M["snowcap"], subdiv=2, rough=0.25,
                        seed=rng.randint(0, 99), flat_bottom=True, uv_off=b.part_off())
            R = Matrix.Translation(mid) @ Matrix.Rotation(ang, 4, "Z")
            bmesh.ops.transform(b.bm, matrix=R, verts=vs)
    return b.finish("Fence_%d" % seed, "Props")


def build_stepping_stones(path):
    """Slabs of dark rock standing in the ford: flat-topped, square-cut blocks that the river has worn round at
    the corners, each with patches of frost on its top that leave the rock bare between them and at the edges.
    path: (x, y, top height, width, depth, turn)."""
    b = Builder()
    rng = random.Random(11)
    for i, (x, y, top, wx, wy, rot) in enumerate(path):
        h = top + 0.75                      # the slab stands on the river bed
        off = Vector((i * 3.1, i * 1.7, 0))
        flat = h * 0.5 * 0.93               # the level of the top, from the slab's middle
        vs = b.blob((0, 0, 0), (1, 1, 1), M["boulder"], subdiv=4, rough=0.0)
        for v in vs:
            n = v.co.normalized()
            # a ball squared off: steep sides, blunt corners and a level top, all of it worn and dented
            co = Vector((math.copysign(abs(n.x) ** 0.5, n.x) * wx * 0.5, math.copysign(abs(n.y) ** 0.5, n.y) * wy * 0.5,
                         math.copysign(abs(n.z) ** 0.3, n.z) * h * 0.5))
            q = n * 1.9 + off
            co += Vector((0.07 * noise.noise(q), 0.07 * noise.noise(q + Vector((5, 0, 0))), 0.0))
            co += n * 0.04 * noise.noise(n * 5.5 + off)
            co.z = min(co.z, flat + 0.012 * noise.noise(Vector((co.x * 3.0, co.y * 3.0, 0.0)) + off))
            v.co = co
        faces = list({f for v in vs for f in v.link_faces})
        for f in faces:
            f.normal_update()
        box_uv(b.bm, b.uv, faces, 0.7, b.part_off())
        R = Matrix.Translation((x, y, top - flat)) @ Matrix.Rotation(rot, 4, "Z") @ \
            Matrix.Rotation(rng.uniform(-0.05, 0.05), 4, "X")
        bmesh.ops.transform(b.bm, matrix=R, verts=vs)
        for _ in range(rng.randint(4, 6)):
            cap = b.blob((rng.uniform(-0.28, 0.28) * wx, rng.uniform(-0.28, 0.28) * wy, 0.0),
                         (wx * rng.uniform(0.13, 0.24), wy * rng.uniform(0.13, 0.24), rng.uniform(0.02, 0.035)), M["snowcap"],
                         subdiv=2, rough=0.5, seed=rng.randint(0, 999), nscale=2.2, flat_bottom=True, uv_off=b.part_off())
            bmesh.ops.transform(b.bm, matrix=Matrix.Translation((x, y, top + 0.004)) @ Matrix.Rotation(rot, 4, "Z"), verts=cap)
    return b.finish("SteppingStones", "Props")


def snow_on_log(b, p0, p1, radius, seed, cover=0.8):
    """A ridge of snow lying along the top of a log."""
    p0, p1 = Vector(p0), Vector(p1)
    dd = p1 - p0
    vs = b.blob((0, 0, 0), (dd.length * 0.5 * cover, radius * 0.95, radius * 0.62), M["snowcap"], subdiv=3, rough=0.3,
                seed=seed, flat_bottom=True, uv_off=b.part_off())
    R = Matrix.Translation((p0 + p1) / 2 + Vector((0, 0, radius * 0.72))) @ Matrix.Rotation(math.atan2(dd.y, dd.x), 4, "Z") @ \
        Matrix.Rotation(-math.atan2(dd.z, dd.xy.length), 4, "Y")
    bmesh.ops.transform(b.bm, matrix=R, verts=vs)


def build_bridge():
    """The wrecked log bridge: a crib pier at the end of the stepping stones that still carries a few
    metres of deck, and beyond it fallen logs and leaning posts across to the spit on the village side.
    Everything is placed where the reference shot shows it (frame_point)."""
    b = Builder()
    rng = random.Random(21)

    def log(p0, p1, r, seed, snow=True, mat="oldlog"):
        b.cylinder(p0, p1, r, r * rng.uniform(0.8, 0.95), segs=10, side=M[mat], cap=M["logend"], tile=0.8, jitter=0.1,
                   seed=seed)
        if snow:
            snow_on_log(b, p0, p1, r, seed + 1)

    # the crib: two layers of thick logs, the lower ones pointing at the camera with their ends showing
    crib = frame_point(0.668, 0.517, 0.0)
    axis = (frame_point(0.80, 0.458, 0.0) - frame_point(0.661, 0.492, 0.0)).normalized()     # along the deck
    across = Vector((-axis.y, axis.x, 0))
    for k in range(4):
        c = crib + axis * (k - 1.5) * 0.52
        log(c - across * 1.5 + Vector((0, 0, 0.02)), c + across * 1.3 + Vector((0, 0, 0.06)), 0.23, 300 + k, snow=False)
    for k in range(3):
        c = crib + across * (k - 1) * 0.95 + Vector((0, 0, 0.36))
        log(c - axis * 1.25, c + axis * 1.35, 0.17, 310 + k, snow=k == 0)
    # the deck: old logs side by side. It has come loose: it rises towards its far end and tips towards the
    # camera, so the hero shot sees the logs lying next to each other, each under its own ridge of snow
    a_mid = frame_point(0.648, 0.502, 0.7)
    c_mid = frame_point(0.80, 0.44, 1.0)
    side = Vector((0, 0, 1)).cross(c_mid - a_mid).normalized()
    half = side * 0.8 + Vector((0, 0, 0.12))
    a0, a1, c0, c1 = a_mid - half, a_mid + half, c_mid - half, c_mid + half
    n = 8
    for i in range(n):
        t = (i + 0.5) / n
        p0 = a0.lerp(a1, t) + Vector((0, 0, rng.uniform(-0.02, 0.02)))
        p1 = c0.lerp(c1, t) + Vector((0, 0, rng.uniform(-0.03, 0.03)))
        p0, p1 = p1 + (p0 - p1) * rng.uniform(0.94, 1.08), p0 + (p1 - p0) * rng.uniform(0.88, 1.06)
        b.cylinder(p0, p1, 0.105, 0.095, segs=10, side=M["oldlog"], cap=M["logend"], tile=0.8, jitter=0.1, seed=330 + i)
        if i not in (2, 6):         # the snow has slid off two of them
            lo, hi = sorted((rng.uniform(0.0, 0.3), rng.uniform(0.7, 1.0)))
            snow_on_log(b, p0.lerp(p1, lo), p0.lerp(p1, hi), 0.105, 340 + i, cover=0.95)
    # posts still standing: (frame x, frame y of the foot, height, lean)
    for i, (fx, fy, h, lean) in enumerate(((0.835, 0.494, 1.45, 0.02), (0.682, 0.478, 0.9, -0.1), (0.718, 0.462, 0.75, 0.3),
                                           (0.590, 0.489, 0.6, 0.06), (0.6415, 0.494, 0.38, -0.05), (0.88, 0.47, 0.7, 0.2))):
        foot = frame_point(fx, fy, -0.05)
        top = foot + Vector((lean * h, lean * 0.3 * h, h))
        b.cylinder(foot + Vector((0, 0, -0.9)), top, 0.085, 0.075, segs=8, side=M["oldlog"], cap=M["logend"], tile=0.8, seed=400 + i)
        b.blob(top + Vector((0, 0, 0.03)), (0.09, 0.09, 0.05), M["snowcap"], subdiv=2, rough=0.25, seed=410 + i)
    # the fallen span: (frame x, y, height) of both ends, and the log's radius
    fallen = (((0.763, 0.489, 0.35), (0.862, 0.510, 0.2), 0.17), ((0.760, 0.556, 0.05), (0.8635, 0.497, 0.55), 0.13),
              ((0.820, 0.593, -0.1), (0.895, 0.476, 1.25), 0.085), ((0.850, 0.566, 0.12), (1.03, 0.560, 0.16), 0.2),
              ((0.800, 0.462, 0.5), (0.90, 0.488, 0.25), 0.12), ((0.812, 0.474, 0.42), (0.93, 0.512, 0.15), 0.11),
              ((0.74, 0.498, 0.3), (0.83, 0.525, 0.12), 0.12), ((0.87, 0.455, 0.6), (0.97, 0.50, 0.3), 0.1),
              ((0.78, 0.53, 0.0), (0.845, 0.47, 0.5), 0.09), ((0.88, 0.53, 0.05), (0.99, 0.515, 0.25), 0.12),
              ((0.70, 0.505, 0.15), (0.765, 0.528, 0.0), 0.1),
              ((0.70, 0.55, 0.05), (0.79, 0.50, 0.3), 0.1), ((0.905, 0.545, 0.1), (1.02, 0.50, 0.4), 0.14),
              ((0.83, 0.445, 0.5), (0.915, 0.46, 0.35), 0.1), ((0.93, 0.58, 0.0), (1.04, 0.545, 0.2), 0.16),
              ((0.72, 0.52, 0.1), (0.80, 0.575, 0.0), 0.11))

    def icicles(p0, p1, r, count):
        """A few icicles under a log, where it hangs clear of the water."""
        for _ in range(count):
            q = p0.lerp(p1, rng.random())
            room = q.z - r + 0.05
            if room < 0.12:
                continue
            ln = min(room, rng.uniform(0.1, 0.35))
            top = q - Vector((0, 0, r * 0.85))
            b.cylinder(top, top - Vector((rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), ln)), 0.02, 0.003, segs=5,
                       side=M["iceshelf"])

    def ice_heap(fx, fy, half, count):
        """Ice that has grown where logs lie in the current: a low heap of frozen foam with shards standing on it."""
        c = frame_point(fx, fy, -0.03)
        for _ in range(count):
            q = c + Vector((rng.uniform(-half, half), rng.uniform(-half * 0.5, half * 0.5), 0.0))
            rr = rng.uniform(0.14, 0.26)
            b.blob((q.x, q.y, -0.02), (rr * 1.3, rr, rr * rng.uniform(0.45, 0.8)), M["iceshelf"], subdiv=2, rough=0.5,
                   seed=rng.randint(0, 999), nscale=2.6, flat_bottom=True)
            for _ in range(2):
                foot = q + Vector((rng.uniform(-0.15, 0.15), rng.uniform(-0.1, 0.1), 0.04))
                tip = foot + Vector((rng.uniform(0.0, 0.14), rng.uniform(-0.06, 0.06), rng.uniform(0.14, 0.3)))
                b.cylinder(foot, tip, rng.uniform(0.04, 0.06), 0.004, segs=5, side=M["ice"])

    icicles(a0, c0, 0.1, 9)        # along the edge of the deck that faces the ford
    for i, (e0, e1, r) in enumerate(fallen):
        p0, p1 = frame_point(*e0), frame_point(*e1)
        log(p0, p1, r, 500 + 3 * i, snow=i != 2)
        icicles(p0, p1, r, 2)
    ice_heap(0.825, 0.598, 0.5, 5)
    ice_heap(0.675, 0.552, 0.25, 2)
    return b.finish("BrokenBridge", "Props")


def ice_fin(b, foot, u0, u1, out, height, fingers, seed, lean=0.7, sweep=0.2, thick=0.075, palm=0.4, fan=0.0,
            outline=((0.0, 0.25), (0.5, 1.0), (1.0, 0.25))):
    """A fin of splash ice: a glassy sheet that rises from the water's edge and leans out over the river. It is
    shaped like a hand: a palm with a ragged rim, and fingers that spread as they rise. foot(u) is the bank's
    edge, u0..u1 the stretch the fin stands on, out points at the water, and fingers are (place along the foot
    0..1, half-width, relative height). palm is the share of the height the sheet keeps between the fingers,
    and fan how far the fingers spread apart. outline is how tall the whole fin stands along its foot:
    (place 0..1, share of the height). The sheet is clear ice; its rim and its foot are frosted white."""
    out = Vector(out).normalized()
    up = Vector((0, 0, 1))
    p_start, p_end = foot(u0), foot(u1)
    length = (p_end - p_start).length
    along = (p_end - p_start).normalized()
    nu = max(24, int(length / 0.022))
    nv = 14
    off = Vector((seed * 3.7, seed * 1.3, 0.0))
    # every finger trails its own way: the ones at the ends lean outwards, and none quite like its neighbour
    own = [sweep + fan * (c - 0.5) * 2.0 + 0.3 * noise.noise(Vector((k * 7.3, seed * 1.7, 0.5)))
           for k, (c, w, h) in enumerate(fingers)]

    def spread(t):
        total = weight = 0.0
        for (c, w, h), s in zip(fingers, own):
            g = math.exp(-((t - c) / w) ** 2)
            total += g * s
            weight += g
        return total / weight if weight > 1e-6 else sweep

    def crest(t):
        f = 0.0
        for (c, w, h) in fingers:
            x = abs(t - c) / w
            if x < 1.0:
                f = max(f, h * (1.0 - x) ** 1.2)        # a finger tapers to a point
        # the rim is ragged everywhere: a slow swell, and teeth of two sizes between and on the fingers
        swell = 0.5 + 0.5 * noise.noise(Vector((t * length * 2.3, 2.0, 0.0)) + off)
        teeth = 0.5 + 0.5 * noise.noise(Vector((t * length * 9.0, 0.0, 0.0)) + off)
        chips = abs(noise.noise(Vector((t * length * 23.0, 4.0, 0.0)) + off))
        t = min(1.0, max(0.0, t))
        tall = outline[-1][1]
        for (t0, k0), (t1, k1) in zip(outline[:-1], outline[1:]):
            if t <= t1:
                tall = k0 + (k1 - k0) * smoothstep(t0, t1, t)
                break
        return height * (palm * (0.62 + 0.6 * swell) + (1.0 - palm) * f + 0.035 * teeth + 0.03 * chips) * tall

    def point(t, v):
        h = crest(t)
        p = foot(u0 + (u1 - u0) * t)
        # the sheet curls outwards as it rises, like a wave caught breaking, and trails downstream
        p = p + up * (h * v * (1.0 - 0.2 * v)) + out * (h * lean * v ** 1.5) + along * (h * spread(t) * v ** 2.0)
        m = t * length
        relief = (0.045 * noise.noise(Vector((m * 3.2, v * 1.6, 0.0)) + off)
                  + 0.03 * math.sin(m * 21.0 + 2.5 * noise.noise(Vector((m * 2.0, v, 3.0)) + off)) * (0.3 + 0.7 * v)
                  + 0.012 * noise.noise(Vector((m * 13.0, v * 6.0, 7.0)) + off))
        return p + out * relief

    mi, mi_frost, mi_foot = b.mi(M["ice"]), b.mi(M["icefrost"]), b.mi(M["iceshelf"])
    front, back = [], []
    for i in range(nu + 1):
        t = i / nu
        fr, bk = [], []
        for j in range(nv + 1):
            v = j / nv
            p = point(t, v)
            du = point(min(1.0, t + 0.01), v) - point(max(0.0, t - 0.01), v)
            dv = point(t, min(1.0, v + 0.02)) - point(t, max(0.0, v - 0.02))
            n = du.cross(dv)
            n = n.normalized() if n.length > 1e-9 else out
            w = (thick * (1.0 - 0.85 * v) + 0.01) * (0.3 + 0.7 * math.sin(math.pi * t) ** 0.5)
            fr.append(b.bm.verts.new(p + n * w * 0.5))
            bk.append(b.bm.verts.new(p - n * w * 0.5))
        front.append(fr)
        back.append(bk)
    clear, frost, wet = [], [], []
    for i in range(nu):
        # frost lies on the tips and runs down the sheet in streaks, each as far as it will; the foot is frosted too
        reach = 2 + int(4.0 * (0.5 + 0.5 * noise.noise(Vector((i * 0.23, 9.0, seed))))
                        + 2.5 * abs(noise.noise(Vector((i * 0.9, 4.0, seed)))))
        for j in range(nv):
            group = frost if j >= nv - reach else (wet if j < 2 else clear)
            group.append(b.bm.faces.new((front[i][j], front[i + 1][j], front[i + 1][j + 1], front[i][j + 1])))
            group.append(b.bm.faces.new((back[i][j + 1], back[i + 1][j + 1], back[i + 1][j], back[i][j])))
        frost.append(b.bm.faces.new((front[i][nv], front[i + 1][nv], back[i + 1][nv], back[i][nv])))    # the rim
        frost.append(b.bm.faces.new((back[i][0], back[i + 1][0], front[i + 1][0], front[i][0])))        # the foot
    for j in range(nv):
        frost.append(b.bm.faces.new((back[0][j], front[0][j], front[0][j + 1], back[0][j + 1])))
        frost.append(b.bm.faces.new((front[nu][j], back[nu][j], back[nu][j + 1], front[nu][j + 1])))
    for f in clear:
        f.material_index = mi
    for f in frost:
        f.material_index = mi_frost
    for f in wet:
        f.material_index = mi_foot
    box_uv(b.bm, b.uv, clear + frost + wet, 0.6, b.uv_off)


def ice_finger(b, root, tip, radius, seed, face, knots=2.5, sag=0.16, spikes=0, broad=2.0):
    """A finger of splash ice: a knobbly blade that the spray built up drop by drop. It is broad and thick at
    the root, sags a little under its own weight and curls up to a point, and its flat sides face the water
    (face) and the bank. Its body is clear ice; frost lies on the tip and along the upper edge, and small spikes
    of frost stand on the long ones. Returns the finger's spine, a function of the place along it (0 at the
    root, 1 at the tip), for the webs between fingers."""
    root, tip = Vector(root), Vector(tip)
    axis = tip - root
    length = axis.length
    aim = axis / length
    side = Vector(face) - aim * aim.dot(Vector(face))       # the blade's flat side: as near to face as it can be
    side = side.normalized() if side.length > 1e-4 else aim.orthogonal().normalized()
    up = side.cross(aim)
    if up.z < 0.0:
        up = -up
    rings, segs = 14, 8
    off = Vector((seed * 5.3, seed * 2.9, seed * 1.1))

    def spine(s):
        return (root + axis * s + up * (length * sag * (s * s - s))
                + side * (length * 0.07 * noise.noise(Vector((s * 2.5, 1.0, 0.0)) + off)) * math.sin(math.pi * s))

    def girth(s):
        return radius * (1.0 - s) ** 0.75 * (1.0 + 0.28 * math.sin(s * knots * 2 * math.pi + seed * 1.7)) + 0.006

    mi, mi_frost = b.mi(M["ice"]), b.mi(M["icefrost"])
    frost_from = 0.62 + 0.2 * noise.noise(Vector((seed * 3.1, 0.0, 0.0)))
    loops = []
    for k in range(rings):
        s = k / rings
        c, r = spine(s), girth(s)
        ring = []
        for i in range(segs):
            a = 2 * math.pi * i / segs
            lump = 1.0 + 0.3 * noise.noise(Vector((math.cos(a) * 1.3, math.sin(a) * 1.3, s * length * 9.0)) + off)
            ring.append(b.bm.verts.new(c + (up * (math.cos(a) * broad) + side * (math.sin(a) * 0.45)) * (r * lump)))
        loops.append(ring)
    end = b.bm.verts.new(tip)
    faces = [b.bm.faces.new(list(reversed(loops[0])))]
    faces[0].material_index = mi
    for k in range(rings - 1):
        for i in range(segs):
            j = (i + 1) % segs
            f = b.bm.faces.new((loops[k][i], loops[k][j], loops[k + 1][j], loops[k + 1][i]))
            on_top = math.cos(2 * math.pi * (i + 0.5) / segs) > 0.8
            f.material_index = mi_frost if (k / rings > frost_from or (on_top and k / rings > 0.25)) else mi
            faces.append(f)
    for i in range(segs):
        f = b.bm.faces.new((loops[-1][i], loops[-1][(i + 1) % segs], end))
        f.material_index = mi_frost
        faces.append(f)
    box_uv(b.bm, b.uv, faces, 0.6, b.uv_off)
    for n, s in enumerate((0.3, 0.52, 0.72)[:spikes]):
        foot = spine(s) + up * girth(s) * broad * 0.8
        tall = (0.15 - 0.07 * s) * min(1.3, length / 0.6) * (0.8 + 0.4 * abs(noise.noise(Vector((n * 3.3, seed, 2.0)))))
        b.cylinder(foot, foot + up * tall + aim * tall * 0.45, 0.024, 0.003, segs=5, side=M["icefrost"])
    return spine


def ice_web(b, spine_a, spine_b, reach, seed, thick=0.03):
    """Thin ice between two fingers of a crest, like the web of a duck's foot: it joins them from their roots
    as far as reach of their length, and its free edge sags back between them."""
    nw, ns = 6, 6
    mi, mi_frost = b.mi(M["ice"]), b.mi(M["icefrost"])
    off = Vector((seed * 4.1, seed * 1.9, 0.0))

    def at(w, s):
        far = reach * (1.0 - 0.45 * math.sin(math.pi * w)) * s
        return spine_a(far).lerp(spine_b(far), w)

    top, bot = [], []
    for i in range(nw + 1):
        w = i / nw
        tr, br = [], []
        for j in range(ns + 1):
            s = j / ns
            du = at(min(1.0, w + 0.05), s) - at(max(0.0, w - 0.05), s)
            dv = at(w, min(1.0, s + 0.05)) - at(w, max(0.0, s - 0.05))
            n = du.cross(dv)
            n = n.normalized() if n.length > 1e-9 else Vector((0, 0, 1))
            p = at(w, s) + n * 0.02 * noise.noise(Vector((w * 3.0, s * 3.0, 0.0)) + off)      # it is not flat
            t = thick * (1.0 - 0.7 * s)
            tr.append(b.bm.verts.new(p + n * t * 0.5))
            br.append(b.bm.verts.new(p - n * t * 0.5))
        top.append(tr)
        bot.append(br)
    faces = []
    for i in range(nw):
        for j in range(ns):
            for f in (b.bm.faces.new((top[i][j], top[i + 1][j], top[i + 1][j + 1], top[i][j + 1])),
                      b.bm.faces.new((bot[i][j + 1], bot[i + 1][j + 1], bot[i + 1][j], bot[i][j]))):
                f.material_index = mi_frost if j == ns - 1 else mi
                faces.append(f)
        f = b.bm.faces.new((top[i][ns], top[i + 1][ns], bot[i + 1][ns], bot[i][ns]))     # the free edge
        f.material_index = mi_frost
        faces.append(f)
    box_uv(b.bm, b.uv, faces, 0.6, b.uv_off)


def build_ice(shore):
    """The ice along the near bank, as the reference shot shows it: a low ragged lip, three crests of frozen
    splash whose knobbly fingers reach out over the dark water, a lumpy rind of frozen foam at their feet, a few
    slabs, and plates floating in the pool. shore maps a place across the picture to the bank's edge there."""
    b = Builder()
    rng = random.Random(31)
    out = Vector((0.815, 0.578, 0.0))                # from the bank towards the open water
    # A low ragged lip of ice runs along the whole edge and leans out over the water: (frame x of both ends,
    # height in metres, its teeth as ice_fin takes them)
    lips = (((0.470, 0.545), 0.2, ((0.25, 0.2, 0.6), (0.62, 0.22, 1.0), (0.9, 0.12, 0.5))),
            ((0.535, 0.690), 0.24, ((0.12, 0.12, 0.5), (0.38, 0.16, 0.8), (0.62, 0.08, 0.6), (0.80, 0.11, 1.0), (0.93, 0.07, 0.8))),
            ((0.680, 0.765), 0.17, ((0.15, 0.13, 0.8), (0.5, 0.16, 1.0), (0.85, 0.12, 0.7))),
            ((0.755, 0.900), 0.24, ((0.1, 0.1, 0.5), (0.32, 0.15, 0.8), (0.55, 0.12, 1.0), (0.72, 0.08, 0.6), (0.87, 0.11, 0.85))),
            ((0.892, 0.958), 0.16, ((0.2, 0.15, 0.8), (0.62, 0.18, 1.0))),
            ((0.950, 1.080), 0.26, ((0.15, 0.12, 1.0), (0.4, 0.1, 0.7), (0.62, 0.13, 0.9), (0.85, 0.1, 0.5))))
    for k, ((x0, x1), h, teeth) in enumerate(lips):
        ice_fin(b, shore, x0, x1, out, h, teeth, seed=k + 1, palm=0.5, fan=0.2, sweep=0.35, lean=0.8, thick=0.1,
                outline=((0, 0.6), (0.5, 1.0), (1, 0.6)))
    # Three crests of frozen splash stand on the lip. Each is a hand: a lumpy palm on the bank's edge, and knobbly
    # fingers that reach out over the water and up, webbed with thin ice near their roots. x is the stretch of
    # shore the palm lies on, and a finger is (frame x of its root on the shore, the place of its tip in the hero
    # shot, how much of the way there is height and not reach, its thickness at the root).
    crests = (dict(x=(0.535, 0.645), web=0.72,
                   fingers=((0.541, 0.548, 0.670, 0.9, 0.06), (0.557, 0.564, 0.666, 0.9, 0.065),
                            (0.574, 0.597, 0.689, 0.8, 0.11), (0.5985, 0.667, 0.677, 0.8, 0.14),
                            (0.6315, 0.677, 0.736, 0.8, 0.1))),
              dict(x=(0.76, 0.865), web=0.72,
                   fingers=((0.766, 0.7745, 0.813, 0.9, 0.055), (0.78, 0.802, 0.8225, 0.8, 0.09),
                            (0.788, 0.825, 0.81, 0.8, 0.125), (0.81, 0.8416, 0.84, 0.8, 0.105),
                            (0.83, 0.868, 0.8656, 0.8, 0.09), (0.8515, 0.887, 0.8705, 0.8, 0.075))),
              dict(x=(0.952, 1.06), web=0.6,
                   fingers=((0.9588, 0.964, 0.915, 0.9, 0.06), (0.9698, 0.979, 0.888, 0.9, 0.1),
                            (0.9835, 0.993, 0.893, 0.9, 0.09), (0.9918, 1.0, 0.922, 0.9, 0.075),
                            (1.01, 1.02, 0.90, 0.9, 0.09))))
    for k, crest in enumerate(crests):
        spines = []
        for i, (fx0, tx, ty, lift, radius) in enumerate(crest["fingers"]):
            root = shore(fx0) + out * 0.08 + Vector((0, 0, 0.05))
            fx, fy, depth = to_frame(root)
            rise = max(0.03, lift * (fy - ty) * 0.844 * depth)      # 0.844: the picture's height at a metre's depth
            tip = frame_point(tx, ty, root.z + rise)
            spines.append(ice_finger(b, root, tip, radius, seed=20 * k + i, face=out,
                                     spikes=3 if (tip - root).length > 0.38 else 0))
        for i, (sa, sb) in enumerate(zip(spines[:-1], spines[1:])):
            ice_web(b, sa, sb, crest["web"], seed=20 * k + i)
    # the rind of frozen foam along the whole edge, heaped into a lumpy palm under each crest
    x = 0.462
    while x < 1.06:
        palm = any(c["x"][0] < x < c["x"][1] for c in crests)
        r = rng.uniform(0.1, 0.16) if palm else rng.uniform(0.06, 0.1)
        p = shore(x) + out * rng.uniform(-0.16, 0.12 if palm else 0.05)
        b.blob(p + Vector((0, 0, r * 0.35)), (r * 1.3, r * 0.9, r * rng.uniform(0.6, 1.0)), M["ice" if rng.random() < 0.5 else "icefrost"],
               subdiv=2, rough=0.55, seed=rng.randint(0, 999), nscale=2.6)
        x += rng.uniform(0.006, 0.011)
    # slabs of clear ice lying in the water by the fins
    for fx, fy, sx, sy, turn in ((0.676, 0.733, 0.5, 0.3, 0.5), (0.548, 0.668, 0.34, 0.2, 1.2), (0.905, 0.93, 0.4, 0.22, 0.4)):
        p = frame_point(fx, fy, 0.03)
        vs = b.box(p, (sx, sy, 0.07), M["ice"], rot=(rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), turn), tile=0.6,
                   bevel=0.02)
        for v in vs:
            v.co += Vector((0.05 * noise.noise(v.co * 5.0), 0.05 * noise.noise(v.co * 5.0 + Vector((7, 0, 0))), 0.0))
    # shore ice in the pool by the near bank: thick tongues with rounded edges and level tops, white with frost
    for fx, fy, rx, ry in ((0.395, 0.545, 0.75, 0.5), (0.405, 0.585, 0.55, 0.4), (0.385, 0.505, 0.45, 0.3), (0.33, 0.47, 0.7, 0.35),
                           (0.262, 0.462, 0.9, 0.4), (0.30, 0.515, 0.6, 0.3), (0.425, 0.56, 0.4, 0.3), (0.275, 0.478, 0.55, 0.3),
                           (0.29, 0.50, 0.5, 0.28), (0.41, 0.625, 0.5, 0.3)):
        thick = rng.uniform(0.1, 0.16)
        vs = b.blob((0, 0, 0), (rx, ry, thick), M["icefrost"], subdiv=3, rough=0.32, seed=rng.randint(0, 999), nscale=2.0,
                    flat_bottom=True, uv_off=b.part_off())
        for v in vs:
            v.co.z = min(v.co.z, thick * 0.55 + 0.012 * noise.noise(v.co * 4.0))
        bmesh.ops.transform(b.bm, matrix=Matrix.Translation(frame_point(fx, fy, -0.03)) @ Matrix.Rotation(rng.uniform(0, 3.14), 4, "Z"),
                            verts=vs)
    # thin plates floating further out and around the old posts
    for fx, fy, rx, ry in ((0.455, 0.47, 0.5, 0.25), (0.585, 0.50, 0.4, 0.22), (0.632, 0.645, 0.4, 0.2)):
        p = frame_point(fx, fy, -0.05)
        k = rng.randint(6, 8)
        turn = rng.uniform(0, 3.14)
        angs = sorted(rng.uniform(0, 2 * math.pi) for _ in range(k))
        prof = [(rx * rng.uniform(0.6, 1.0) * math.cos(a_), ry * rng.uniform(0.6, 1.0) * math.sin(a_)) for a_ in angs]
        R = Matrix.Rotation(turn, 3, "Z")
        thick = 0.045
        top = [b.bm.verts.new(p + R @ Vector((x_, y_, thick))) for x_, y_ in prof]
        bot = [b.bm.verts.new(p + R @ Vector((x_ * 0.97, y_ * 0.97, -0.02))) for x_, y_ in prof]
        mi = b.mi(M["iceshelf"])
        plate = [b.bm.faces.new(top), b.bm.faces.new(list(reversed(bot)))]
        for j in range(k):
            plate.append(b.bm.faces.new((bot[j], bot[(j + 1) % k], top[(j + 1) % k], top[j])))
        for f in plate:
            f.material_index = mi
            f.smooth = False
        box_uv(b.bm, b.uv, plate, 0.8, b.uv_off)
    bmesh.ops.recalc_face_normals(b.bm, faces=b.bm.faces)
    ob = b.finish("IceShards", "Props")
    for f in ob.data.polygons:      # the plates keep their flat faces
        if ob.data.materials[f.material_index].name == "IceShelf":
            f.use_smooth = False
    return ob


def build_rocks(spots):
    b = Builder()
    for i, (x, y, z, s) in enumerate(spots):
        wet = z <= 0.0                      # standing in the river
        if not wet and x > 1.0 and -1.5 < y < 1.5:
            # the near bank by the ice, in the bottom right of the hero shot: a few broad rocks, brown with the
            # earth, half buried in the drifted snow under thick caps. Small stones there are snowed under
            if s < 0.2:
                continue
            b.blob((x, y, z + s * 0.08), (s * 1.3, s * 0.95, s * 0.66), M["bankrock"], subdiv=3, rough=0.25, seed=600 + i,
                   nscale=1.6)
            # the cap is widest where it meets the rock's flanks, so it drapes over the top instead of sitting on
            # it like a lid, and it lies back on the rock: the near face is bare
            b.blob((x, y + s * 0.3, z + s * 0.45), (s * 1.15, s * 0.8, s * 0.42), M["snowcap"], subdiv=3, rough=0.2,
                   seed=650 + i)
            continue
        b.blob((x, y, z), (s, s * 0.8, s * (0.6 if wet else 0.62)), M["wetstone"] if wet else M["boulder"], subdiv=3, rough=0.38,
               seed=600 + i, nscale=1.6)
        if s < 0.25:
            continue  # small stones stay bare and dark
        # the snow lies on the top and down the side away from the hero camera, and leaves the near face bare
        top = s * (0.44 if wet else 0.52)
        b.blob((x - s * 0.1, y + s * 0.16, z + top), (s * 0.8, s * 0.66, s * 0.17), M["snowcap"], subdiv=3, rough=0.4,
               seed=650 + i, flat_bottom=True)
    return b.finish("BankRocks", "Props")


def build_snow_mound():
    """The hump of rock under deep snow at the bottom right of the hero shot, the nearest thing in it."""
    b = Builder()
    x, y = 2.78, -0.74
    z = ground_height(x, y)
    # only an edge of the rock shows at the foot of the snow
    b.blob((x - 0.82, y - 0.3, z - 0.15), (0.27, 0.2, 0.17), M["bankrock"], subdiv=3, rough=0.38, seed=640, nscale=1.6)
    b.blob((x, y, z - 0.02), (0.88, 0.44, 0.21), M["snow"], subdiv=4, rough=0.16, seed=641, flat_bottom=True)
    return b.finish("SnowMound", "Props")


def build_shrubs():
    """Bushes white with rime on the near bank beyond the stone, and bare twigs by the ice in the bottom right
    corner of the hero shot, where the reference shows them: bundles of thin stems that fork once."""
    b = Builder()
    rng = random.Random(41)

    def ground_at(fx, fy):
        z = 0.3
        for _ in range(12):
            q = frame_point(fx, fy, z)
            z = ground_height(q.x, q.y)
        return q

    def bush(q, h, stems, mat, spread):
        for _ in range(stems):
            a = rng.uniform(0, 2 * math.pi)
            lean = rng.uniform(0.1, spread)
            top = q + Vector((math.cos(a) * lean * h, math.sin(a) * lean * h, h * rng.uniform(0.6, 1.0)))
            mid = q.lerp(top, 0.55) + Vector((rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.05)) * h
            b.cylinder(q - Vector((0, 0, 0.05)), mid, 0.012, 0.008, segs=4, side=M[mat])
            b.cylinder(mid, top, 0.008, 0.003, segs=4, side=M[mat])
            for _ in range(2):
                base = mid.lerp(top, rng.uniform(0.0, 0.8))
                b.cylinder(base, base + Vector((rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(0.08, 0.25))) * h,
                           0.005, 0.002, segs=3, side=M[mat])

    for fx, fy, h in ((0.215, 0.60, 0.5), (0.232, 0.57, 0.6), (0.252, 0.54, 0.45), (0.272, 0.515, 0.55), (0.243, 0.615, 0.4),
                      (0.288, 0.55, 0.5), (0.262, 0.585, 0.6)):
        bush(ground_at(fx, fy), h, 14, "snowcap", 0.7)
    for fx, fy, h in ((0.955, 0.945, 0.7), (0.975, 0.975, 0.6)):
        bush(ground_at(fx, fy), h, 6, "darkwood", 0.35)

    def tuft(q, h, blades):
        """Dry grass: thin blades leaning out of the snow from one root, three-sided so they show from all round."""
        for _ in range(blades):
            a = rng.uniform(0, 2 * math.pi)
            lean = rng.uniform(0.1, 0.7)
            top = q + Vector((math.cos(a) * lean * h, math.sin(a) * lean * h, h * rng.uniform(0.55, 1.0)))
            b.cylinder(q - Vector((0, 0, 0.03)), top, 0.009, 0.001, segs=3, side=M["drygrass"])

    # dry grass and a few twigs stick out of the trodden snow along the path to the ford: along its edges,
    # and thickest where the earth shows at its top
    grass = random.Random(43)
    placed = 0
    while placed < 24:
        x, y = grass.uniform(0.0, 2.0), grass.uniform(0.6, 4.2)
        edge = ford_path(x, y)
        if near_shore(x, y) < 0.35 or not (0.05 < edge < 0.85 or bare_earth(x, y) > 0.3):
            continue
        q = Vector((x, y, ground_height(x, y)))
        if placed % 4 == 3:
            bush(q, grass.uniform(0.2, 0.32), 2, "darkwood", 0.7)
        else:
            tuft(q, grass.uniform(0.1, 0.2), grass.randint(8, 11))
        placed += 1
    return b.finish("Shrubs", "Props", smooth=False)


# ============================================================== the player character (seen from behind)
def build_character(pos, yaw):
    """The wanderer, seen from behind in the hero shot: a bare head with short hair, a hood thrown back that
    lies as a slack bag on the upper back, fur along the hood's rim and over the left shoulder, a long cloak
    that hangs in deep folds and swings out to the left, a sword slung across the back with its pale lower
    end showing, the right arm outside the cloak, and heavy boots. Its own axes: x to its right, y the way
    it faces (away from the hero camera), z up from the soles. The places and sizes are read off the
    reference shot."""
    b = Builder()
    rng = random.Random(77)

    def table(rows, z):
        """A value read off a table of (height, value) rows, with straight lines between the rows."""
        if z <= rows[0][0]:
            return rows[0][1]
        for (z0, v0), (z1, v1) in zip(rows[:-1], rows[1:]):
            if z <= z1:
                return v0 + (v1 - v0) * (z - z0) / (z1 - z0)
        return rows[-1][1]

    def fold(phase):
        """How far the cloth stands out across a fold: some folds are deeper than their neighbours.
        texgen.cloak paints the same folds, so light and shape agree."""
        return 0.72 * math.sin(phase) + 0.22 * math.sin(phase / 2 + 1.9) + 0.18 * math.sin(phase / 3 + 4.0)

    def tube(path, radii, mat, segs=6, flat=1.0, off=(0.0, -1.0, 0.0), shag=0.0, tile=0.3, v0=0.0):
        """A hose through the points of path, with a radius for each point. flat squeezes it against the body
        (off is the way off the body), shag makes every ring uneven, the way fur stands. On its picture U
        runs along the hose and V round it, starting at v0."""
        pts = [Vector(p) for p in path]
        away = Vector(off)
        mi = b.mi(mat)
        rings = []
        for i, p in enumerate(pts):
            along = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
            out = (away - along * away.dot(along)).normalized()
            side = along.cross(out)
            ring = []
            for j in range(segs):
                a = 2 * math.pi * j / segs
                r = radii[i] * (1.0 + shag * (rng.random() - 0.5))
                ring.append(b.bm.verts.new(p + (out * math.cos(a) * flat + side * math.sin(a)) * r))
            rings.append(ring)
        run = 0.0
        for i in range(len(pts) - 1):
            step = (pts[i + 1] - pts[i]).length
            for j in range(segs):
                f = b.bm.faces.new((rings[i][j], rings[i][(j + 1) % segs], rings[i + 1][(j + 1) % segs], rings[i + 1][j]))
                f.material_index = mi
                for loop, (jj, d) in zip(f.loops, ((j, run), (j + 1, run), (j + 1, run + step), (j, run + step))):
                    loop[b.uv].uv = (d / tile, v0 + jj / segs * 2 * math.pi * radii[i] / tile)
            run += step

    # legs and boots. The weight is on the left leg and the right foot is turned out. The legs are in wool: the
    # cloak's picture wrapped round each leg, so that two of its folds run down it
    for i, (x, turn) in enumerate(((-0.15, 0.0), (0.04, math.radians(38)))):
        heel = Vector((x, 0.0, 0.0))
        toe = Vector((math.sin(turn), math.cos(turn), 0.0))
        leg = b.cylinder(heel + Vector((0, 0, 0.2)), (x * 0.8, 0.0, 0.66), 0.048, 0.06, segs=8, side=M["wool"])
        for f in {f for ring in leg for v in ring for f in v.link_faces}:
            for loop in f.loops:
                uu, vv = loop[b.uv].uv
                loop[b.uv].uv = (uu / (2 * math.pi * 0.048) / 3, 0.3 + vv)
        b.cylinder(heel, heel + Vector((0, 0, 0.22)), 0.064, 0.068, segs=8, side=M["leather"])
        b.cylinder(heel + Vector((0, 0, 0.175)), heel + Vector((0, 0, 0.24)), 0.08, 0.076, segs=8, side=M["leather"],
                   cap=M["leather"])                                    # the shaft's rolled top
        foot = heel + toe * 0.075
        spin = Matrix.Rotation(-turn, 3, "Z")
        for v in b.blob(foot + Vector((0, 0, 0.055)), (0.066, 0.155, 0.06), M["leather"], subdiv=2, rough=0.06, seed=770 + i):
            v.co = foot + spin @ (v.co - foot)                          # a rounded foot, turned with the toe
        b.box(foot + Vector((0, 0, 0.012)), (0.135, 0.315, 0.03), M["leather"], rot=(0, 0, -turn))     # the sole

    # the cloak's outline at every height: its left edge, right edge, back and front. The left edge swings
    # out towards the hem; on the right the cloth falls almost straight from the shoulder, inside the arm,
    # which hangs outside it. Above the shoulders it closes round the neck
    left = ((0.37, -0.568), (1.50, -0.275), (1.555, -0.235), (1.60, -0.17), (1.63, -0.11), (1.645, -0.07))
    right = ((0.37, 0.240), (0.87, 0.24), (1.0, 0.238), (1.15, 0.238), (1.27, 0.245), (1.39, 0.265),
             (1.46, 0.274), (1.505, 0.246), (1.573, 0.188), (1.62, 0.124), (1.645, 0.072))
    back = ((0.37, -0.29), (1.0, -0.21), (1.3, -0.165), (1.46, -0.14), (1.55, -0.125), (1.60, -0.10), (1.645, -0.065))
    front = ((0.37, 0.22), (1.0, 0.17), (1.3, 0.15), (1.46, 0.13), (1.55, 0.11), (1.60, 0.09), (1.645, 0.075))

    def on_back(x, z, lift=0.0):
        """The place on the cloak's back (the side the hero camera sees) at x across it and z up, lifted off
        the cloth by lift. It leaves the folds out: where things lie on the back they are shallow."""
        xl, xr, yb, yf = (table(rows, z) for rows in (left, right, back, front))
        s = max(-0.98, min(0.98, (x - 0.5 * (xl + xr)) / (0.5 * (xr - xl))))
        return Vector((x, 0.5 * (yb + yf) - 0.5 * (yf - yb) * math.sqrt(1.0 - s * s) - lift, z))

    # the cloak: lathed round the body, with pleats that are deep at the hem and die out towards the shoulders.
    # The points of a ring are spread evenly over the cloak's picture, so every fold gets its share of them
    folds = 12
    segs = 96
    heights = (0.45, 0.49, 0.64, 0.82, 1.0, 1.15, 1.26, 1.36, 1.46, 1.52, 1.575, 1.615, 1.645)

    def body_angle(place):
        """The angle round the body (0 at its right side, 3/2 pi at the back) of a place on the cloak's
        picture. The folds lie closer together across the back than across the front, and unevenly."""
        a = place
        for _ in range(20):
            a = place - 0.15 * math.cos(a) - 0.05 * math.sin(3 * a + 2.0)
        return a

    cloak_rings = []
    for k, level in enumerate(heights):
        t = (level - heights[0]) / (heights[-1] - heights[0])
        deep = 0.048 * max(0.0, 1.0 - t / 0.97) ** 0.7
        ring = []
        for i in range(segs):
            place = 2 * math.pi * i / segs
            a = body_angle(place)
            # the skirt is swung to the left, which lifts the hem there and lets it hang lower on the right
            z = level + (0.015 * max(0.0, -math.sin(a)) - 0.08 * math.cos(a)) * (1 - t) ** 2
            if k < 2:       # a worn, uneven hem
                z += 0.018 * noise.noise(Vector((math.cos(a) * 3, math.sin(a) * 3, 0.5)))
            if k == 0:      # and its edge is frayed into short scallops
                z += (0.024 if i % 2 else -0.024) * (0.5 + rng.random())
            xl, xr, yb, yf = (table(rows, z) for rows in (left, right, back, front))
            swell = deep * fold(folds * place + 0.5)
            ring.append(b.bm.verts.new(Vector((0.5 * (xl + xr) + math.cos(a) * (0.5 * (xr - xl) + swell),
                                               0.5 * (yb + yf) + math.sin(a) * (0.5 * (yf - yb) + swell), z))))
        cloak_rings.append(ring)
    mi = b.mi(M["wool"])
    for k in range(len(heights) - 1):
        for i in range(segs):
            j = (i + 1) % segs
            if math.sin(body_angle(2 * math.pi * (i + 0.5) / segs)) > 0.93 and heights[k + 1] < 1.4:
                continue  # the opening at the front, away from the hero camera
            f = b.bm.faces.new((cloak_rings[k][i], cloak_rings[k][j], cloak_rings[k + 1][j], cloak_rings[k + 1][i]))
            f.material_index = mi
            for loop, (ii, kk) in zip(f.loops, ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))):
                loop[b.uv].uv = (2 * ii / segs, (heights[kk] - heights[0]) / (heights[-1] - heights[0]))

    # the hood, thrown back: a slack bag of wool on the upper back with a rounded end. It hangs in soft
    # folds that sag in the middle like chains. It wears the cloak's picture turned on its side, so that the
    # picture's folds follow the bag's
    hood_x, hood_top, hood_end = -0.058, 1.60, 1.315

    def hood_edge(s, r):
        """The hood's outline: s runs from -1 at its left edge to 1 at its right, r from 0 at the neck to 1
        at its lower end. Its upper corners lie on the shoulders."""
        half = 0.175 * (1.0 - r * r) ** 0.65 * (1.0 if s < 0 else 0.86)
        x = hood_x + s * half
        x_top = hood_x + s * 0.175 * (1.0 if s < 0 else 0.86)
        shoulder = table(tuple((-x_, z_) for z_, x_ in reversed(left)), -x_top) if x_top < 0 else \
            table(sorted((x_, z_) for z_, x_ in right if z_ >= 1.46), x_top)
        top = min(hood_top, shoulder)
        return x, top - r * (top - hood_end)

    cols, rows = 8, 28
    grid = []
    for j in range(rows + 1):
        r = 0.97 * j / rows
        line = []
        for i in range(cols + 1):
            s = 2.0 * i / cols - 1.0
            x, z = hood_edge(s, r)
            sag = r + 0.8 * s * s
            u = 0.11 + 0.45 * sag
            inner = 1.0 - s ** 4
            lift = -0.012 + inner * (0.02 + 0.02 * math.sin(math.pi * r) ** 0.7 + 0.016 * fold(2 * math.pi * 6 * u + 0.5))
            line.append((b.bm.verts.new(on_back(x, z, lift)), (u, 0.5 + 0.05 * (s + 1.0))))
        grid.append(line)
    for j in range(rows):
        for i in range(cols):
            corners = (grid[j][i], grid[j + 1][i], grid[j + 1][i + 1], grid[j][i + 1])
            f = b.bm.faces.new([c[0] for c in corners])
            f.material_index = mi
            for loop, c in zip(f.loops, corners):
                loop[b.uv].uv = c[1]

    # the fur: a trim, not a collar. It runs round the back of the neck, over the left shoulder, where it
    # is thickest, and down the hood's left edge to its end
    trim = [(on_back(x, z, lift), r) for x, z, lift, r in ((0.105, 1.59, 0.02, 0.018), (0.06, 1.632, 0.022, 0.022), (0.0, 1.65, 0.022, 0.023),
                                                         (-0.075, 1.652, 0.024, 0.026), (-0.135, 1.635, 0.03, 0.036),
                                                         (-0.18, 1.605, 0.035, 0.046), (-0.218, 1.565, 0.04, 0.05),
                                                         (-0.236, 1.522, 0.045, 0.048))]
    for r in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97):
        x, z = hood_edge(-1.0, r)
        thick = 0.042 - 0.024 * r
        trim.append((on_back(x, z, 0.6 * thick), thick))
    x, z = hood_edge(0.0, 0.99)
    trim.append((on_back(x, z, 0.012), 0.012))
    # a point every few centimetres, and every other ring a tuft
    path, radii = [], []
    for (p0, r0), (p1, r1) in zip(trim[:-1], trim[1:]):
        n = max(1, round((p1 - p0).length / 0.028))
        for i in range(n):
            path.append(p0.lerp(p1, i / n))
            radii.append((r0 + (r1 - r0) * i / n) * (1.22 if len(path) % 2 else 0.84))
    path.append(trim[-1][0])
    radii.append(trim[-1][1])
    tube(path, radii, M["fur"], segs=6, shag=0.5, tile=0.35)
    # the fur is shaggy: locks of it stand out all along the trim, towards the hero camera and upwards
    for i in range(1, len(path) - 1):
        r = radii[i]
        a = rng.uniform(-0.4, 1.3)          # round the trim, from its back to its top
        b.blob(path[i] + Vector((rng.uniform(-0.4, 0.4) * r, -0.9 * r * math.cos(a), 0.9 * r * math.sin(a))),
               (0.6 * r, 0.6 * r, 0.9 * r), M["fur"], subdiv=0, rough=0.5, seed=800 + i, tile=0.35)

    # neck and head. The short hair covers the back of the head and ends in a clear line low on the nape, so
    # that only a narrow band of the neck shows above the collar, in shadow. The ears stand out of it
    skull = Vector((0.002, 0.02, 1.73))
    b.cylinder((0.003, 0.012, 1.56), (0.003, 0.018, 1.72), 0.052, segs=8, side=M["skin"])
    b.blob(skull, (0.078, 0.092, 0.098), M["skin"], subdiv=2, rough=0.03, seed=730)
    for side in (-1, 1):
        b.blob((0.002 + side * 0.082, 0.02, 1.738), (0.012, 0.022, 0.03), M["skin"], subdiv=1, rough=0.0)
    for v in b.blob((0.002, 0.01, 1.737), (0.087, 0.101, 0.108), M["hair"], subdiv=2, rough=0.08, seed=731, nscale=3.0):
        if v.co.z < 1.668 + 0.5 * (v.co.y + 0.09):        # below the hairline, which rises from the nape to the ears
            v.co = skull.lerp(v.co, 0.8)                  # the cap's edge tucks in under the skin

    # the right arm hangs outside the cloak: a wool sleeve with shallow folds (the upper part of the cloak's
    # picture) that the sky catches, and a gloved hand
    sleeve = b.cylinder((0.23, -0.02, 1.42), (0.31, 0.004, 0.975), 0.058, 0.044, segs=8, side=M["wool"], cap=M["wool"],
                        rings=4)                  # rings keep the smoothing from drawing the sleeve's end to a point
    for f in {f for ring in sleeve for v in ring for f in v.link_faces}:
        for loop in f.loops:
            uu, vv = loop[b.uv].uv
            loop[b.uv].uv = (uu / (2 * math.pi * 0.058) / 3, 0.55 + vv)
    b.blob((0.312, 0.014, 0.942), (0.03, 0.04, 0.064), M["leather"], subdiv=2, rough=0.08, seed=760)

    # the sword across the back: the hilt stands above the right shoulder, the scabbard runs down to the left
    # hip, and below it the weapon's lower end shows, a broad, slightly curved point of dull metal
    pommel = Vector((0.219, -0.16, 1.814))
    guard = Vector((0.139, -0.18, 1.645))
    mouth = Vector((-0.194, -0.225, 1.127))        # the scabbard's lower end
    tip = Vector((-0.358, -0.235, 0.851))
    b.blob(pommel, (0.027, 0.027, 0.027), M["steel"], subdiv=1, rough=0.0)
    b.cylinder(pommel, guard, 0.02, segs=6, side=M["leather"])
    across = (guard - pommel).cross(Vector((0, -1, 0))).normalized()
    b.cylinder(guard - across * 0.07, guard + across * 0.07, 0.012, segs=6, side=M["iron"], cap=M["iron"])
    # the baldric, a dark band of thick wool, comes over the right shoulder and lies under the scabbard, which is
    # dark iron
    strap = [Vector((0.165, 0.10, 1.47)), Vector((0.19, 0.0, 1.585)), Vector((0.13, -0.135, 1.60))]
    strap += [on_back(guard.x + (mouth.x - guard.x) * s, guard.z + (mouth.z - guard.z) * s, 0.04) for s in (0.25, 0.45, 0.65, 0.85, 1.0)]
    tube(strap, [0.034] * len(strap), M["wool"], segs=4, flat=0.25, v0=0.3)
    tube([guard.lerp(mouth, s) for s in (0.0, 0.33, 0.66, 1.0)], (0.022, 0.022, 0.021, 0.02), M["iron"], flat=0.45)
    # a broad plate of the same dull metal at the scabbard's mouth
    tube([guard.lerp(mouth, s) for s in (-0.02, 0.04, 0.11, 0.18, 0.25)], (0.012, 0.036, 0.046, 0.034, 0.01), M["steel"], flat=0.3)
    edge = (tip - mouth).cross(Vector((0, -1, 0))).normalized()
    blade, widths = [], []
    for s, w in ((-0.04, 0.02), (0.0, 0.018), (0.12, 0.024), (0.3, 0.03), (0.55, 0.026), (0.8, 0.016), (1.0, 0.002)):
        blade.append(mouth.lerp(tip, s) - edge * 0.01 * math.sin(math.pi * max(0.0, s)))    # its edge is curved
        widths.append(w)
    tube(blade, widths, M["steel"], flat=0.3)

    ob = b.finish("Wanderer", "Character")
    sub = ob.modifiers.new("Subdiv", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    ob.location = pos
    ob.rotation_euler = (0, 0, yaw)
    return ob


# ============================================================== houses
ROOF_PICTURE = 6.4    # metres of slope, from the ridge down, covered by the picture of a roof slope: the hall's slope
LOG_PICTURE = 1.8     # metres of log covered by one picture of a log course (the paintings show 0.3 m thick logs)


def upright_uv(b, verts, tile=1.0):
    """Box-maps the faces of one part with the picture turned a quarter, so that the planks picture shows
    upright boards on it."""
    for f in {f for v in verts for f in v.link_faces}:
        f.normal_update()
        ax = max(range(3), key=lambda i: abs(f.normal[i]))
        for loop in f.loops:
            c = loop.vert.co
            loop[b.uv].uv = (c.z / tile + b.uv_off[0], (c.y if ax == 0 else c.x) / tile + b.uv_off[1])


def hall_finial(b, end, ext, head, front, seed):
    """The top of one of the hall's crossed barge boards, which runs along ext and ends at end. A head board
    carries on as a thick neck into a blunt dragon head that looks the way the board runs, with a lower jaw
    and a crest. At the front the head rears up from the long end of its board, its back reaches over the
    crossing to the end of the other board and a block fills the fork below; at the back, where the boards
    end short, the neck runs out level along the gable, as the reference shows them. The other board ends
    in a short tail that turns down and out. Snow lies along the top of both."""
    look = Vector((1.0 if ext.x > 0 else -1.0, 0.0, 0.0))
    up = Vector((0.0, 0.0, 1.0))
    if not head:
        tip = end + look * 0.5 - up * 0.22
        b.cylinder(end - ext * 0.1, tip, 0.15, 0.06, segs=8, side=M["planks"], cap=M["planks"])
        b.blob((end + tip) / 2 + up * 0.13, (0.28, 0.12, 0.06), M["snowcap"], subdiv=2, rough=0.2, seed=seed,
               flat_bottom=True)
        return
    neck = end + (look * 0.1 + up * 0.1 if front else look * 0.8 - up * 0.45)
    dip = 0.25 * look.x         # a turn about the gable's normal that lowers a part's front end
    tilt = -0.55                # the side seen from the ford turned up to the sky and the moon, which light it
    c = neck + look * 0.24 + up * 0.06
    b.cylinder(end - ext * 0.5, neck, 0.19, 0.16, segs=8, side=M["planks"], cap=M["planks"])
    # the carved head is weathered grey, as the reference shows it against the dark boards
    b.box(c, (0.66, 0.26, 0.5), M["oldlog"], rot=(tilt, dip, 0))
    b.box(c + look * 0.08 - up * 0.38, (0.5, 0.2, 0.14), M["oldlog"], rot=(tilt, 2 * dip, 0))     # the lower jaw
    b.box(c - look * 0.3 + up * 0.2, (0.3, 0.08, 0.26), M["planks"], rot=(0, -2 * dip, 0))     # the crest
    b.blob(c + look * 0.06 + up * 0.25, (0.46, 0.21, 0.16), M["snowcap"], subdiv=3, rough=0.2, seed=seed, flat_bottom=True)
    if front:
        back0, back1 = c - look * 0.3, Vector((-end.x, end.y, end.z - 0.2))
        b.cylinder(back0, back1, 0.17, 0.12, segs=8, side=M["planks"], cap=M["planks"])
        snow_on_log(b, back0, back1, 0.17, seed + 1)
        b.box(Vector((0, end.y, end.z - 0.25)), (2 * abs(end.x) - 0.48, 0.22, 0.5), M["planks"])
    else:
        snow_on_log(b, end - ext * 0.5, neck, 0.2, seed + 1)


def build_hall_front(b, W, D, top, ridge_h, cross_z, rng):
    """The hall's front gable as the reference shows it, in the hall's own frame: dark upright boards with a
    king post hanging from the crossing of the barge boards (at height cross_z), a pair of tall lit windows
    over a railed balcony on two posts, and under it a double door of upright planks. The windows, the
    balcony and the door stand right of the gable's middle, where the reference has them. Returns where the
    windows glow."""
    tanp = (ridge_h - top) / (W / 2)
    wall = -D / 2 - 0.15            # the face of the log wall below
    # the gable: upright boards, their tops cut along the roof
    n = 31
    for i in range(n):
        xa, xb = -W / 2 + i * W / n, -W / 2 + (i + 1) * W / n
        vs = b.box(((xa + xb) / 2, -D / 2 - 0.09 - rng.uniform(0.0, 0.015), top + 0.4), (xb - xa - 0.012, 0.05, 1.0),
                   M["darkwood"])
        for v in vs:
            if v.co.z > top + 0.4:
                v.co.z = ridge_h + 0.1 - abs(v.co.x) * tanp
        upright_uv(b, vs, 0.9)
    # the king post, square, from the crossing down the middle of the gable to a point. It is weathered grey
    # wood, which stands out against the dark boards as in the reference
    yk, kz = -D / 2 - 0.42, cross_z - 2.1
    b.box((0, yk, (cross_z + kz) / 2), (0.24, 0.24, cross_z - kz), M["oldlog"])
    b.cylinder((0, yk, kz), (0, yk, kz - 0.22), 0.17, 0.01, segs=4, side=M["oldlog"])
    # the pair of tall windows: one picture across each and two up it, lined up with its edges
    lights = []
    for wx in (0.37, 1.0):
        c = Vector((wx, wall - 0.01, 3.48))
        b.box(c + Vector((0, 0.03, 0)), (0.56, 0.05, 1.02), M["darkwood"])
        b.box(c, (0.42, 0.03, 0.88), M["window"], tile=0.44, uv_off=(0.025 - (wx - 0.21) / 0.44, -(c.z - 0.44) / 0.44))
        lights.append(c + Vector((0, -0.8, 0)))
    # the balcony: a plank floor at the top of the wall below, the round ends of its joists under its edge,
    # snow along the edge, a railing of balusters with snow on its handrail, and a post at each front corner.
    # The railing is weathered grey wood: only the sky lights it, and dark planks would vanish against the gable
    x0, x1 = -1.55, 3.22
    yf, zf = wall - 1.12, 2.44      # its front edge and the top of its floor
    mx = (x0 + x1) / 2
    b.box((mx, (wall + yf) / 2, zf - 0.04), (x1 - x0, wall - yf, 0.08), M["planks"])
    for i in range(5):
        jx = x0 + 0.35 + i * (x1 - x0 - 0.7) / 4
        b.cylinder((jx, wall, zf - 0.17), (jx, yf - 0.16, zf - 0.17), 0.08, segs=8, side=M["planks"], cap=M["logend"])
        b.blob((jx, yf - 0.09, zf - 0.08), (0.07, 0.07, 0.03), M["snowcap"], subdiv=1, rough=0.2, seed=rng.randint(0, 99),
               flat_bottom=True)
    b.blob((mx, yf + 0.08, zf + 0.01), ((x1 - x0) / 2, 0.17, 0.12), M["snowcap"], subdiv=3, rough=0.25,
           seed=rng.randint(0, 99), flat_bottom=True)
    yr, zr = yf + 0.06, 2.96        # the line of the railing and the top of its handrail
    b.box((mx, yr, zr - 0.045), (x1 - x0, 0.1, 0.09), M["oldlog"])
    b.box((mx, yr, zf + 0.2), (x1 - x0, 0.07, 0.07), M["oldlog"])
    nb = round((x1 - x0) / 0.22)
    for i in range(1, nb):
        b.box((x0 + i * (x1 - x0) / nb, yr, (zf + zr) / 2), (0.06, 0.06, zr - zf), M["oldlog"])
    for x in (x0, x1):
        b.box((x, (wall + yr) / 2, zr - 0.045), (0.09, wall - yr, 0.09), M["oldlog"])
        b.cylinder((x, yr, -0.5), (x, yr, zr), 0.09, segs=8, side=M["planks"], cap=M["logend"])
    b.blob((mx, yr, zr + 0.02), ((x1 - x0) / 2, 0.09, 0.07), M["snowcap"], subdiv=3, rough=0.25, seed=rng.randint(0, 99),
           flat_bottom=True)
    # the double door of upright planks, a dark slit between its leaves, under a heavy lintel. Its lantern is
    # one of the house's lanterns
    d0, d1, dh = -0.52, 1.42, 1.6
    yd, w = wall - 0.05, (d1 - d0) / 8
    for i in range(8):
        vs = b.box((d0 + (i + 0.5) * w, yd - 0.008 * (i % 2), dh / 2 - 0.05), (w - (0.035 if i == 3 else 0.008), 0.06, dh + 0.1),
                   M["planks"])
        upright_uv(b, vs, 0.9)
    for x in (d0 - 0.08, d1 + 0.08):
        b.box((x, yd - 0.02, dh / 2 + 0.02), (0.16, 0.12, dh + 0.24), M["darkwood"])
    b.box(((d0 + d1) / 2, yd - 0.03, dh + 0.12), (d1 - d0 + 0.5, 0.16, 0.22), M["darkwood"])
    return lights


def build_house(name, W=6.0, D=8.0, wall_h=2.6, pitch=40, dragon=False, grand=False, chimney=True,
                windows=((0, 1.3),), door=True, seed=0, side_windows=None, lanterns=(), porch=False, barge="darkwood"):
    """Norwegian log house. Ridge runs along local Y; the front gable faces local -Y.
    windows: (x, z) on the front gable. side_windows: (side, y, z) on the long walls, or None for a
    random few. lanterns: local (x, y, z) of hanging lanterns. grand: the hall's front (build_hall_front)
    and one carved dragon head on each gable (hall_finial). Returns the object, where its windows
    glow, where its lanterns hang, and the top of its chimney."""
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
        for sy in ((1,) if grand else (-1, 1)):        # the hall's front gable is boarded instead
            b.cylinder((-half, sy * D / 2, z), (half, sy * D / 2, z), r * 0.95, segs=10, side=M["logwall"],
                       cap=M["logend"], tile=1.2, seed=rng.randint(0, 9999), face=LOG_PICTURE)
        z += step
    # roof slabs: thatch a foot thick. The top of each shows the picture of a whole snow-dusted slope, from the
    # ridge down; the sides and the underside are bare straw
    eave = 0.65
    gable_over = 0.55
    slope_len = (W / 2 + eave) / math.cos(math.radians(pitch))
    th = 0.34
    half_y = (D + 2 * gable_over) * 0.5
    picture = max(ROOF_PICTURE, slope_len)

    def slope_frame(origin, x, z):
        """The matrix that lays a part modelled lying flat at the origin onto a slope: its x axis to x, z to z."""
        return Matrix.Translation(origin) @ Matrix((x, z.cross(x), z)).transposed().to_4x4()

    def heap(center, radii, reach, onto, srng, off, mat=None, uv=None, flat=True):
        """A low heap modelled lying flat within reach of the origin along x, then laid on a slope by the matrix
        onto: roof snow unless mat says otherwise, and uv(co) gives its UVs where it carries the slope's
        picture. It has few faces: Unity gets every one of them."""
        verts = b.blob(center, radii, mat or M["roof"], subdiv=2, rough=0.3, seed=srng.randint(0, 999), flat_bottom=flat,
                       uv_off=(off[0] + srng.randrange(64), off[1] + srng.randrange(64)))
        for v in verts:
            v.co.x = max(-reach, min(reach, v.co.x))
        if uv:
            for f in {f for v in verts for f in v.link_faces}:
                for loop in f.loops:
                    loop[b.uv].uv = uv(loop.vert.co)
        bmesh.ops.transform(b.bm, matrix=onto, verts=verts)

    # the houses with dragon heads are the great hall, under the newer thatch
    slope_mat = M["thatch"] if dragon else M["thatchold"]
    slope_snow = {}
    for sx in (-1, 1):
        cx = sx * (W / 2 + eave) / 2 - sx * 0.0
        cz = ridge_h - ((W / 2 + eave) / 2) * tanp + th / 2
        nrm = Vector((sx * math.sin(math.radians(pitch)), 0, math.cos(math.radians(pitch))))
        # the slope is modelled lying flat: x runs along the ridge (to the right for someone facing the slope),
        # y up the slope and z out of it
        onto = slope_frame((cx * 0.98, 0, cz), Vector((0, sx, 0)), nrm)
        vs = b.box((0, 0, 0), (2 * half_y, slope_len, th), M["thatchbare"], tile=1.5, bevel=0.03)
        # all that is random on a slope comes from one draw of the house's numbers and one tile offset
        srng = random.Random(1000 * seed + rng.randint(0, 999))
        off = b.part_off()
        slope_snow[sx] = (srng, off)
        # the picture goes on by hand, the ridge at its top: box mapping would turn it at 45 degrees of pitch.
        # It keeps its proportions, starts at a different place along every ridge, and v stays clear of its
        # first and last rows, which would bleed into each other
        u0 = srng.random()

        def picture_uv(c, u0=u0):
            return u0 + c.x / picture, max(0.002, 0.998 - 0.996 * (slope_len / 2 - c.y) / picture)

        top = b.mi(slope_mat)
        for f in {f for v in vs for f in v.link_faces}:
            f.normal_update()
            if f.normal.z > 0.7:
                f.material_index = top
                for loop in f.loops:
                    loop[b.uv].uv = picture_uv(loop.vert.co)
        bmesh.ops.transform(b.bm, matrix=onto, verts=vs)
        # the eave: the butt ends of the thatch make a thick, uneven dark edge
        rolls = max(2, round(2 * half_y / 3.2))
        for k in range(rolls):
            x = (k + 0.5 + srng.uniform(-0.15, 0.15)) * 2 * half_y / rolls - half_y
            heap((x, -slope_len / 2 + 0.03, 0.0), (srng.uniform(0.6, 0.75) * 2 * half_y / rolls, 0.11, th / 2 + 0.03),
                 half_y, onto, srng, off, M["thatchbare"], flat=False)
        # relief: a few low swells on the lower half, which carry the slope's own picture
        for k in range(2):
            ry = slope_len * srng.uniform(0.07, 0.11)
            heap((srng.uniform(-0.6, 0.6) * half_y, slope_len * srng.uniform(-0.32, 0.0), th / 2),
                 (ry * srng.uniform(1.4, 2.2), ry, srng.uniform(0.05, 0.08)), half_y, onto, srng, off, slope_mat,
                 picture_uv)
    # a thin roll of snow along the ridge: it lies over it like a saddle, its edges down on the slopes
    for v in b.blob((0, 0, ridge_h + th + 0.02), (0.17, half_y, 0.08), M["roof"], subdiv=3, rough=0.3,
                    seed=rng.randint(0, 999), nscale=3.0):
        v.co.z -= 0.9 * tanp * abs(v.co.x)
    # a line of snow along the top of each barge board (built below), from the eave to the ridge
    for sy in (-1, 1):
        for sx in (-1, 1):
            p0 = Vector((sx * (W / 2 + eave), sy * (D / 2 + gable_over + 0.05), ridge_h - (W / 2 + eave) * tanp + th + 0.05))
            ext = (Vector((0, p0.y, ridge_h + th + 0.05)) - p0).normalized()
            out = Vector((sx * ext.z, 0, -sx * ext.x))
            heap((0, 0, 0), (slope_len * 0.46, 0.09, 0.06), slope_len * 0.49,
                 slope_frame(p0 + ext * slope_len / 2 + out * 0.17, ext, out), *slope_snow[sx])
    # barge boards and crossed gable ends (dragon heads on the grand house)
    for sy in (-1, 1):
        y = sy * (D / 2 + gable_over + 0.05)
        for sx in (-1, 1):
            p0 = Vector((sx * (W / 2 + eave), y, ridge_h - (W / 2 + eave) * tanp + th + 0.05))
            p1 = Vector((0, y, ridge_h + th + 0.05))
            ext = (p1 - p0).normalized()
            # the hall's far gable has short board ends: its head reaches out level along the gable instead
            p2 = p1 + ext * (1.1 if dragon and not (grand and sy > 0) else 0.45)
            b.box((p0 + p2) / 2, ((p2 - p0).length, 0.1, 0.34), M[barge],
                  rot=(0, -math.atan2(ext.z, ext.x), 0), tile=1.0)
            if dragon:
                if grand:
                    # one head to each gable, as on a ship: at the front it tops the board that rises from the
                    # right, looking left over the crossing, and at the back the board from the other side
                    hall_finial(b, p2, ext, sx == -sy, sy < 0, rng.randint(0, 999))
                    continue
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
    if side_windows is None:
        side_windows = [(sx, wy, 1.35) for sx in (-1, 1) for wy in (-D / 4, D / 4) if rng.random() < 0.6]
    for sx, wy, wz in side_windows:
        c = Vector((sx * (W / 2 + r + 0.02), wy, wz))
        b.box(c, (0.06, 0.62, 0.6), M["darkwood"], tile=1.0)
        b.box(c + Vector((sx * 0.02, 0, 0)), (0.03, 0.5, 0.48), M["window"], tile=0.5)
        lights.append(c + Vector((sx * 0.9, 0, 0)))
    if door:
        dx = -W / 4 if windows and windows[0][0] >= 0 else W / 4
        c = Vector((dx, front_y - 0.02, 1.0))
        b.box(c, (0.95, 0.08, 2.0), M["darkwood"], tile=1.0)
        b.box(c + Vector((0, -0.05, 1.05)), (1.2, 0.18, 0.14), M["darkwood"], tile=1.0)
        # steps
        for i in range(2):
            b.box(c + Vector((0, -0.35 - i * 0.3, -0.95 - i * 0.12)), (1.3, 0.35, 0.16), M["darkwood"], tile=1.0)
        if porch:
            # a small roof over the door, heavy with snow
            pz = 2.25
            for px in (-0.75, 0.75):
                b.cylinder((dx + px, front_y - 0.95, 0), (dx + px, front_y - 0.95, pz), 0.06, segs=8, side=M["darkwood"],
                           cap=M["darkwood"])
            b.box((dx, front_y - 0.5, pz + 0.12), (1.9, 1.25, 0.1), M["thatchbare"], rot=(math.radians(-18), 0, 0), tile=1.6)
            b.blob((dx, front_y - 0.52, pz + 0.24), (0.98, 0.66, 0.12), M["snowcap"], subdiv=3, rough=0.15,
                   seed=rng.randint(0, 99), flat_bottom=True)
    # hanging lanterns: an iron cap over a glowing glass body
    lamps = []
    for lx, ly, lz in lanterns:
        c = Vector((lx, ly, lz))
        b.box(c, (0.17, 0.17, 0.24), M["glass"], tile=1.0)
        b.box(c + Vector((0, 0, 0.15)), (0.23, 0.23, 0.05), M["iron"], tile=1.0)
        b.cylinder(c + Vector((0, 0, 0.17)), c + Vector((0, 0, 0.42)), 0.012, segs=5, side=M["iron"])
        lamps.append(c)
    if grand:
        lights.extend(build_hall_front(b, W, D, top, ridge_h, ridge_h + th + 0.05, rng))
    chimney_top = None
    if chimney:
        cx, cy = chimney if isinstance(chimney, tuple) else (W * 0.18 * (1 if rng.random() < 0.5 else -1), D * 0.2)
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
    return ob, lights, lamps, chimney_top


# ============================================================== spruce trees
def build_spruce(name, height=14.0, seed=0, lod=1.0, narrow=1.0, start=1.6, skirt=0.0, needles="needles", trunk=1.0):
    b = Builder()
    rng = random.Random(seed)
    b.cylinder((0, 0, -0.5), (0, 0, height), 0.22 * height / 14 * trunk, 0.02, segs=10, side=M["bark"], cap=None, tile=1.0,
               rings=4)
    z = start + rng.uniform(0, 0.6)
    whorl = 0
    while z < height - 0.3:
        t = (z - 1.0) / (height - 1.0)
        length = ((0.2 + 0.8 * (1 - t) ** 1.1) * height * 0.17 + 0.3) * narrow
        if skirt:
            length *= 0.4 + 0.6 * smoothstep(start, start + skirt, z)      # an old tree: its lowest boughs are short
        count = max(5, int((9 + 6 * (1 - t)) * lod))
        for i in range(count):
            a = 2 * math.pi * (i + rng.random() * 0.5) / count + whorl * 0.7
            d = Vector((math.cos(a), math.sin(a), 0))
            # each bough is rolled a little about its own length, so the cards never line up
            s = Vector((-d.y, d.x, rng.uniform(-0.35, 0.35))).normalized()
            droop = rng.uniform(0.25, 0.45) + 0.2 * (1 - t)
            pts = []
            widths = []
            sides = []
            nseg = 4
            for k in range(nseg + 1):
                u = k / nseg
                p = Vector((0, 0, z)) + d * (u * length) + Vector((0, 0, -droop * length * (u ** 1.6) + 0.15 * u * length))
                pts.append(p)
                widths.append(length * 0.5)      # the picture of the bough is twice as long as it is wide
                sides.append(s)
            left, right = b.quad_strip(pts, widths, sides, M[needles])
            # snow sits on the upper surface of every branch from mid-height up
            if rng.random() < 0.45:
                spts = [p + Vector((0, 0, 0.05 + 0.02 * k)) for k, p in enumerate(pts)]
                b.quad_strip(spts, widths, sides, M["needlesnow"])
        z += rng.uniform(0.3, 0.45) * (height / 14) ** 0.5
        whorl += 1
    # tip
    b.cylinder((0, 0, height - 0.3), (0, 0, height + 0.6), 0.03, 0.005, segs=6, side=M["bark"])
    ob = b.finish(name, "TreeProtos", smooth=False)
    return ob


# Solid parts of the two card pictures. Seen from 40 m and more, a whole card's feathered picture averages out to
# a grey veil, so the far spruces take their core and their snow from these alone.
NEEDLE_STEM = (0.5, 0.12, 0.88)             # the bough's stem in spruce_branch.png: its u, and v from foot to tip
SNOW_SOLID = (0.309, 0.126, 0.355, 0.36)    # the most thickly covered strip of spruce_snow.png: (u0, v0, u1, v1)


def build_far_spruce(name, height=18.0, seed=0, narrow=1.0, boughs=16, snow=0.65):
    """A spruce of the forest beyond the water, which the hero camera sees from 40 to 170 m away, where the cards of
    build_spruce read as giant feathers. A black core keeps the crown solid and dark between the boughs. The boughs
    hang 15 to 40 degrees, so their upper side faces the camera, which sees them from level or below, and the tiers
    stand apart by most of a bough's drop, so each reads on its own. The snow is a ribbon along the top of a bough,
    cut from solid snow, so it stays a crisp pale shape."""
    b = Builder()
    rng = random.Random(seed)
    b.cylinder((0, 0, -0.5), (0, 0, height), 0.22 * height / 14, 0.02, segs=8, side=M["bark"], tile=1.0, rings=4)
    reach = (height * 0.17 + 0.3) * narrow          # the longest bough, at the foot of the crown
    core = b.cylinder((0, 0, 0.8), (0, 0, height - 0.5), reach * 0.36, 0.02, segs=8, side=M["needles"])
    stem_u, foot_v, tip_v = NEEDLE_STEM
    for f in {f for ring in core for v in ring for f in v.link_faces}:
        for loop in f.loops:
            loop[b.uv].uv = (stem_u, foot_v + (tip_v - foot_v) * loop.vert.co.z / height)
    z = 1.3 + rng.uniform(0, 0.4)
    tier = 0
    while z < height - 0.4:
        t = (z - 1.0) / (height - 1.0)
        length = ((0.2 + 0.8 * (1 - t) ** 1.1) * height * 0.17 + 0.3) * narrow
        count = max(6, int(boughs * (0.55 + 0.45 * (1 - t))))
        for i in range(count):
            a = 2 * math.pi * (i + rng.random() * 0.5) / count + tier * 0.7
            d = Vector((math.cos(a), math.sin(a), 0))
            s = Vector((-d.y, d.x, rng.uniform(-0.2, 0.2))).normalized()
            droop = math.radians(rng.uniform(15, 32) + 8 * (1 - t))      # the long low boughs hang the most

            def along(u, lift=0.0):
                return Vector((0, 0, z + lift)) + d * (length * u * math.cos(droop)) + Vector(
                    (0, 0, length * (0.1 * u - math.sin(droop) * u ** 1.3)))

            b.quad_strip([along(k / 4) for k in range(5)], [length * 0.5] * 5, [s] * 5, M["needles"])
            if rng.random() < snow:
                # thickest in the middle of the bough, thin at both ends. The ribbon is tipped about the bough, so
                # a bough seen side-on shows its snow as a pale streak along its top as well
                w = length * rng.uniform(0.13, 0.2)
                tip = math.radians(rng.uniform(35, 60))
                side = (s * math.cos(tip) + Vector((0, 0, math.sin(tip)))).normalized()
                pts = [along(0.15 + 0.75 * k / 4, 0.05 + 0.5 * w * math.sin(tip)) for k in range(5)]
                widths = [w * max(0.2, math.sin(math.pi * k / 4)) for k in range(5)]
                left, _ = b.quad_strip(pts, widths, [side] * 5, M["needlesnow"])
                u0, v0, u1, v1 = SNOW_SOLID
                for f in {f for v in left for f in v.link_faces}:
                    for loop in f.loops:
                        u, v = loop[b.uv].uv
                        loop[b.uv].uv = (u0 + (u1 - u0) * u, v0 + (v1 - v0) * v)
        z += max(0.45, 0.42 * length) + rng.uniform(0, 0.12)
        tier += 1
    b.cylinder((0, 0, height - 0.3), (0, 0, height + 0.6), 0.03, 0.005, segs=6, side=M["bark"])
    return b.finish(name, "TreeProtos", smooth=False)


# ============================================================== backdrop
# The skyline beyond the forest as the reference shows it from the hero camera: (place across the picture,
# height in the picture of the ridge). Low hills under the afterglow on the left, rising to a snowy shoulder
# in the middle that runs on behind the trees.
SKYLINE = [(-0.7, 0.24), (0.0, 0.232), (0.22, 0.226), (0.30, 0.217), (0.34, 0.206), (0.38, 0.186), (0.44, 0.132),
           (0.48, 0.107), (0.52, 0.100), (0.56, 0.094), (0.70, 0.07), (0.9, 0.06), (1.7, 0.10)]


def skyline(fx):
    for (x0, y0), (x1, y1) in zip(SKYLINE[:-1], SKYLINE[1:]):
        if fx <= x1:
            t = smoothstep(x0, x1, fx)
            return y0 + (y1 - y0) * t
    return SKYLINE[-1][1]


MOUNTAIN_CREST_V = 0.875    # V of the crest in the mountain's picture (the same number as in texgen.py)


def build_mountains():
    """A wall of mountain 300 to 540 m out. Each column of the mesh lies in one vertical plane through the hero
    camera, and its crest is the point the camera sees at the skyline's height, so the ridge line in the
    picture is exactly SKYLINE (plus small crags).

    The wall carries one picture, painted for this camera (texgen.mountain): U runs along the skyline, and V
    is how high the camera looks to see a point, from eye level (0) to the crest (MOUNTAIN_CREST_V). So what
    is painted a third of the way down from the crest shows a third of the way down in the hero shot, however
    the slope is shaped. The far side of the ridge takes the rest of V."""
    b = Builder()
    mi = b.mi(M["mountain"])
    cols, rows = 260, 24
    r0, r_crest, r1 = 300.0, 470.0, 540.0
    verts = []
    vs = []
    for i in range(cols + 1):
        fx = SKYLINE[0][0] + (SKYLINE[-1][0] - SKYLINE[0][0]) * i / cols
        crag = 0.006 * noise.noise(Vector((fx * 23.0, 0.5, 0.0))) + 0.003 * noise.noise(Vector((fx * 71.0, 1.5, 0.0)))
        eye, d = frame_ray(fx, skyline(fx) + crag)
        flat = d.xy.normalized()
        rise = d.z / d.xy.length                    # the crest rises this many metres per metre of distance
        row = []
        vrow = []
        for j in range(rows + 1):
            r = r0 + (r1 - r0) * j / rows
            # the slope climbs to the crest, then falls away behind it
            g = smoothstep(r0 - 40.0, r_crest, r) if r <= r_crest else 1.0 - 0.5 * smoothstep(r_crest, r1, r)
            relief = 5.0 * noise.noise(Vector((fx * 40.0, r * 0.03, 3.0))) * (1.0 - g) * g * 4.0
            z = eye.z + rise * r * g + relief - 14.0 * (1.0 - g)
            row.append(b.bm.verts.new((eye.x + flat.x * r, eye.y + flat.y * r, z)))
            if r <= r_crest:
                vrow.append(MOUNTAIN_CREST_V * min(max((z - eye.z) / (r * rise), 0.0), 1.0))
            else:
                vrow.append(MOUNTAIN_CREST_V + (1.0 - MOUNTAIN_CREST_V) * (r - r_crest) / (r1 - r_crest))
        verts.append(row)
        vs.append(vrow)
    for i in range(cols):
        for j in range(rows):
            f = b.bm.faces.new((verts[i][j], verts[i + 1][j], verts[i + 1][j + 1], verts[i][j + 1]))
            f.material_index = mi
            for loop, (ii, jj) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                loop[b.uv].uv = (ii / cols, vs[ii][jj])
    return b.finish("Mountains", "Backdrop")


def build_moon():
    b = Builder()
    mi = b.mi(M["moon"])
    c = Vector((-58.6, 440.8, 87.58))
    s = 5.8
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


def point_light(name, loc, energy, color, radius=0.1, coll_name="Lights", mirrored=True):
    """mirrored=False: the water does not mirror the bare lamp. On broken water a path tracer turns such a lamp
    into sparks and a grey sheen; the village lamps' columns of light on the pool are laid there instead
    (build_reflections)."""
    ld = bpy.data.lights.new(name, "POINT")
    ld.energy = energy
    ld.color = color
    ld.shadow_soft_size = radius
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    ob.visible_glossy = mirrored
    ob.visible_camera = False    # the lantern glass and the window panes show the glow, not the lamp itself
    coll(coll_name).objects.link(ob)
    LAYOUT["lights"].append(dict(name=name, pos=list(loc), energy=energy, color=list(color), kind="point"))
    return ob


# How high the tree tops may reach in the hero shot, as (up to this place across the picture, highest top).
# The reference keeps the afterglow, the mountain and the sky open to the left of the hall.
TREE_LINE = ((0.19, None), (0.40, 0.195), (0.50, 0.185), (0.52, 0.17), (0.55, 0.10), (0.585, 0.135), (0.64, 0.065),
             (0.685, 0.04))


def tree_height(x, y, ground, h):
    """The height a tree at (x, y) may have: h, or less where it would rise above TREE_LINE in the hero shot."""
    fx, fy, z = to_frame((x, y, ground + h))
    if z < 1.0 or fx < 0.0:
        return h
    for x_end, top in TREE_LINE:
        if fx <= x_end:
            if top is None or fy >= top:
                return h
            eye, _ = frame_ray(0.5, 0.5)
            dist = math.hypot(x - eye.x, y - eye.y)
            return max(0.0, frame_point_at(fx, top, dist).z - ground)
    return h


# The reference shows a bank of snow between the trees just left of the hall's gable, in this part of the hero
# shot: (x0, x1, y0, y1). A tree nearer than CLEARING_DEPTH metres that would cover more than a fifth of it is left
# out. The trees that only touch its edges frame it, and further away they stand on the bank itself, as a few do in
# the reference. Left of it the hill is too low to show behind the trees.
FOREST_CLEARING = (0.66, 0.705, 0.16, 0.215)
CLEARING_DEPTH = 130.0
FAR_REACH = 3.2         # how far the boughs of an 18 m far spruce reach out from its trunk, in metres


def clearing_cover(x, y, ground, h):
    """The share of FOREST_CLEARING that a far spruce of height h at (x, y) would cover in the hero shot, taking
    its crown as a cone from its foot to its top. A tree beyond CLEARING_DEPTH covers none of it."""
    fx, foot, dist = to_frame((x, y, ground))
    top = to_frame((x, y, ground + h))[1]
    x0, x1, y0, y1 = FOREST_CLEARING
    if dist < 1.0 or dist > CLEARING_DEPTH or foot <= top:
        return 0.0
    full = FAR_REACH * h / 18.0 / dist * CAM_LENS / CAM_SENSOR      # half the crown's width at its foot
    rows = 12
    cover = 0.0
    for k in range(rows):
        fy = y0 + (y1 - y0) * (k + 0.5) / rows
        if top < fy < foot:
            half = full * (fy - top) / (foot - top)
            cover += max(0.0, min(x1, fx + half) - max(x0, fx - half)) / (x1 - x0)
    return cover / rows


def place_forest(protos):
    rng = random.Random(99)
    houses_xy = [(h["x"], h["y"]) for h in HOUSES]
    placed = []
    far = protos[6:9]                   # Spruce_Far_A, B and C

    def ok(x, y, mind):
        for hx, hy in houses_xy:
            if abs(x - hx) < 7 and abs(y - hy) < 8:
                return False
        if not (far_shore(x, y)[0] > 3.0 or near_shore(x, y) > 1.8):
            return False
        for px, py, pr in placed:
            if (x - px) ** 2 + (y - py) ** 2 < (mind * 0.5 + pr * 0.5) ** 2:
                return False
        return True

    regions = [
        # (xmin, xmax, ymin, ymax, count, min_dist, hmin, hmax)
        (12, 90, 55, 170, 420, 4.0, 12, 22),   # hill behind the village (gaps show the snowy slope)
        (-70, 12, 58, 150, 330, 3.2, 5, 10),    # low far shore forest under the afterglow
        (-90, -35, 58, 170, 220, 3.4, 6, 12),  # far left shore
        (34, 80, 14, 60, 170, 3.2, 12, 22),     # right of the village
        (-30, -9, 0, 30, 60, 3.5, 12, 22, 4),   # near left woods: near enough to show their green
        (-14, -4.5, 7, 22, 14, 2.2, 1.6, 2.8),  # young spruces on the near bank behind the fence
        # more spruces on the hill and right of the village, where the far spruces, slimmer than the old ones,
        # need closer ranks. They come last, so every tree above keeps its place
        (12, 90, 55, 170, 260, 2.4, 12, 22),
        (34, 80, 14, 60, 90, 2.4, 12, 22),
    ]
    # two tall slim spruces on the near left, where the reference shows their trunks running up the whole
    # picture: (place across the picture, distance from the camera, height)
    for fx, dist, h in ((0.102, 19.0, 26.0), (0.02, 17.0, 23.0)):
        q = frame_point_at(fx, 0.4, dist)
        instance(protos[5], (q.x, q.y, ground_height(q.x, q.y) - 0.2), fx * 40.0, h / 18.0)
        placed.append((q.x, q.y, 4.0))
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
            g = ground_height(x, y)
            fit = tree_height(x, y, g, h)
            if fit < h:
                if fit < 0.45 * h0:
                    continue                      # no room for a tree here under the sky line
                h = fit * rng.uniform(0.82, 1.0)
            kind = only if only is not None else rng.randrange(3)
            rot = rng.uniform(0, 6.28)
            proto = protos[kind]
            if only is None and far_shore(x, y)[0] > 0.0:
                proto = far[kind]           # beyond the water the hero shot sees the trees from far off
            # a tree in front of the clearing is left out, but its turn is still drawn and it still counts as
            # placed, so the trees after it keep their places
            if not (proto in far and clearing_cover(x, y, g, h) > 0.2):
                instance(proto, (x, y, g - 0.2), rot, h / 18.0)
            placed.append((x, y, mind))
            n += 1
    # single trees the reference shows: the tall spruce behind the pool house, and two small snowy ones by the wall
    for fx, fy, dist, h in ((0.535, 0.30, 68.0, 11.5), (0.917, 0.35, 36.5, 2.0), (0.966, 0.35, 39.0, 2.2), (0.415, 0.33, 66.0, 8.0),
                            (0.265, 0.345, 65.0, 5.5)):
        q = frame_point_at(fx, fy, dist)
        instance(protos[int(h) % 3], (q.x, q.y, ground_height(q.x, q.y) - 0.1), h * 1.7, h / 18.0)


# The village, fitted to the reference shot: the hall with its gable to the ford and a wing at its side,
# a store house beyond it, the long house, the house behind, and two small ones on the pool.
# x, y = centre; z = the level ground it stands on; rot = turn about Z (the front gable faces local -Y).
HOUSES = [
    # the hall's second lantern hangs behind its balcony's left post: the reference shows no lamp there, but
    # the forecourt's snow needs its light
    dict(name="Hall", x=24.3, y=37.0, z=1.35, rot=-1.08, W=7.4, D=8.0, wall_h=2.2, pitch=47.5, dragon=True, grand=True,
         windows=(), door=False, side_windows=((1, -1.5, 1.3), (1, 1.8, 1.3)), barge="planks",
         lanterns=((0.45, -4.42, 1.3), (-1.76, -4.93, 1.85)), chimney=(0.0, 1.6)),
    dict(name="HallWing", x=26.9, y=38.0, z=1.35, rot=0.62, W=4.6, D=7.5, wall_h=2.2, pitch=54, dragon=True,
         windows=((0.0, 2.6),), side_windows=(), door=False, chimney=None),
    dict(name="StoreHouse", x=32.8, y=32.8, z=1.35, rot=0.95, W=5.0, D=5.0, wall_h=2.0, pitch=42,
         windows=((1.0, 1.2),), side_windows=((-1, 0.6, 1.25),), door=False, chimney=None),
    dict(name="LongHouse", x=14.5, y=49.6, z=0.7, rot=0.268, W=3.9, D=10.5, wall_h=2.3, pitch=54,
         windows=((0.0, 2.9),), side_windows=((-1, 2.6, 1.3),), porch=True, door=True,
         lanterns=((1.35, -5.75, 1.75), (-2.2, 3.9, 1.5)), chimney=(0.0, -1.2)),
    dict(name="BackHouse", x=20.9, y=49.3, z=1.0, rot=-0.3, W=3.6, D=6.0, wall_h=2.2, pitch=54,
         windows=((-0.9, 1.3), (0.9, 1.3)), side_windows=(), door=False, chimney=None),
    dict(name="PoolHouse", x=7.5, y=56.6, z=0.5, rot=0.45, W=3.4, D=9.0, wall_h=2.0, pitch=52,
         windows=((0.0, 2.45),), side_windows=((-1, -1.2, 1.2),), door=False,
         lanterns=((-1.95, 0.6, 1.3), (-1.95, 2.2, 1.3)), chimney=(0.0, 0.5)),
    dict(name="PoolHut", x=0.5, y=61.2, z=0.4, rot=-0.2, W=2.6, D=5.0, wall_h=1.3, pitch=45,
         windows=((0.1, 1.25),), side_windows=(), door=False, lanterns=((-1.6, -2.3, 0.95), (1.6, -2.3, 0.95)),
         chimney=(0.0, 0.0), smoke=False),
]
# level ground under every house, and the hall's forecourt behind its low wall
PADS.extend((h["x"], h["y"], max(h["W"], h["D"]) / 2 + 1.0, h["z"], 4.0) for h in HOUSES)
PADS.append((20.4, 30.6, 4.6, 1.3, 1.6))
LAMP_COLOR = (1.0, 0.3, 0.06)     # deep orange: on blue-lit snow it gives the warm pools of the reference
HOUSE_LAMP_COLOR = (1.0, 0.22, 0.015) # the lamps on the houses: deeper still, they light tarred wood


def lantern_post(b, x, y, height=1.25, seed=0):
    """A lantern on a short post. Returns where its light sits."""
    z = ground_height(x, y)
    b.cylinder((x, y, z - 0.3), (x, y, z + height), 0.06, 0.05, segs=8, side=M["darkwood"], cap=M["logend"])
    c = Vector((x, y, z + height + 0.14))
    b.box(c, (0.14, 0.14, 0.2), M["glass"], tile=1.0)
    b.box(c + Vector((0, 0, 0.125)), (0.2, 0.2, 0.05), M["iron"], tile=1.0)
    b.box(c - Vector((0, 0, 0.115)), (0.17, 0.17, 0.03), M["iron"], tile=1.0)
    b.blob(c + Vector((0, 0, 0.17)), (0.12, 0.12, 0.045), M["snowcap"], subdiv=2, rough=0.2, seed=900 + seed, flat_bottom=True)
    return c + Vector((0.16, -0.16, -0.05))      # the lamp itself sits beside the glass, in free air


def build_village_shore():
    """The village side of the ford: the hall's low dry-stone wall and steps, a boardwalk on piles along
    the pool, standing stones, lantern posts, snow-covered rocks on the slope, and old posts in the water."""
    b = Builder()
    rng = random.Random(123)
    # ---- low dry-stone wall along the front of the hall's forecourt, two to three courses of rough blocks.
    # It stands sunk into the ground by sink, so that the hall's door shows over it as in the reference
    sink = 0.25
    w0 = frame_point(0.762, 0.372, 0.9)
    w1 = frame_point(0.897, 0.372, 0.95)
    along = (w1 - w0)
    n = int(along.length / 0.62)
    ang = math.atan2(along.y, along.x)
    for i in range(n):
        c = w0.lerp(w1, (i + 0.5) / n)
        base = ground_height(c.x, c.y) - 0.35
        z = base
        course = 0
        while z < 1.62:
            h = rng.uniform(0.22, 0.34)
            L = along.length / n * rng.uniform(0.95, 1.2)
            shift = Vector((math.cos(ang), math.sin(ang), 0)) * (0.3 if course % 2 else 0.0)
            b.box(Vector((c.x, c.y, z + h / 2 - sink)) + shift, (L, rng.uniform(0.5, 0.62), h), M["wallstone"],
                  rot=(rng.uniform(-0.04, 0.04), 0, ang + rng.uniform(-0.06, 0.06)), tile=0.9, bevel=0.05)
            z += h * 0.96
            course += 1
        b.blob((c.x, c.y, z + 0.02 - sink), (along.length / n * 0.7, 0.34, 0.09), M["snowcap"], subdiv=2, rough=0.3, seed=i,
               flat_bottom=True)
    # ---- steps up to the forecourt at the left end of the wall: dark wooden steps that end where the ground
    # reaches the forecourt's level, a little proud of the slope, with snow rounded over the front edge of each
    # tread, so that from the ford every step shows as a white edge over a dark riser
    foot = frame_point(0.744, 0.384, 0.5)
    head = foot.lerp(frame_point(0.752, 0.350, 1.3), 0.47)
    run = (head - foot)
    run.z = 0
    steps = 3
    tang = math.atan2(run.y, run.x)
    z0 = ground_height(foot.x, foot.y)
    for k in range(steps):
        t = (k + 0.5) / steps
        c = foot + run * t
        z = z0 + (1.3 - z0) * (k + 1) / steps + 0.1
        b.box((c.x, c.y, z - 0.15), (run.length / steps * 1.15, 1.2, 0.3), M["darkwood"], rot=(0, 0, tang), tile=0.9, bevel=0.04)
        vs = b.blob((0, 0, 0), (run.length / steps * 0.6, 0.64, 0.08), M["snowcap"], subdiv=2, rough=0.25, seed=100 + k)
        lip = c - run * (0.15 / steps)
        bmesh.ops.transform(b.bm, matrix=Matrix.Translation((lip.x, lip.y, z)) @ Matrix.Rotation(tang, 4, "Z"), verts=vs)
    # ---- boardwalk on piles along the pool, in front of the small houses
    walk = [frame_point(fx, fy, 0.45) for fx, fy in ((0.463, 0.357), (0.497, 0.360), (0.530, 0.363), (0.560, 0.366))]
    for a, c in zip(walk[:-1], walk[1:]):
        d = (c - a)
        side = Vector((-d.y, d.x, 0)).normalized()
        ang_w = math.atan2(d.y, d.x)
        mid = (a + c) / 2
        b.box(mid, (d.length + 0.1, 1.3, 0.1), M["planks"], rot=(0, 0, ang_w), tile=1.0)
        vs = b.blob((0, 0, 0), (d.length * 0.5, 0.55, 0.05), M["snowcap"], subdiv=3, rough=0.25, seed=rng.randint(0, 99),
                    flat_bottom=True, uv_off=b.part_off())
        bmesh.ops.transform(b.bm, matrix=Matrix.Translation(mid + Vector((0, 0, 0.06))) @ Matrix.Rotation(ang_w, 4, "Z"), verts=vs)
        for t in (0.0, 0.5):
            for k in (-1, 1):
                q = a + d * t + side * 0.6 * k
                top = 1.35 if k < 0 else 0.5
                b.cylinder((q.x, q.y, -1.0), (q.x, q.y, top), 0.06, segs=7, side=M["darkwood"], cap=M["logend"], tile=0.6)
        for h in (0.85, 1.3):   # the rail on the water side
            b.cylinder(a - side * 0.6 + Vector((0, 0, h)), c - side * 0.6 + Vector((0, 0, h)), 0.04, segs=6,
                       side=M["planks"], cap=M["logend"], tile=0.8)
    # ---- two standing stones on the slope below the long house
    for (fx, fy, h, rx) in ((0.626, 0.3734, 1.5, 0.2), (0.657, 0.3734, 2.0, 0.34)):
        q = frame_point(fx, fy, 0.6)
        z = ground_height(q.x, q.y)
        vs = b.blob((q.x, q.y, z + h * 0.45), (rx, rx * 0.7, h * 0.6), M["stone"], subdiv=3, rough=0.12, seed=rng.randint(0, 99))
        for v in vs:        # taper towards the top
            k = max(0.0, (v.co.z - z) / h)
            v.co.x = q.x + (v.co.x - q.x) * (1 - 0.45 * k)
            v.co.y = q.y + (v.co.y - q.y) * (1 - 0.45 * k)
        b.blob((q.x, q.y, z + h * 1.02), (rx * 0.5, rx * 0.4, 0.07), M["snowcap"], subdiv=2, rough=0.3, seed=rng.randint(0, 99))
        b.blob((q.x, q.y, z + 0.02), (rx * 2.0, rx * 1.6, 0.14), M["snowfar"], subdiv=3, rough=0.3, seed=rng.randint(0, 99),
               flat_bottom=True)
    # ---- snow-covered rocks on the slope and along the water's edge
    spots = [(0.640, 0.383, 0.6), (0.60, 0.40, 0.45), (0.585, 0.392, 0.35), (0.70, 0.405, 0.4), (0.775, 0.42, 0.5),
             (0.86, 0.425, 0.55), (0.94, 0.458, 0.75), (0.905, 0.445, 0.4), (0.975, 0.425, 0.5), (0.83, 0.405, 0.35),
             (0.665, 0.412, 0.3), (0.72, 0.42, 0.3), (0.99, 0.47, 0.45)]
    for i, (fx, fy, r) in enumerate(spots):
        q = frame_point(fx, fy, 0.3)
        z = ground_height(q.x, q.y)
        b.blob((q.x, q.y, z - r * 0.12), (r, r * 0.8, r * 0.6), M["stone"], subdiv=3, rough=0.35, seed=rng.randint(0, 999))
        b.blob((q.x, q.y + 0.05, z + r * 0.2), (r * 0.9, r * 0.75, r * 0.34), M["snowcap"], subdiv=3, rough=0.3,
               seed=rng.randint(0, 999))
        b.blob((q.x + r * 0.3, q.y - r * 0.2, z - 0.02), (r * 1.6, r * 1.3, r * 0.22), M["snowfar"], subdiv=3, rough=0.3,
               seed=rng.randint(0, 999), flat_bottom=True)
    # ---- more stones, large and small, scattered down the slope: dark heads showing through the snow, and
    # patches where the snow has slid off the frozen earth
    waterline = ((0.55, 0.412), (0.61, 0.43), (0.682, 0.428), (0.82, 0.455), (0.895, 0.505), (1.0, 0.54))
    placed = 0
    while placed < 46:
        fx = rng.uniform(0.575, 1.0)
        low = waterline[-1][1]
        for (x0, y0), (x1, y1) in zip(waterline[:-1], waterline[1:]):
            if fx <= x1:
                low = y0 + (y1 - y0) * (fx - x0) / (x1 - x0)
                break
        fy = rng.uniform(0.386, low + 0.004)
        q = frame_point(fx, fy, 0.4)
        if far_shore(q.x, q.y)[0] < 0.2:
            continue
        placed += 1
        z = ground_height(q.x, q.y)
        r = rng.uniform(0.14, 0.34) * (1.5 if rng.random() < 0.2 else 1.0)
        if placed % 4 == 0:
            vs = b.blob((q.x, q.y, z + 0.01), (r * 2.6, r * 1.9, 0.05), M["earth"], subdiv=3, rough=0.5, seed=rng.randint(0, 999),
                        flat_bottom=True, nscale=3.0)
            continue
        b.blob((q.x, q.y, z + r * 0.15), (r, r * rng.uniform(0.7, 0.95), r * rng.uniform(0.55, 0.8)), M["stone"], subdiv=3, rough=0.4,
               seed=rng.randint(0, 999))
        if rng.random() < 0.6:
            b.blob((q.x, q.y + r * 0.1, z + r * 0.62), (r * 0.7, r * 0.6, r * 0.2), M["snowcap"], subdiv=2, rough=0.3,
                   seed=rng.randint(0, 999))
    # ---- the rail fence along the path in front of the long house, as far as the steps
    rail = [frame_point(fx, fy, 0.75) for fx, fy in ((0.598, 0.362), (0.625, 0.363), (0.652, 0.364), (0.680, 0.365), (0.708, 0.366),
                                                       (0.735, 0.367))]
    for q in rail:
        z = ground_height(q.x, q.y)
        b.cylinder((q.x, q.y, z - 0.3), (q.x, q.y, z + 1.05), 0.06, segs=7, side=M["darkwood"], cap=M["logend"], tile=0.6)
        b.blob((q.x, q.y, z + 1.08), (0.08, 0.08, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=rng.randint(0, 99))
    for a, c in zip(rail[:-1], rail[1:]):
        for h in (0.5, 0.9):
            za = ground_height(a.x, a.y) + h
            zc = ground_height(c.x, c.y) + h
            b.cylinder((a.x, a.y, za), (c.x, c.y, zc), 0.045, segs=6, side=M["planks"], cap=M["logend"], tile=0.8)
            snow_on_log(b, (a.x, a.y, za), (c.x, c.y, zc), 0.055, rng.randint(0, 999))
    # ---- a short rail fence beside the steps
    f0 = frame_point(0.692, 0.392, 0.6)
    f1 = frame_point(0.737, 0.388, 0.6)
    pts = [f0.lerp(f1, t) for t in (0.0, 0.5, 1.0)]
    for q in pts:
        z = ground_height(q.x, q.y)
        b.cylinder((q.x, q.y, z - 0.3), (q.x, q.y, z + 0.95), 0.06, segs=7, side=M["darkwood"], cap=M["logend"], tile=0.6)
        b.blob((q.x, q.y, z + 0.98), (0.08, 0.08, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=rng.randint(0, 99))
    for a, c in zip(pts[:-1], pts[1:]):
        for h in (0.4, 0.8):
            za = ground_height(a.x, a.y) + h
            zc = ground_height(c.x, c.y) + h
            b.cylinder((a.x, a.y, za), (c.x, c.y, zc), 0.04, segs=6, side=M["planks"], cap=M["logend"], tile=0.8)
            snow_on_log(b, (a.x, a.y, za), (c.x, c.y, zc), 0.05, rng.randint(0, 999))
    # ---- old posts in the pool, each with a collar of ice
    for i, (fx, fy, h, lean) in enumerate(((0.421, 0.457, 0.55, 0.1), (0.4645, 0.460, 0.8, -0.25), (0.5065, 0.494, 0.22, 0.0),
                                           (0.552, 0.452, 0.5, 0.15))):
        q = frame_point(fx, fy, -0.05)
        top = Vector((q.x + lean * h, q.y, h))
        b.cylinder((q.x, q.y, -1.2), top, 0.09, 0.08, segs=8, side=M["darkwood"], cap=M["logend"], tile=0.6)
        b.blob(top + Vector((0, 0, 0.03)), (0.1, 0.1, 0.05), M["snowcap"], subdiv=2, rough=0.25, seed=rng.randint(0, 99))
        b.blob((q.x + 0.25, q.y, -0.04), (rng.uniform(0.45, 0.8), rng.uniform(0.3, 0.45), 0.035), M["snowcap"], subdiv=3,
               rough=0.35, seed=rng.randint(0, 99), flat_bottom=True)
    # ---- drifts and bare bushes down the slope: the bank is rough ground
    placed = 0
    while placed < 72:
        fx = rng.uniform(0.575, 1.02)
        low = waterline[-1][1]
        for (x0, y0), (x1, y1) in zip(waterline[:-1], waterline[1:]):
            if fx <= x1:
                low = y0 + (y1 - y0) * (fx - x0) / (x1 - x0)
                break
        q = frame_point(fx, rng.uniform(0.378, low), 0.5)
        if far_shore(q.x, q.y)[0] < 0.6:
            continue
        placed += 1
        z = ground_height(q.x, q.y)
        if placed % 4 == 0:
            h = rng.uniform(0.35, 0.7)
            b.blob((q.x, q.y, z + h * 0.3), (h * rng.uniform(0.6, 1.0), h * rng.uniform(0.5, 0.8), h * 0.55), M["darkwood"], subdiv=2,
                   rough=0.7, seed=rng.randint(0, 999), nscale=3.0)
            for _ in range(7):
                a = rng.uniform(0, 2 * math.pi)
                lean = rng.uniform(0.3, 0.9)
                b.cylinder((q.x, q.y, z), (q.x + math.cos(a) * lean * h, q.y + math.sin(a) * lean * h, z + h * rng.uniform(0.9, 1.5)),
                           0.03, 0.012, segs=5, side=M["darkwood"])
            b.blob((q.x, q.y + h * 0.1, z + h * 0.72), (h * 0.5, h * 0.4, h * 0.16), M["snowcap"], subdiv=2, rough=0.4,
                   seed=rng.randint(0, 999))
        else:
            r = rng.uniform(0.7, 1.9)
            b.blob((q.x, q.y, z - 0.05), (r, r * rng.uniform(0.5, 0.8), rng.uniform(0.16, 0.42)), M["snowfar"], subdiv=3,
                   rough=0.35, seed=rng.randint(0, 999), flat_bottom=True)
    # ---- lantern posts: by the standing stones, at the foot of the steps and at the far end of the wall
    # The light of each is a wide, soft pool on the snow, as the reference shows them: it comes from well above
    # the lantern, which at its own height would only burn a small white spot into the snow at its foot
    for i, (fx, fy, gz, watts, up) in enumerate(((0.674, 0.375, 0.6, 600.0, 1.2), (0.722, 0.383, 0.55, 650.0, 1.2),
                                                 (0.915, 0.392, 0.9, 1100.0, 0.7), (0.612, 0.371, 0.58, 600.0, 1.2),
                                                 (0.638, 0.386, 0.5, 600.0, 1.2))):
        q = frame_point(fx, fy, gz)
        c = lantern_post(b, q.x, q.y, height=0.85, seed=i)
        point_light("ShoreLantern_%d" % i, c + Vector((0, 0, up)), watts, LAMP_COLOR, 0.08, mirrored=False)
    # ---- a low rail fence along the top of the forecourt wall, whose first post stands at the right of the top
    # of the steps, and a hand rail with snow on it down their left side. They come last, so that the parts
    # above keep their places and texture offsets
    tops = []
    for k, q in enumerate((foot, head)):
        q = q + Vector((-run.y, run.x, 0)).normalized() * 0.62
        z = ground_height(q.x, q.y)
        b.cylinder((q.x, q.y, z - 0.3), (q.x, q.y, z + 0.75), 0.07, segs=7, side=M["darkwood"], cap=M["darkwood"])
        b.blob((q.x, q.y, z + 0.78), (0.09, 0.09, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=150 + k)
        tops.append(Vector((q.x, q.y, z + 0.68)))
    b.cylinder(tops[0], tops[1], 0.045, segs=6, side=M["planks"], cap=M["darkwood"])
    snow_on_log(b, tops[0], tops[1], 0.055, 152)
    posts = [w0.lerp(w1, t) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    for k, q in enumerate(posts):
        b.cylinder((q.x, q.y, 1.0), (q.x, q.y, 1.86), 0.06, segs=7, side=M["darkwood"], cap=M["darkwood"])
        b.blob((q.x, q.y, 1.89), (0.08, 0.08, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=160 + k)
    for k, (a, c) in enumerate(zip(posts[:-1], posts[1:])):
        b.cylinder((a.x, a.y, 1.76), (c.x, c.y, 1.76), 0.05, segs=6, side=M["planks"], cap=M["darkwood"])
        snow_on_log(b, (a.x, a.y, 1.76), (c.x, c.y, 1.76), 0.06, 170 + k)
    return b.finish("VillageShore", "Village")


def build_village():
    smoke = []
    for i, h in enumerate(HOUSES):
        x, y, z, rz = h["x"], h["y"], h["z"], h["rot"]
        chim = h.get("chimney", (0.0, 0.0))
        ob, glows, lamps, top = build_house(
            h["name"], h["W"], h["D"], h["wall_h"], h["pitch"], h.get("dragon", False), h.get("grand", False),
            chim, h.get("windows", ()), h.get("door", True), seed=i * 17, side_windows=h.get("side_windows"),
            lanterns=h.get("lanterns", ()), porch=h.get("porch", False), barge=h.get("barge", "darkwood"))
        ob.location = (x, y, z)
        ob.rotation_euler = (0, 0, rz)
        # the object's own matrix_world is not up to date until Blender next updates the scene
        mw = Matrix.Translation((x, y, z)) @ Matrix.Rotation(rz, 4, "Z")
        LAYOUT["instances"].append(dict(proto=ob.name, pos=[x, y, z], rot_z=rz, scale=1.0, unique=True))
        for j, lp in enumerate(glows):
            point_light("HouseLight_%d_%d" % (i, j), mw @ lp, 110.0, (1.0, 0.36, 0.06), 0.3, mirrored=False)
        for j, lp in enumerate(lamps):
            point_light("HouseLamp_%d_%d" % (i, j), mw @ (lp + Vector((0, -0.2, -0.2))), 1500.0, HOUSE_LAMP_COLOR, 0.08, mirrored=False)
        if top is not None and h.get("smoke", True):
            smoke.append(mw @ top)
    return smoke


# chimney smoke, fitted to the reference: for each house, how high its plume climbs before it has thinned away
# (metres above the chimney), how thick it is, and how far it leans to the left (radians). The pool house's
# plume is the short, faint one
SMOKE = {"Hall": (5.2, 0.5, -0.07), "LongHouse": (5.4, 0.85, -0.03), "PoolHouse": (3.8, 0.42, -0.14)}


def smoke_material():
    """The shared "SmokeVolume" shader. In a plume's own coordinates (z up from the chimney top) the smoke
    follows a centre line that wanders the more the higher it rises. Its radius grows with height, noise
    swells it into puffs and draws it out into strands, and it leaves the chimney thin, thickens and then
    thins away towards its top. Each plume's custom properties smoke_top and smoke_strength say how high it
    climbs and how thick it is."""
    m = bpy.data.materials.new("SmokeVolume")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])

    def node(kind, op, *args):
        n = nt.nodes.new(kind)
        n.operation = op
        for k, a in enumerate(args):
            if isinstance(a, bpy.types.NodeSocket):
                nt.links.new(a, n.inputs[k])
            else:
                n.inputs[k].default_value = a
        return n

    def fmath(op, *args):
        return node("ShaderNodeMath", op, *args).outputs[0]

    def vmath(op, *args):
        return node("ShaderNodeVectorMath", op, *args).outputs[0]

    def remap(value, a, b, c, d, smooth=True):
        n = nt.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        nt.links.new(value, n.inputs["Value"])
        for name, v in zip(("From Min", "From Max", "To Min", "To Max"), (a, b, c, d)):
            n.inputs[name].default_value = v
        return n.outputs["Result"]

    def plume_setting(name):
        n = nt.nodes.new("ShaderNodeAttribute")
        n.attribute_type = "OBJECT"
        n.attribute_name = name
        return n.outputs["Fac"]

    def noise(vector, scale, detail, roughness):
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 1.0
        tex.inputs["Detail"].default_value = detail
        tex.inputs["Roughness"].default_value = roughness
        nt.links.new(vmath("MULTIPLY", vector, scale), tex.inputs["Vector"])
        return tex.outputs["Fac"]

    pos = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs["Vector"])
    z = sep.outputs["Z"]
    z3 = nt.nodes.new("ShaderNodeCombineXYZ")
    for k in range(3):
        nt.links.new(z, z3.inputs[k])
    z3 = z3.outputs["Vector"]
    # the centre line: a slow swing and a quicker wobble on each axis, both swinging wider as the smoke rises,
    # so the plume leaves the chimney straight and curls higher up
    slow = vmath("MULTIPLY", vmath("SINE", vmath("MULTIPLY_ADD", z3, (1.4, 1.1, 0.0), (0.7, 1.9, 0.0))), (0.07, 0.05, 0.0))
    quick = vmath("MULTIPLY", vmath("SINE", vmath("MULTIPLY_ADD", z3, (3.3, 2.9, 0.0), (2.1, 0.4, 0.0))),
                  (0.025, 0.02, 0.0))
    centre = vmath("MULTIPLY", vmath("ADD", slow, quick), z3)
    across = vmath("MULTIPLY", vmath("SUBTRACT", pos, centre), (1.0, 1.0, 0.0))
    dist = node("ShaderNodeVectorMath", "LENGTH", across).outputs["Value"]
    radius = fmath("MULTIPLY_ADD", z, 0.16, 0.3)
    # Two noises, taken from a different place for each plume so that no two billow alike. The coarse one
    # swells the plume out into puffs and pinches it in between them, the more the higher the smoke has
    # risen. The fine one is finer across the plume than along it: it draws the smoke out into strands, and
    # none of its lulls is wide enough to cut through the whole plume
    at = vmath("ADD", pos, nt.nodes.new("ShaderNodeObjectInfo").outputs["Location"])
    puffs = noise(at, (1.3, 1.3, 1.3), 2.0, 0.5)
    strands = noise(at, (2.2, 2.2, 1.4), 3.0, 0.55)
    swell = fmath("MULTIPLY", fmath("MULTIPLY_ADD", puffs, -2.8, 1.4), remap(z, 0.0, 2.0, 0.35, 1.0))
    edge = fmath("ADD", fmath("DIVIDE", dist, radius), swell)
    density = remap(edge, 0.0, 1.0, 1.0, 0.0)
    for factor in (remap(strands, 0.38, 0.64, 0.4, 1.0, smooth=False),
                   remap(z, -0.15, 1.5, 0.0, 1.0, smooth=False),      # it leaves the chimney thin and thickens
                   remap(fmath("DIVIDE", z, plume_setting("smoke_top")), 0.4, 1.0, 1.0, 0.0),  # it fades at the top
                   fmath("POWER", fmath("DIVIDE", 0.3, radius), 1.5),  # and thins as it spreads
                   plume_setting("smoke_strength")):
        density = fmath("MULTIPLY", density, factor)
    density = fmath("MULTIPLY", density, 6.0)
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.85, 0.86, 0.9, 1)
    # The reference's smoke is brighter than the dusk ambient can light it, so the smoke glows, as much as it
    # is thick: that glow, scattered inside the plume, gives most of its light. The grade turns this pinkish
    # grey into the reference's pale blue-grey
    vol.inputs["Emission Color"].default_value = (1.0, 0.72, 0.85, 1)
    nt.links.new(density, vol.inputs["Density"])
    nt.links.new(fmath("MULTIPLY", density, 1.04), vol.inputs["Emission Strength"])
    nt.links.new(vol.outputs["Volume"], nt.nodes["Material Output"].inputs["Volume"])
    return m


def build_smoke(points):
    """Chimney smoke: a plume over each chimney that wavers as it rises, gathers into soft puffs and fades
    away at its top. The meshes only bound the volumes; smoke_material() gives the plumes their shape."""
    m = smoke_material()
    for i, p in enumerate(points):
        # the house whose chimney this is (the hall's wing stands nearer to the hall's chimney, but has none)
        house = min((h for h in HOUSES if h.get("chimney", (0.0, 0.0)) and h.get("smoke", True)),
                    key=lambda h: (h["x"] - p.x) ** 2 + (h["y"] - p.y) ** 2)["name"]
        top, strength, lean = SMOKE.get(house, (4.5, 0.85, -0.05))
        me = bpy.data.meshes.new("Smoke_%d" % i)
        bm = bmesh.new()
        # wide enough for the plume's wandering and its widest puffs
        bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=1.0, radius2=2.3, depth=top + 0.4)
        bmesh.ops.translate(bm, vec=(0, 0, top / 2), verts=bm.verts)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new("Smoke_%d" % i, me)
        ob.location = p
        # each plume is turned about its own axis by a seeded amount, so that no two waver alike, and leans a
        # little to the left at its top, as all of them do in the reference
        spin = random.Random("Smoke " + house).uniform(0, 2 * math.pi)
        ob.rotation_euler = (Matrix.Rotation(lean, 3, "Y") @ Matrix.Rotation(spin, 3, "Z")).to_euler()
        ob["smoke_top"] = top
        ob["smoke_strength"] = strength
        coll("Atmosphere").objects.link(ob)
        ob.data.materials.append(m)
        LAYOUT["smoke"].append(list(p))


# the mist hugs the far shore of the pool; export_unity.py passes these on to Unity
MIST_CENTER = (-21, 47, 0.9)
MIST_SIZE = (58, 22, 2.2)
MIST_DENSITY = 0.2
HAZE_DENSITY = 0.005        # the distance haze over the pool, the left of the hero shot; Unity's fog takes this
# The reference keeps its haze over the pool, and the forest behind the village dark and clear. Across the hero
# shot the haze thins: (where it starts to thin, where it is thinnest, the part of HAZE_DENSITY left there)
HAZE_THINS = (0.40, 0.53, 0.27)
# thinner mist nearer by, over the pool below the village
POOL_MIST_CENTER = (-7, 27, 0.6)
POOL_MIST_SIZE = (26, 24, 1.6)
POOL_MIST_DENSITY = 0.05


def build_mist():
    """Low mist over the water plus a faint distance haze."""
    def vol_box(name, center, size, density, color, falloff_h, thin=None):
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
        dens = mul2.outputs[0]
        if thin:
            # thin = (from, to, rest): the density falls across the hero shot, so each point of the volume works
            # out where in the picture it shows: the tangent of its angle right of the view axis
            eye, fwd = frame_ray(0.5, 0.5)
            right = (frame_ray(1.0, 0.5)[1] - frame_ray(0.0, 0.5)[1]).normalized()
            geo = nt.nodes.new("ShaderNodeNewGeometry")
            rel = nt.nodes.new("ShaderNodeVectorMath")
            rel.operation = "SUBTRACT"
            rel.inputs[1].default_value = eye
            nt.links.new(geo.outputs["Position"], rel.inputs[0])
            ratio = nt.nodes.new("ShaderNodeMath")
            ratio.operation = "DIVIDE"
            for k, axis in enumerate((right, fwd)):
                dot = nt.nodes.new("ShaderNodeVectorMath")
                dot.operation = "DOT_PRODUCT"
                dot.inputs[1].default_value = axis
                nt.links.new(rel.outputs["Vector"], dot.inputs[0])
                nt.links.new(dot.outputs["Value"], ratio.inputs[k])
            ramp = nt.nodes.new("ShaderNodeMapRange")
            ramp.interpolation_type = "SMOOTHSTEP"
            ramp.inputs["From Min"].default_value = (thin[0] - 0.5) * CAM_SENSOR / CAM_LENS
            ramp.inputs["From Max"].default_value = (thin[1] - 0.5) * CAM_SENSOR / CAM_LENS
            ramp.inputs["To Min"].default_value = 1.0
            ramp.inputs["To Max"].default_value = thin[2]
            nt.links.new(ratio.outputs["Value"], ramp.inputs["Value"])
            mul3 = nt.nodes.new("ShaderNodeMath")
            mul3.operation = "MULTIPLY"
            nt.links.new(dens, mul3.inputs[0])
            nt.links.new(ramp.outputs["Result"], mul3.inputs[1])
            dens = mul3.outputs[0]
        nt.links.new(dens, vol.inputs["Density"])
        nt.links.new(vol.outputs["Volume"], nt.nodes["Material Output"].inputs["Volume"])
        ob.data.materials.append(m)
        return ob

    vol_box("RiverMist", MIST_CENTER, MIST_SIZE, MIST_DENSITY, (0.6, 0.78, 1.0), 1.0)
    vol_box("PoolMist", POOL_MIST_CENTER, POOL_MIST_SIZE, POOL_MIST_DENSITY, (0.6, 0.78, 1.0), 1.0)
    # blue, with a little green: the reference's mist and the darks behind it have the least red
    vol_box("DistanceHaze", (0, 120, 25), (400, 220, 60), HAZE_DENSITY, (0.48, 0.66, 0.82), 1.0, thin=HAZE_THINS)


def build_snowfall(cam_loc, count=22000):
    b = Builder()
    mi = b.mi(M["snowflake"])
    rng = random.Random(5)
    for i in range(count):
        d = rng.uniform(1.5, 30)
        x = rng.uniform(-0.75, 0.75) * d
        z = rng.uniform(-0.4, 0.55) * d
        p = Vector(cam_loc) + Vector((x, d, z))
        s = rng.uniform(0.0011, 0.0024) * (1 + d * 0.07)
        vs = [b.bm.verts.new(p + Vector(q) * s) for q in ((-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1))]
        f = b.bm.faces.new(vs)
        f.material_index = mi
    return b.finish("Snowfall", "Atmosphere", smooth=False)


# ============================================================== world, camera, render
STONE_AT = (-2.6, 3.95)
CAM_XY = (0.7, -4.3)
CAM_H = 2.5
CAM_PITCH_DOWN = 9.6
CAM_YAW_RIGHT = 6.0


CAM_LENS = 24.0
CAM_SENSOR = 36.0
_EYE = []


def cam_place(angle_right_deg, dist):
    """World XY of a point seen angle_right_deg to the right of the view axis at a horizontal distance."""
    a = math.radians(CAM_YAW_RIGHT + angle_right_deg)
    return CAM_XY[0] + math.sin(a) * dist, CAM_XY[1] + math.cos(a) * dist


def frame_ray(fx, fy):
    """The hero camera's position and the direction it looks in at a place in its picture. fx runs from 0
    at the left edge to 1 at the right, fy from 0 at the top to 1 at the bottom."""
    if not _EYE:
        _EYE.append(Vector((CAM_XY[0], CAM_XY[1], ground_height(*CAM_XY) + CAM_H)))
    yaw = math.radians(CAM_YAW_RIGHT)
    pitch = math.radians(CAM_PITCH_DOWN)
    fwd = Vector((math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)))
    right = Vector((math.cos(yaw), -math.sin(yaw), 0.0))
    up = right.cross(fwd)
    d = fwd + right * ((fx - 0.5) * CAM_SENSOR / CAM_LENS) + up * ((0.5 - fy) * CAM_SENSOR * 9 / 16 / CAM_LENS)
    return _EYE[0], d.normalized()


def to_frame(p):
    """Where a world point shows in the hero camera's picture: (fx, fy, metres along the view)."""
    eye, _ = frame_ray(0.5, 0.5)
    yaw = math.radians(CAM_YAW_RIGHT)
    pitch = math.radians(CAM_PITCH_DOWN)
    fwd = Vector((math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)))
    right = Vector((math.cos(yaw), -math.sin(yaw), 0.0))
    up = right.cross(fwd)
    d = Vector(p) - eye
    z = d.dot(fwd)
    if z <= 1e-6:
        return 0.5, 0.5, z
    return (0.5 + d.dot(right) / z * CAM_LENS / CAM_SENSOR, 0.5 - d.dot(up) / z * CAM_LENS / (CAM_SENSOR * 9 / 16), z)


def frame_point(fx, fy, z):
    """The world point at height z that the hero camera sees at (fx, fy) of its picture. This puts things
    where the reference shot shows them."""
    eye, d = frame_ray(fx, fy)
    return eye + d * ((z - eye.z) / d.z)


def frame_point_at(fx, fy, dist):
    """The world point seen at (fx, fy) of the picture at a horizontal distance from the camera."""
    eye, d = frame_ray(fx, fy)
    return eye + d * (dist / d.xy.length)


# a violet dusk fill: everything the lamps do not reach is lit by this
AMBIENT = (0.78, 0.67, 0.96)
AMBIENT_STRENGTH = 0.84
WATER_SKY = 0.3       # how much of the sky's brightness the water mirrors


def setup_bloom():
    """Soft bloom around the lantern, the windows and the moon (the Unity camera does the same in OrtheaPostFX)."""
    ng = bpy.data.node_groups.new("Bloom", "CompositorNodeTree")
    SCENE.compositing_node_group = ng
    SCENE.render.compositor_device = "CPU"
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = ng.nodes.new("CompositorNodeRLayers")
    glare = ng.nodes.new("CompositorNodeGlare")
    glare.inputs["Type"].default_value = "Bloom"
    glare.inputs["Threshold"].default_value = BLOOM_THRESHOLD
    glare.inputs["Strength"].default_value = BLOOM_STRENGTH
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
    bg.inputs["Strength"].default_value = SKY_STRENGTH
    # the camera sees the painted sky; everything else is lit by a cold blue dusk ambient
    amb = nt.nodes.new("ShaderNodeBackground")
    amb.inputs["Color"].default_value = (*AMBIENT, 1)
    amb.inputs["Strength"].default_value = AMBIENT_STRENGTH
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    # camera rays see the painted sky, and so do mirror-like reflections (the river), only dimmer: the
    # reference's water is darker than its sky
    both = nt.nodes.new("ShaderNodeMath")
    both.operation = "MAXIMUM"
    nt.links.new(lp.outputs["Is Camera Ray"], both.inputs[0])
    nt.links.new(lp.outputs["Is Glossy Ray"], both.inputs[1])
    nt.links.new(both.outputs["Value"], mix.inputs["Fac"])
    dim = nt.nodes.new("ShaderNodeMath")
    dim.operation = "MULTIPLY_ADD"       # glossy * (WATER_SKY - 1) + 1, times the sky's strength
    dim.inputs[1].default_value = WATER_SKY - 1.0
    dim.inputs[2].default_value = 1.0
    nt.links.new(lp.outputs["Is Glossy Ray"], dim.inputs[0])
    strength = nt.nodes.new("ShaderNodeMath")
    strength.operation = "MULTIPLY"
    strength.inputs[1].default_value = SKY_STRENGTH
    nt.links.new(dim.outputs[0], strength.inputs[0])
    nt.links.new(strength.outputs[0], bg.inputs["Strength"])
    nt.links.new(amb.outputs["Background"], mix.inputs[1])
    nt.links.new(bg.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], nt.nodes["World Output"].inputs["Surface"])


LANTERN_COLOR = (1.0, 0.27, 0.015)
LANTERN_POOL = (-1.05, 2.1, 0.4)        # the middle of the lantern's pool of light on the snow


def limit_range(ob, r0, r1, near=None):
    """Fades a lamp out between r0 and r1 metres, the way a game light has a range. near=(n0, n1) also
    fades the lamp in between n0 and n1 metres, so that nothing close to it burns out. The fades are stored
    on the object, and export_unity.py shapes the Unity light after them."""
    ld = ob.data
    ld.use_nodes = True
    nt = ld.node_tree
    em = [n for n in nt.nodes if n.type == "EMISSION"][0]
    lp = nt.nodes.new("ShaderNodeLightPath")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHSTEP"
    mr.inputs["From Min"].default_value = r0
    mr.inputs["From Max"].default_value = r1
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    # a ray from the camera would be the lamp seen directly, which keeps its full strength
    mx = nt.nodes.new("ShaderNodeMath")
    mx.operation = "MAXIMUM"
    nt.links.new(lp.outputs["Ray Length"], mr.inputs["Value"])
    fade = mr.outputs["Result"]
    if near:
        nr = nt.nodes.new("ShaderNodeMapRange")
        nr.interpolation_type = "SMOOTHSTEP"
        nr.inputs["From Min"].default_value = near[0]
        nr.inputs["From Max"].default_value = near[1]
        nt.links.new(lp.outputs["Ray Length"], nr.inputs["Value"])
        both = nt.nodes.new("ShaderNodeMath")
        both.operation = "MULTIPLY"
        nt.links.new(fade, both.inputs[0])
        nt.links.new(nr.outputs["Result"], both.inputs[1])
        fade = both.outputs[0]
    nt.links.new(fade, mx.inputs[0])
    nt.links.new(lp.outputs["Is Camera Ray"], mx.inputs[1])
    nt.links.new(mx.outputs[0], em.inputs["Strength"])
    ob["fade"] = [r0, r1, near[0] if near else 0.0, near[1] if near else 0.0]


def setup_lights(lantern_light):
    # moonlight: cool and very soft, from the bright part of the sky ahead of the hero camera and to its left.
    # Most of the light is the sky's own (the ambient fill); this only gives the snow its relief
    sd = bpy.data.lights.new("Moonlight", "SUN")
    sd.energy = 0.62
    sd.color = (0.5, 0.6, 1.0)
    sd.angle = math.radians(20)
    so = bpy.data.objects.new("Moonlight", sd)
    # it rakes towards the camera, so the walls that face the ford are left to the lamps
    so.rotation_euler = (math.radians(-52), 0, math.radians(30))
    coll("Lights").objects.link(so)
    LAYOUT["lights"].append(dict(name="Moonlight", kind="sun", energy=sd.energy, color=list(sd.color),
                                 rot=list(so.rotation_euler)))
    so.visible_glossy = False  # no hard sun glints in the river
    # the lantern: a small glow that lights the carved face of the stone, a deep orange pool on the snow in
    # front of it that reaches the wanderer's feet and no further, and a soft spill towards the water. The
    # bank behind the stone and the bottom left corner are left to the dusk, as in the reference
    lamp = point_light("LanternLight", lantern_light, 1200.0, LANTERN_COLOR, 0.08)
    lamp.visible_camera = False     # the camera sees the flame and the glowing glass, not a ball of light
    limit_range(lamp, 0.85, 1.8)
    src = Vector(lantern_light)

    def spot(name, target, energy, color, size, r0, r1, near=None):
        ld = bpy.data.lights.new(name, "SPOT")
        ld.energy = energy
        ld.color = color
        ld.spot_size = size
        ld.spot_blend = 1.0
        ld.shadow_soft_size = 0.08
        ob = bpy.data.objects.new(name, ld)
        ob.location = src
        ob.rotation_euler = (Vector(target) - src).to_track_quat("-Z", "Y").to_euler()
        coll("Lights").objects.link(ob)
        limit_range(ob, r0, r1, near)
        LAYOUT["lights"].append(dict(name=name, kind="spot", energy=energy, color=list(color), pos=list(src),
                                     dir=list((Vector(target) - src).normalized()), angle=math.degrees(size)))
        ob.visible_camera = False
        ob["with"] = "LanternLight"     # in Unity it flickers with the lantern
        return ob

    # the pool: thrown forward and down onto the trodden snow in front of the stone
    spot("LanternPool", LANTERN_POOL, 2700.0, LANTERN_COLOR, 1.1, 2.8, 3.4, near=(1.2, 2.4))
    spot("LanternSpill", (2.0, 2.2, 0.3), 350.0, (1.0, 0.30, 0.02), 1.4, 4.5, 9.0)
    # beyond the pool the lantern still carries: a faint light, pinker than the pool's (on the blue snow it
    # raises red most, then blue), that starts where the pool ends and fades out over the trodden snow right
    # of the wanderer, short of the rocks and of the frame's bottom edge. The wanderer throws a shadow across
    # it towards the hero camera
    spot("LanternReach", (0.5, 1.4, 0.3), 4200.0, (1.0, 0.31, 0.27), 1.0, 3.3, 4.8, near=(2.9, 3.3))


def setup_camera():
    cd = bpy.data.cameras.new("PlayerCam")
    cd.lens = CAM_LENS
    cd.sensor_width = CAM_SENSOR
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
    if ARGS.border:
        # a quick look at one part of the picture: it keeps its size, and the rest stays empty
        x0, y0, x1, y1 = (float(v) for v in ARGS.border.split(","))
        r.use_border = True
        r.use_crop_to_border = False
        r.border_min_x, r.border_max_x = x0, x1
        r.border_min_y, r.border_max_y = 1.0 - y1, 1.0 - y0
    SCENE.view_settings.view_transform = "Standard"
    SCENE.view_settings.look = "None"
    SCENE.view_settings.exposure = EXPOSURE
    SCENE.view_settings.use_curve_mapping = True
    SCENE.view_settings.curve_mapping.white_level = WHITE_LEVEL
    setup_bloom()


# ============================================================== main
def main():
    build_materials()
    setup_world()
    build_terrain()
    build_water()
    build_rapids()
    stone = build_runestone()
    sx, sy = STONE_AT                       # where the reference shot shows its foot
    stone.location = (sx, sy, ground_height(sx, sy) - stone_mound(sx, sy))
    # its front faces the hero camera
    stone.rotation_euler = (0, 0, math.atan2(-(sx - CAM_XY[0]), sy - CAM_XY[1]))
    # the arm comes out of the top coil of the carving and reaches forward, so the lantern lights the carved face
    lantern, lpos = build_lantern((0.29, -0.215, 2.38), (0.71, -0.47, 2.38))
    lantern.parent = stone
    lantern_world = stone.matrix_world @ lpos
    bpy.context.view_layer.update()
    lantern_world = stone.matrix_world @ lpos
    # the woodpile fills the bottom left corner of the hero shot. Its cut ends face the camera, and the stack
    # runs from beyond the left edge of the picture away to the right, ending below the stone
    far_end = Vector((-1.828, 1.798))
    along = Vector((0.556, 0.831))
    cols, r = 18, 0.065
    near_end = far_end - along * (cols * 2 * r)
    wp = build_woodpile((0, 0, 0), rows=8, cols=cols, r=r)
    wp.location = (near_end.x, near_end.y, ground_height(-2.3, 1.0) - 0.03)
    wp.rotation_euler = (0, 0, math.atan2(along.y, along.x))
    # the rail fence behind it comes in from the left and ends behind the stone
    fence = [Vector((-4.67, 4.33)) + Vector((0.7226, 0.6912)) * s for s in (-3.5, -1.7, 0.1, 1.9)]
    # four thick rails of grey, weathered wood, each with its ridge of snow
    build_fence([(p.x, p.y, ground_height(p.x, p.y)) for p in fence], height=1.0, seed=1, rails=(0.12, 0.38, 0.64, 0.9),
                post=1.25, snow=(0.07, 0.03), thick=0.075, wood="oldlog")
    # a causeway of low slabs stepping out from the bank to the wrecked bridge, where the reference shows them:
    # (frame x, frame y of the middle of the top, top height, width, depth)
    stones = []
    for i, (fx, fy, top, wx, wy) in enumerate(((0.467, 0.640, 0.24, 1.15, 0.75), (0.503, 0.611, 0.27, 1.25, 0.8),
                                               (0.533, 0.584, 0.3, 1.15, 0.8), (0.561, 0.565, 0.3, 1.2, 0.85),
                                               (0.592, 0.544, 0.36, 1.3, 0.9), (0.609, 0.527, 0.3, 1.0, 0.8))):
        q = frame_point(fx, fy, top)
        stones.append((q.x, q.y, top, wx, wy, math.radians(-12 + 9 * math.sin(i * 2.3))))
    build_stepping_stones(stones)
    build_bridge()
    # the water's edge of the near bank where the ice stands: (place across the picture, down the picture)
    edge = ((0.42, 0.615), (0.455, 0.635), (0.47, 0.655), (0.50, 0.68), (0.55, 0.715), (0.60, 0.745), (0.65, 0.765),
            (0.70, 0.80), (0.75, 0.845), (0.80, 0.89), (0.85, 0.925), (0.90, 0.95), (0.95, 0.975), (1.0, 1.0), (1.1, 1.05))

    def ice_shore(fx):
        for (x0, y0), (x1, y1) in zip(edge[:-1], edge[1:]):
            if fx <= x1:
                return frame_point(fx, y0 + (y1 - y0) * (fx - x0) / (x1 - x0) + 0.012, 0.2)
        return frame_point(fx, edge[-1][1] + 0.012, 0.2)

    build_ice(ice_shore)
    rocks = []
    for x, y, sz in ((4.9, -2.3, 0.55), (6.3, -6.6, 0.7), (9.2, -12.3, 0.6)):       # down the bank, behind the camera
        rocks.append((x, y, 0.15, sz))
    # a dark boulder in the current below the stepping stones
    q = frame_point(0.607, 0.612, -0.05)
    rocks.append((q.x, q.y, 0.0, 0.42))
    # two big boulders on the near bank, by the ice (bottom right of the shot), and small stones by the stone
    # low rocks on the near bank, by the ice (bottom right of the shot), and small stones by the stone
    for x, y, sz in ((2.44, -0.08, 0.34), (2.03, 0.95, 0.25), (1.81, -0.14, 0.19), (1.93, -0.3, 0.09), (2.2, 0.55, 0.07),
                     (3.6, -0.56, 0.2), (-2.11, 3.17, 0.2), (-1.44, 3.23, 0.17), (-1.81, 2.91, 0.12)):
        rocks.append((x, y, ground_height(x, y) + sz * (0.05 if sz >= 0.25 else -0.25), sz))
    build_rocks(rocks)
    build_snow_mound()
    build_shrubs()
    build_clods()
    px, py = 0.03, 0.62                     # where the reference shot shows the wanderer's feet
    build_character((px, py, ground_height(px, py) - 0.02), math.radians(14))
    LAYOUT["player"] = dict(pos=[px, py, ground_height(px, py)], yaw=math.radians(14))
    build_village_shore()
    smoke = build_village()
    build_smoke(smoke)
    protos = [build_spruce("Spruce_A", 18, seed=1), build_spruce("Spruce_B", 18, seed=2),
              build_spruce("Spruce_C", 18, seed=3, lod=0.8), build_spruce("Spruce_Tall", 18, seed=4, narrow=0.34, start=3.0),
              build_spruce("Spruce_Near", 18, seed=5, lod=1.3, narrow=0.8, start=1.5, skirt=2.6, needles="needlesnear",
                           trunk=0.6),
              # a tall forest spruce: a slim trunk that is bare for the first few metres, and short boughs
              build_spruce("Spruce_Slim", 18, seed=6, lod=1.2, narrow=0.5, start=1.9, skirt=2.5, needles="needlesnear",
                           trunk=0.32),
              # the forest beyond the water, some trees laden with snow and some nearly bare of it, as in the reference
              build_far_spruce("Spruce_Far_A", 18, seed=11), build_far_spruce("Spruce_Far_B", 18, seed=12, snow=0.4),
              build_far_spruce("Spruce_Far_C", 18, seed=13, boughs=14, snow=0.9)]
    for i, p in enumerate(protos):
        p.location = (0, -500 - i * 20, 0)  # prototypes parked out of view
    place_forest(protos)
    build_mountains()
    build_moon()
    build_mist()
    build_forest_shade()
    build_reflections()
    setup_lights(lantern_world)
    # the lantern's glow on the wanderer's left shoulder and the fur there. The lantern itself stands beyond the
    # figure and would only light the side the hero camera cannot see, so this light stands in for it: it comes
    # from the left and a little above, and lights nothing but the wanderer. Its cone is narrow and takes in the
    # head and the fur on the left shoulder: the reference keeps the cloak below them nearly black
    rim = bpy.data.lights.new("WandererRim", "SPOT")
    rim.energy = 2200.0
    rim.color = (1.0, 0.56, 0.32)
    rim.spot_size = 0.42
    rim.spot_blend = 0.6
    rim.shadow_soft_size = 0.25
    rim_ob = bpy.data.objects.new("WandererRim", rim)
    # it stands on the figure's left, level with its head, so it lights the left side of the head and of the fur
    # and leaves the back the hero camera sees (the hood, the nape) in the dusk light
    turn = Matrix.Rotation(math.radians(14), 3, "Z")
    feet = Vector((px, py, ground_height(px, py) - 0.02))
    rim_ob.location = feet + turn @ Vector((-2.0, 0.1, 1.8))
    shoulder = feet + turn @ Vector((-0.1, -0.03, 1.66))
    rim_ob.rotation_euler = (shoulder - rim_ob.location).to_track_quat("-Z", "Y").to_euler()
    rim_ob.visible_camera = False
    rim_ob["with"] = "LanternLight"
    coll("Lights").objects.link(rim_ob)
    only = bpy.data.collections.new("WandererOnly")
    only.objects.link(bpy.data.objects["Wanderer"])
    rim_ob.light_linking.receiver_collection = only
    # the lantern hangs close to the stone's face and high up, so its own light only grazes the carving below
    # it. This lamp stands in for the glow the reference shows all the way down the carved band: it rakes the
    # face from the lantern's side, and lights nothing but the stone
    glow = bpy.data.lights.new("StoneGlow", "SPOT")
    glow.energy = 1600.0
    glow.color = (1.0, 0.32, 0.07)
    glow.spot_size = 1.5
    glow.spot_blend = 1.0
    glow.shadow_soft_size = 0.15
    glow_ob = bpy.data.objects.new("StoneGlow", glow)
    glow_ob.location = stone.matrix_world @ Vector((1.25, -0.75, 1.0))
    glow_ob.rotation_euler = (stone.matrix_world @ Vector((0.2, -0.2, 0.9)) - glow_ob.location).to_track_quat("-Z", "Y").to_euler()
    glow_ob.visible_camera = False
    glow_ob["with"] = "LanternLight"
    coll("Lights").objects.link(glow_ob)
    stone_only = bpy.data.collections.new("StoneOnly")
    stone_only.objects.link(stone)
    glow_ob.light_linking.receiver_collection = stone_only
    excl = bpy.data.collections.new("LanternExcludes")
    excl.objects.link(bpy.data.objects["Wanderer"])
    for item in excl.collection_objects:
        item.light_linking.link_state = "EXCLUDE"
    # the lantern's own iron and glass are not lit by the lamp inside it: at a hand's breadth that light would
    # burn them out to a white ball. They show by the flame and the glow of the glass alone
    unlit = bpy.data.collections.new("LanternUnlit")
    unlit.objects.link(bpy.data.objects["Lantern"])
    for item in unlit.collection_objects:
        item.light_linking.link_state = "EXCLUDE"
    for name in ("LanternLight", "LanternPool", "LanternSpill"):
        bpy.data.objects[name].light_linking.blocker_collection = excl
        bpy.data.objects[name].light_linking.receiver_collection = unlit
    # the lantern's reach leaves the lantern unlit as well, but the wanderer does cast a shadow in it
    bpy.data.objects["LanternReach"].light_linking.receiver_collection = unlit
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
