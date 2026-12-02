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
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tilevariants  # noqa: E402
import views_common  # noqa: E402
import mountain_ring  # noqa: E402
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
ap.add_argument("--view", default=None,
                help="the named camera of views.json to render from (by default its regression view, the old hero shot)")
ap.add_argument("--views", default=None,
                help="several named cameras, a,b,c: the scene is built once and rendered from each, and --render is "
                     "then a file name holding {name}")
ap.add_argument("--fit-report", default=None,
                help="write the ground-fit report (what floats above the ground or sinks into it) as JSON here")
ap.add_argument("--strict", action="store_true", help="exit with an error if the ground-fit report finds a misfit")
ARGS = ap.parse_args(argv)
TEX = os.path.abspath(ARGS.textures)

# The named cameras (views.json, next to this script). The render camera takes its pose from one of them; the
# world never does (see the placement frame, PLACE_XY).
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "views.json")) as _fh:
    VIEWS = json.load(_fh)
VIEW_NAMES = ARGS.views.split(",") if ARGS.views else [ARGS.view or VIEWS["regression"]]
for _name in VIEW_NAMES:
    if _name not in VIEWS["views"]:
        ap.error("no view called %r in views.json (it has %s)" % (_name, ", ".join(sorted(VIEWS["views"]))))
if ARGS.views and ARGS.view:
    ap.error("give --view or --views, not both")
if ARGS.views and ARGS.render and "{name}" not in ARGS.render:
    ap.error("with --views, --render must hold {name}, which each view's name replaces")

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
    # the boot prints in the trodden snow, drawn finer than the terrain's grid (see print_maps): a light bump
    # that keeps their soft outlines clean between the grid's points, and snow packed by boots, darker than the
    # loose snow round it and bluer, as ice is. Boots also bring up earth into the snow of the path (see
    # path_earth), on the snow mound the snow runs thin over the dark rock and greys (see build_snow_mound), and
    # at the woodpile's near end the snow lies in its shadow (see woodpile_shade). The terrain's "prints",
    # "earth" and "shade" attributes and the mound's "thin" say where; they are 0 on every other mesh with this
    # material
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
    thin = nt.nodes.new("ShaderNodeAttribute")
    thin.attribute_name = "thin"
    shade = nt.nodes.new("ShaderNodeAttribute")
    shade.attribute_name = "shade"
    for fac, tint in ((packed.outputs[0], (0.36, 0.48, 0.68)), (earth.outputs["Fac"], (0.22, 0.17, 0.13)),
                      (thin.outputs["Fac"], (0.5, 0.55, 0.62)), (shade.outputs["Fac"], (0.5, 0.5, 0.5))):
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        nt.links.new(fac, mix.inputs["Factor"])
        nt.links.new(bsdf.inputs["Base Color"].links[0].from_socket, mix.inputs[6])
        mix.inputs[7].default_value = (*tint, 1)
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.3     # the terrain's own dents carry most of the depth
    nt.links.new(prints.outputs["Fac"], bump.inputs["Strength"])
    nt.links.new(maps[0].outputs["Color"], bump.inputs["Height"])
    nt.links.new(bsdf.inputs["Normal"].links[0].from_socket, bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    # the snow on the stones and in the heaps along the village shore: as white as the snow round it (the lamps
    # warm it with their light, not with its colour)
    M["snowfar"] = material("SnowVillage", "astra_snow_albedo.png", "astra_snow_normal.png", tint=SNOW_WHITE,
                            rough=0.6, normal_strength=0.6, spec=0.35, tiles="snow")
    M["earth"] = material("FrozenEarth", "stone_albedo.png", "stone_normal.png", tint=(1.0, 0.82, 0.66), rough=0.95,
                          normal_strength=1.6, spec=0.2)
    # the trodden snow of the lanes and of the green (build_paths): texgen paints it from the terrain's snow, packed
    # darker and bluer, with boot prints, the runners of sledges and churned edges
    M["trod"] = material("TrodSnow", "trodsnow_albedo.png", "trodsnow_normal.png", tint=SNOW_WHITE, rough=0.55,
                         normal_strength=1.0, spec=0.35)
    M["trodpatch"] = material("TrodSnowPatch", "trodpatch_albedo.png", "trodpatch_normal.png", tint=SNOW_WHITE,
                              rough=0.55, normal_strength=1.0, spec=0.35)
    M["snowcap"] = material("SnowCap", "astra_snow_albedo.png", "astra_snow_normal.png", tint=SNOW_WHITE, rough=0.55,
                            normal_strength=0.4, spec=0.35, tiles="snow")
    M["logwall"] = material("TarredLog", "astra_log_albedo.png", "astra_log_normal.png", tint=(0.22, 0.14, 0.07), rough=0.8,
                            normal_strength=1.0, tiles="log")
    M["woodend"] = material("FirewoodEnd", "endgrain_albedo.png", None, tint=(0.72, 0.56, 0.4), rough=0.85, tiles="endgrain")
    M["logend"] = material("LogEnd", "endgrain_albedo.png", None, tint=lin("7a6a5c"), rough=0.85, tiles="endgrain")
    # roofs: thatch under one even layer of the painted roof snow, on the slopes, the ridge and the barge boards.
    # The bare straw of the edges and the eave is dark even where the lamps below light it
    M["roof"] = material("RoofSnow", "astra_roofsnow_albedo.png", "astra_roofsnow_normal.png", tint=(0.85, 0.96, 0.96), rough=0.6,
                         normal_strength=1.0, spec=0.35, tiles="roofsnow")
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
    # the rune stone has its own picture of the rock, with moss, lichen and rain streaks on it (texgen.runestone),
    # and a grey tint: the lantern's light makes its right part warm, and its shadow side stays a cool grey
    M["runestone"] = material("RuneStone", "runestone_albedo.png", "runestone_normal.png", tint=(0.42, 0.37, 0.33), rough=0.9,
                              normal_strength=1.8, spec=0.25)
    # the left part of its face, which turns away from the lantern, is grown with moss: the same picture of the
    # rock, darker and grey-green, and smoother, so that its bumps catch less of the lantern's light
    M["runestonemoss"] = material("RuneStoneMoss", "runestone_albedo.png", "runestone_normal.png", tint=(0.22, 0.29, 0.29),
                                  rough=0.95, normal_strength=1.0, spec=0.2)
    # the needles of the two spruces at the left edge of the hero shot, grey-blue under hoar frost (texgen.frostbranch)
    M["needlesfrost"] = material("SpruceNeedlesFrost", "spruce_frost.png", None, tint=(0.6, 0.6, 0.6), rough=0.8, alpha=True)
    # the bare rock of the mountains round the valley (build_mountains), where no snow lies: the granite paler than as
    # painted, frosted and dusted with snow, so that under the dusk sky it reads as rock and not as a hole in the snow
    M["cliff"] = material("CliffRock", "astra_granite_albedo.png", "astra_granite_normal.png", tint=(1.6, 1.55, 1.6),
                          rough=0.9, normal_strength=1.5, spec=0.3, tiles="granite")
    # the bare rock of the valley's own steep slopes and the gorge's bluffs, and the blocks it breaks into there
    # (build_crags): darker than the mountains' far rock, nearer the granite as painted, so that against the snow on
    # its ledges it reads as rock in steps and not as a flat grey plate
    M["crag"] = material("CragRock", "astra_granite_albedo.png", "astra_granite_normal.png", tint=(1.0, 0.96, 0.98),
                         rough=0.9, normal_strength=1.7, spec=0.3, tiles="granite", tile_seed=5)
    # the boulders and slabs by the ford: the granite as it was painted, which is dark enough under a dusk sky
    M["boulder"] = material("Boulder", "astra_granite_albedo.png", "astra_granite_normal.png", tint=(0.62, 0.58, 0.58), rough=0.9,
                            normal_strength=1.8, spec=0.25, tiles="granite")
    # the blocks of the ford's causeway: the same granite, a little paler and browner (texgen.fordstone), and the thin
    # frost on their tops (patches over a thin rime, texgen.stonefrost). Hoarfrost throws back the light of the whole
    # sky and stands out paler than the snow at dusk; like the ice, it has a glow of its own for that
    M["fordstone"] = material("FordGranite", "fordstone_albedo.png", "astra_granite_normal.png", rough=0.9,
                              normal_strength=1.6, spec=0.25)
    M["stonefrost"] = material("StoneFrost", "stone_frost.png", None, tint=(0.95, 0.96, 0.98), rough=0.6, spec=0.35,
                               alpha=True, emission=lin("dfe6f0"), emission_strength=0.4)
    # the old bridge's round logs: grey bark with frost along their tops (texgen.bridgelog lays it from a log's
    # top line down to its bottom line), and their sawn ends, paler than the old wood's elsewhere
    M["bridgelog"] = material("BridgeLog", "bridgelog_albedo.png", "astra_bark_normal.png", tint=(0.92, 0.9, 0.88),
                              rough=0.9, spec=0.3)
    M["bridgeend"] = material("BridgeLogEnd", "endgrain_albedo.png", None, tint=lin("f0e6d8"), rough=0.85, tiles="endgrain",
                              tile_seed=2)
    # the rocks half buried on the near bank by the ice are dark brown-grey, stained by the earth they lie in
    M["bankrock"] = material("BankRock", "astra_granite_albedo.png", "astra_granite_normal.png", tint=(0.72, 0.55, 0.4),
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
    # the wanderer's leg wraps: undyed wool, a greyish oatmeal, woven tighter than the cloak (texgen.wool's picture,
    # which is painted dark, lifted)
    M["wraps"] = material("LegWraps", "wool_albedo.png", "wool_normal.png", tint=(2.4, 2.55, 2.7), rough=0.95, spec=0.1,
                          normal_strength=1.3)
    # skin and hair are dark: the back of the head is in shadow, and only the lantern's side of it catches light
    M["skin"] = material("Skin", None, None, tint=lin("2e2019"), rough=0.6, spec=0.1)
    M["hair"] = material("Hair", "fur_albedo.png", None, tint=(0.07, 0.032, 0.012), rough=0.8, spec=0.05)
    M["iron"] = material("Iron", None, None, tint=lin("2a2a2c"), rough=0.45, metal=1.0)
    # the wanderer's old blade and fittings: worn dull, so they only take a grey-blue sheen from the sky
    M["steel"] = material("Steel", None, None, tint=(0.42, 0.4, 0.36), rough=0.35, metal=1.0)
    # splash ice: clear, with the lines of its facets inside it and frost only on its rim and tips; its uneven
    # surface breaks the sky it mirrors into glints. Ice gathers the light of the whole sky and stands out pale
    # against dark water at dusk; a little glow of its own stands in for that here
    M["ice"] = material("Ice", "ice_clear_albedo.png", "ice_normal.png", tint=(0.88, 0.92, 0.95), rough=0.06,
                        transmission=0.9, ior=1.31, normal_strength=1.0, emission=lin("c9dcec"), emission_strength=ICE_GLOW * 1.1)
    M["icefrost"] = material("IceFrost", "ice_albedo.png", "ice_normal.png", tint=(1.0, 1.0, 1.0), rough=0.4,
                             ior=1.31, normal_strength=1.2, emission=lin("d6e4f0"), emission_strength=ICE_GLOW * 2.2)
    M["iceshelf"] = material("IceShelf", "ice_albedo.png", "ice_normal.png", tint=(0.86, 0.92, 1.0), rough=0.35,
                             ior=1.31, normal_strength=0.8, emission=lin("c9dcec"), emission_strength=0.25)
    # the river below the ford is near-black water with a little teal in it, which shows the dusk only where its
    # choppy ripples catch it (texgen.water)
    M["water"] = material("RiverWater", None, "water_normal.png", tint=(0.005, 0.0085, 0.006), rough=0.04, spec=0.8,
                          normal_strength=0.85)
    # below the stepping stones the river runs fast and broken: there the water is rough and mirrors little,
    # while the pool above them stays a calm mirror for the village lights, its water a lighter teal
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
    ripples = next(n for n in nt.nodes if n.type == "NORMAL_MAP")
    for socket, calm, wild in ((bsdf.inputs["Roughness"], 0.04, 0.12), (bsdf.inputs["Specular IOR Level"], 0.8, 0.38),
                               (ripples.inputs["Strength"], 0.3, 0.85)):
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = calm
        mr.inputs["To Max"].default_value = wild
        nt.links.new(fast.outputs["Result"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], socket)
    # the water's colour, from the pool's teal to the river's near black (inputs 6 and 7 and output 2 are the
    # colour sockets of a mix node)
    tone = nt.nodes.new("ShaderNodeMix")
    tone.data_type = "RGBA"
    nt.links.new(fast.outputs["Result"], tone.inputs["Factor"])
    tone.inputs[6].default_value = (0.005, 0.034, 0.042, 1.0)
    tone.inputs[7].default_value = bsdf.inputs["Base Color"].default_value
    nt.links.new(tone.outputs[2], bsdf.inputs["Base Color"])
    # broken water: thin foam over the dark river, which lends it its teal
    M["foam"] = material("RapidsFoam", "rapids_foam.png", None, tint=(0.29, 0.42, 0.46), rough=0.5, alpha=True)
    # amber, not lemon: in Blender the glow is the picture times the tint, and Unity gets the same colour as emission
    M["window"] = material("WindowGlow", "window_albedo.png", None, tint=WINDOW_AMBER, rough=0.4,
                           emission=WINDOW_AMBER, emission_strength=6.5)
    # the glass of the village's lanterns shows its own glow and nothing else: a lamp a hand's breadth from clear
    # glass burns it out to a white blob, where the reference shows warm glass of the windows' amber
    M["houseglass"] = material("HouseLampGlass", None, None, tint=(0.0, 0.0, 0.0), rough=1.0, spec=0.0,
                               emission=(1.0, 0.42, 0.085), emission_strength=6.0)
    # the steps up to the hall: worn planks, paler than the tarred wood, so that the porch light shows on them
    M["stepwood"] = material("StepWood", "planks_albedo.png", "planks_normal.png", tint=(0.7, 0.5, 0.35), rough=0.85)
    # the dragon heads: weathered wood gone silver-grey, the palest wood on the hall, so that they stand out
    # against the dark forest behind them as in the reference
    M["carving"] = material("CarvedWood", "astra_log_albedo.png", "astra_log_normal.png", tint=(0.95, 0.97, 1.0),
                            rough=0.85, tiles="log")
    # the lantern: a yellow flame seen through amber glass, which glows a dim deep orange round it, so the
    # glass reads orange with a hot core and not as a white light
    M["flame"] = material("LanternFlame", None, None, tint=lin("ffcc77"), emission=(1.0, 0.5, 0.18),
                          emission_strength=5.0)
    M["glass"] = material("LanternGlass", None, None, tint=lin("ffc890"), rough=0.1, transmission=0.9,
                          emission=(1.0, 0.34, 0.08), emission_strength=1.7)
    M["needles"] = material("SpruceNeedles", "spruce_branch.png", None, tint=(0.014, 0.024, 0.017), rough=0.8, alpha=True)
    M["needlesnear"] = material("SpruceNeedlesNear", "spruce_branch.png", None, tint=(0.05, 0.075, 0.065), rough=0.8,
                                alpha=True)
    M["needlesnow"] = material("SpruceSnow", "spruce_snow.png", None, tint=(0.62, 0.64, 0.68), rough=0.6, alpha=True)
    # the solid middle of a far spruce's crown (build_far_spruce): a dark green, so a far spruce reads as a dark
    # green tree under its snow and not as a black one
    M["core"] = material("SpruceCore", None, None, tint=(0.0045, 0.016, 0.0075), rough=0.9, spec=0.3)
    # the far mountain has a picture of its own (texgen.mountain): snow and forest in daylight colours, which this
    # tint turns to dusk. The dusk ambient lights the slope well enough, so it has no glow of its own; the haze in
    # front of it sets how dark its forest can get
    M["mountain"] = material("MountainSnow", "mountain_albedo.png", "mountain_normal.png", tint=(0.32, 0.42, 0.50),
                             rough=0.85, normal_strength=1.0, spec=0.0)
    # the camera's grade shifts everything towards blue, so a moon that shows as warm ivory is orange here
    M["moon"] = material("Moon", "moon.png", None, tint=(1, 1, 1), emission=(1.0, 0.55, 0.33), emission_strength=5.0,
                         alpha=True)
    # the reference's snowfall is faint: a flake is a little greyer than the snow on the ground
    M["snowflake"] = material("Snowflake", None, None, tint=(0.72, 0.72, 0.72), emission=lin("dfe8ff"),
                              emission_strength=0.08)
    # the far hills under the afterglow show the haze in front of them, lit by the glow: their own light is
    # warm, because the haze between them and the camera (DistanceHaze) still lays its blue over it
    M["farhills"] = material("FarHills", None, None, tint=(0, 0, 0), emission=(0.32, 0.088, 0.115),
                             emission_strength=1.0, rough=1.0, spec=0.0)


# ============================================================== mesh building helpers
_UV_SEQ = [0]


def uv_rng():
    """Random numbers for UV offsets. They come from their own sequence, so adding or removing an
    offset never changes where anything in the scene is placed."""
    _UV_SEQ[0] += 1
    return random.Random(7919 * _UV_SEQ[0])


class uv_detour:
    """Parts built inside 'with uv_detour(n):' take their UV offsets from a sequence of their own (number n), and
    the main sequence goes on afterwards where it left off: parts added to the scene later leave the tile
    versions of everything built after them as they were."""

    def __init__(self, n):
        self.start = 1000000 * n

    def __enter__(self):
        self.saved = _UV_SEQ[0]
        _UV_SEQ[0] = self.start
        return self

    def __exit__(self, *exc):
        _UV_SEQ[0] = self.saved
        return False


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

    def box(self, center, size, mat, rot=(0, 0, 0), tile=1.0, bevel=0.0, uv_off=None, bevel_segs=2):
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
            bmesh.ops.bevel(self.bm, geom=verts + edges, offset=bevel, segments=bevel_segs, affect="EDGES", profile=0.5)
        faces = [f for f in self.bm.faces if f not in before]
        # in the faces' own order, not a set's: callers that jitter the corners one by one get the same box every run
        verts = list(dict.fromkeys(v for f in faces for v in f.verts))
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
# The zone laid over the art (zone.json, next to this script): its boundary, the road, the gate and the foot of
# the north ridge. The land is shaped round them in world coordinates: inside the boundary the valley floor keeps
# the heights it had, and outside it rise the rim, the ridges, the hills and the gorge that close the valley.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "zone.json")) as _fh:
    ZONE = json.load(_fh)
BOUNDARY = [tuple(p) for p in ZONE["boundary"]]
ZONE_X = tuple(ZONE["transform"]["art_square"]["x"])
ZONE_Y = tuple(ZONE["transform"]["art_square"]["y"])
# the road on south of the gate, through the forest of Oldroot Edge (zone.json's road ends at the gate)
ROAD_SOUTH = [(-27.0, -82.0), (-27.6, -100.0), (-26.8, -125.0), (-24.0, -150.0), (-21.0, -180.0), (-20.0, -215.0),
              (-23.0, -250.0), (-26.0, -290.0), (-27.0, -330.0)]
ROAD = [tuple(p) for p in ZONE["road"]] + ROAD_SOUTH[1:]


def _banks(centre):
    """The two banks of a stretch of water given by its centre line from upstream to downstream, as points
    (x, y, half its width): (right bank, left bank), each a line of points downstream. Facing downstream the
    right bank is the camera side's (south), the left the village side's (north)."""
    right, left = [], []
    n = len(centre)
    for i, (x, y, w) in enumerate(centre):
        ax, ay = centre[max(i - 1, 0)][:2]
        bx, by = centre[min(i + 1, n - 1)][:2]
        L = math.hypot(bx - ax, by - ay)
        dx, dy = (bx - ax) / L, (by - ay) / L
        right.append((round(x + dy * w, 2), round(y - dx * w, 2)))
        left.append((round(x - dy * w, 2), round(y + dx * w, 2)))
    return right, left


# The creek that feeds the lake comes down from the west ridge: open water from its head, where it falls over a
# step of rock (see world_rise), to the lake. (x, y, half its width) downstream
CREEK = [(-86.0, 48.6, 0.0), (-80.0, 48.4, 1.4), (-74.0, 48.0, 1.8), (-68.5, 47.3, 2.1), (-64.6, 46.6, 2.3)]
CREEK_HEAD = CREEK[0][:2]
# above its head the creek runs frozen under the snow, in the gully it has cut down the ridge from the west
CREEK_GULLY = [CREEK_HEAD, (-95.0, 50.4), (-106.0, 53.6), (-120.0, 58.6), (-140.0, 64.0), (-168.0, 69.0),
               (-196.0, 76.0)]
# The river leaves the valley to the south-east through a gorge with bluffs, then bends east between the
# mountains. (x, y, half its width); the first point lies between the last points the two shores keep from the
# reference shot, and its banks are not used
GORGE = [(26.4, -16.1, 13.9), (30.2, -26.0, 12.0), (33.6, -35.0, 10.0), (38.2, -43.0, 8.5), (44.6, -49.6, 8.0),
         (53.0, -54.0, 8.0), (63.0, -56.6, 8.0), (75.0, -57.8, 8.5), (90.0, -57.4, 9.0), (106.0, -56.6, 9.0),
         (122.0, -57.6, 9.0), (138.0, -60.6, 9.0), (154.0, -62.8, 9.0), (172.0, -62.4, 9.5), (190.0, -59.4, 9.5),
         (208.0, -56.8, 9.5), (228.0, -57.4, 10.0), (248.0, -62.0, 10.0), (266.0, -69.0, 10.0), (284.0, -77.0, 10.0),
         (302.0, -84.0, 10.0), (322.0, -90.0, 10.0), (344.0, -97.0, 10.0), (370.0, -106.0, 10.0),
         (420.0, -122.0, 10.0)]
_CREEK_BANKS = _banks(CREEK)
_GORGE_BANKS = _banks(GORGE)
# the river's centre line from the creek's mouth to the gorge, upstream to downstream (the Unity export takes the
# stretch inside the zone square for the way its waves run)
RIVER = [(-64.6, 46.6), (-40.0, 46.0), (-14.0, 40.0), (2.0, 26.0), (9.0, 14.0), (15.0, 4.0), (23.0, -10.0)] + \
        [(x, y) for x, y, _ in GORGE[1:]]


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


# The two shores, each as a line of points from upstream to downstream: from the creek's head down its banks,
# round the lake, past the ford and down the gorge. Where the hero camera sees them, the points were measured from
# the reference shot through that camera; from (-31, 28.8) and (-2, 54) downstream to the last points before the
# gorge they are as they were.
# The camera-side shore: the south bank of the creek, the lake's south shore with its bay and its point, the
# south side of the pool, the bank below the rune stone where the stepping stones start, and the bank with the
# ice.
LAKE_SOUTH = [(-63.0, 43.6), (-61.2, 41.0), (-59.0, 37.6), (-56.6, 34.4), (-53.8, 32.2), (-50.4, 31.0), (-47.0, 31.2),
              (-44.0, 31.9), (-41.4, 32.8), (-39.4, 33.5), (-37.8, 33.4), (-36.6, 32.3), (-35.0, 30.6), (-33.0, 29.4)]
NEAR_SHORE = _CREEK_BANKS[0] + LAKE_SOUTH + [
    (-31, 28.8), (-21.9, 26.5), (-14.9, 24.6), (-9.8, 22.4),
    (-6.7, 20.0), (-4.24, 15.53), (-2.84, 11.62), (-1.89, 8.96), (-0.08, 6.72), (0.51, 5.94), (1.03, 5.25),
    (1.22, 4.66), (1.57, 4.00), (2.09, 3.20), (2.55, 2.61), (2.99, 2.23), (3.32, 1.69), (3.55, 1.11),
    (3.75, 0.62), (3.97, 0.28), (4.22, 0.04), (4.46, -0.17), (4.67, -0.37), (5.06, -0.73), (5.7, -1.8),
    (6.9, -5.3), (12.5, -16.2)] + _GORGE_BANKS[0][1:]
# The village shore: the north bank of the creek, the lake's north shore with its two bays and the point between
# them, the far side of the wide misty pool, the west and south sides of the village's point of land, the spit
# that carried the bridge, and the north-east bank of the gorge.
LAKE_NORTH = [(-63.2, 49.8), (-61.4, 52.4), (-58.6, 54.6), (-55.0, 55.8), (-51.4, 56.4), (-48.4, 57.4), (-46.2, 59.4),
              (-43.6, 61.0), (-40.6, 61.0), (-38.0, 59.6), (-36.0, 57.0), (-34.2, 54.2), (-32.6, 52.2), (-30.6, 51.0),
              (-28.6, 51.8), (-27.4, 54.4), (-26.0, 57.0), (-24.0, 59.2), (-21.6, 60.1), (-20.1, 58.8), (-18.3, 57.0),
              (-16.6, 55.4), (-14.6, 54.2), (-12.5, 53.86)]
FAR_SHORE = _CREEK_BANKS[1] + LAKE_NORTH + [
    (-2, 54.0), (2.6, 51.6), (6.0, 47.8), (7.6, 41.0), (7.3, 32.5),
    (6.2, 25.5), (6.5, 22.4), (7.8, 20.8), (9.5, 20.2), (11.0, 20.0), (12.4, 18.3), (13.3, 16.0), (13.0, 13.0),
    (12.2, 10.6), (12.3, 8.4), (13.2, 7.0), (15.5, 7.2), (18.5, 8.8), (21.5, 9.6), (24.5, 8.0), (26.7, 4.7),
    (30.9, -1.9), (34.7, -8.0), (40.3, -16.0)] + _GORGE_BANKS[1][1:]
# each shore's land as a closed outline: the shore, closed far outside the terrain. West of the creek's head the
# two lands meet along a line, where both sides have the same ground (see ground_height)
_NEAR_LAND = NEAR_SHORE + [(700.0, NEAR_SHORE[-1][1]), (700.0, -800.0), (-800.0, -800.0), (-800.0, CREEK_HEAD[1])]
_FAR_LAND = FAR_SHORE + [(700.0, FAR_SHORE[-1][1]), (700.0, 800.0), (-800.0, 800.0), (-800.0, CREEK_HEAD[1])]
# build_village_shore places its pieces by the distance along the village shore as it was first drawn, from
# (-90, 52) by way of (-45, 53) and (-17, 53.8): the distance along the shore keeps that origin at (-2, 54)
_FAR_ALONG_AT = ((-2, 54.0), math.hypot(45.0, 1.0) + math.hypot(28.0, 0.8) + math.hypot(15.0, 0.2))


class LineIndex:
    """The distance from a point to a line of points, and which side of it the point lies on. It is wanted for
    every point of the terrain, so the line's segments are sorted once into squares of CELL metres: a point
    looks only at the segments that can be the nearest to anything in its square, and finds its side from the
    outline's edges in its row of squares.

    line: the points, open; outline: a closed outline whose inside is the positive side; start: how far along
    the line its first point lies."""

    CELL = 8.0

    def __init__(self, line, outline, start=0.0):
        self.segs = []
        run = start
        for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
            L = math.hypot(bx - ax, by - ay)
            if L < 1e-9:
                continue
            self.segs.append((ax, ay, bx - ax, by - ay, L * L, run, L))
            run += L
        self.edges = [(outline[i], outline[(i + 1) % len(outline)]) for i in range(len(outline))]
        self.cells = {}
        self.rows = {}

    @staticmethod
    def _d2(seg, x, y):
        ax, ay, dx, dy, L2, run, L = seg
        t = ((x - ax) * dx + (y - ay) * dy) / L2
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        ex = x - ax - dx * t
        ey = y - ay - dy * t
        return ex * ex + ey * ey, run + L * t

    def _cell(self, key):
        s = self.CELL
        cx, cy = (key[0] + 0.5) * s, (key[1] + 0.5) * s
        ds = [math.sqrt(self._d2(g, cx, cy)[0]) for g in self.segs]
        near = min(ds) + s * 1.4143          # nothing in the square is nearer to any segment beyond this
        segs = tuple(g for g, d in zip(self.segs, ds) if d <= near)
        self.cells[key] = segs
        return segs

    def _row(self, j):
        s = self.CELL
        y0, y1 = j * s, (j + 1) * s
        edges = tuple((ax, ay, bx, by) for (ax, ay), (bx, by) in self.edges if max(ay, by) >= y0 and min(ay, by) <= y1)
        self.rows[j] = edges
        return edges

    def query(self, x, y):
        """(metres from the line, positive inside the outline; how far along the line the nearest point lies)"""
        s = self.CELL
        key = (int(math.floor(x / s)), int(math.floor(y / s)))
        segs = self.cells.get(key) or self._cell(key)
        best = 1e18
        along = 0.0
        for g in segs:
            d2, a = self._d2(g, x, y)
            if d2 < best:
                best, along = d2, a
        edges = self.rows.get(key[1])
        if edges is None:
            edges = self._row(key[1])
        inside = False
        for ax, ay, bx, by in edges:
            if (ay > y) != (by > y) and x < ax + (bx - ax) * (y - ay) / (by - ay):
                inside = not inside
        d = math.sqrt(best)
        return (d if inside else -d), along


def _far_start():
    run, k = 0.0, FAR_SHORE.index(_FAR_ALONG_AT[0])
    for (ax, ay), (bx, by) in zip(FAR_SHORE[:k], FAR_SHORE[1:k + 1]):
        run += math.hypot(bx - ax, by - ay)
    return _FAR_ALONG_AT[1] - run


_NEAR_INDEX = LineIndex(NEAR_SHORE, _NEAR_LAND)
_FAR_INDEX = LineIndex(FAR_SHORE, _FAR_LAND, _far_start())
_FAR_SEGS = _FAR_INDEX.segs


def _corridor_out():
    """The boundary with the gate opened: the road's corridor runs on south past the gate, between walls that
    the land rises to meet (see world_rise), and closes far beyond it."""
    out = []
    for p in BOUNDARY:
        out.append(p)
        if p == (-32, -82):
            for y in (-100.0, -125.0, -150.0):
                out.append((_road_x(y) - 5.0, y))
            for y in (-150.0, -125.0, -100.0):
                out.append((_road_x(y) + 5.0, y))
    return out


def _road_x(y):
    """Where the road crosses the line at y, south of the forest mouth."""
    for (ax, ay), (bx, by) in zip(ROAD[:-1], ROAD[1:]):
        if by <= y <= ay:
            return ax + (bx - ax) * (y - ay) / (by - ay)
    return ROAD[-1][0]


_RIM = _corridor_out()
# the boundary as a line round the valley (closed); inside it is the positive side, so outside is negative
_RIM_INDEX = LineIndex(_RIM + [_RIM[0]], _RIM)
_GULLY_INDEX = LineIndex(CREEK_GULLY, CREEK_GULLY + [(-400.0, 76.0), (-400.0, -400.0)])
_GULLY_LEN = sum(seg[6] for seg in _GULLY_INDEX.segs)
# the foot of the north ridge, on west beyond the lake and on south along the east side down to the gorge; the
# valley side is the inside
_FOOT = [(-140.0, 92.0)] + [tuple(p) for p in ZONE["north_ridge_foot"]] + [(61.0, -14.0), (55.0, -28.0), (48.0, -40.0)]
_FOOT_INDEX = LineIndex(_FOOT, _FOOT + [(48.0, -400.0), (-400.0, -400.0), (-400.0, 92.0)])
# The pass to the north-west: north of the lake the ridges fall away, and the land runs on low between two lines
# that open out north-north-west. From the ford and the village bank the afterglow and the moon stand low in the
# sky that way, over the far forest; the ridges rise west and east of the pass.
PASS_WEST = ((-37.0, 55.0), (-212.0, 330.0))
PASS_EAST = ((17.5, 70.0), (78.0, 330.0))


def far_shore(x, y):
    """Metres inland from the village shore (negative over the water and on the camera side), and how
    far along the shore the nearest point lies."""
    return _FAR_INDEX.query(x, y)


def near_shore(x, y):
    """Metres inland from the camera-side shore (negative over the water and on the village side)."""
    return _NEAR_INDEX.query(x, y)[0]


def far_point(along, inland=0.0):
    """The point at a distance along the village shore, moved inland by some metres (negative = into the water)."""
    for ax, ay, dx, dy, L2, run, L in _FAR_SEGS:
        if along <= run + L or (ax + dx, ay + dy) == FAR_SHORE[-1]:
            t = (along - run) / L
            # the land lies to the left of the direction of travel
            return Vector((ax + dx * t - dy / L * inland, ay + dy * t + dx / L * inland, 0.0))


def far_along(x, y):
    return far_shore(x, y)[1]


# level ground under the houses: (x, y, radius, height, width of the slope around it). Filled in from HOUSES
PADS = []
# The valley floor round the ford and the village keeps its heights exactly: the shores' wobble, the shelves
# under the water and the drifts of the new land stay outside this rectangle (x0, x1, y0, y1) and fade in over
# KEEP_FADE metres beyond it
KEEP = (-22.0, 47.0, -8.0, 68.0)
KEEP_FADE = 10.0


def keep_weight(x, y):
    """1 inside KEEP, falling to 0 KEEP_FADE metres outside it."""
    dx = max(KEEP[0] - x, 0.0, x - KEEP[1])
    dy = max(KEEP[2] - y, 0.0, y - KEEP[3])
    return 1.0 - smoothstep(0.0, KEEP_FADE, math.hypot(dx, dy))


def ramp(t, w):
    """0 up to t = 0, then a curve that turns into the straight line t - w / 2 at t = w: a smooth start."""
    if t <= 0.0:
        return 0.0
    if t < w:
        return t * t / (2.0 * w)
    return t - 0.5 * w


def soft_min(a, b, p=4.0):
    """The smaller of two heights (both 0 or more), with the corner rounded off; 0 where either is 0."""
    if a <= 0.0 or b <= 0.0:
        return 0.0
    return a * b / (a ** p + b ** p) ** (1.0 / p)


def _side(x, y, line):
    """Metres to the right of a line through two points (negative to its left)."""
    (ax, ay), (bx, by) = line
    L = math.hypot(bx - ax, by - ay)
    return ((x - ax) * (by - ay) - (y - ay) * (bx - ax)) / L


def pass_weight(x, y):
    """1 in the low pass north-west of the lake (between PASS_WEST and PASS_EAST and north of the lake), 0 where
    the ridges stand. The ridges' feet are ragged, but on the west they only ever stand back from PASS_WEST."""
    wob_w = 30.0 * (0.5 + 0.5 * noise.noise(Vector((x * 0.008, y * 0.008, 21.0)))) + \
        12.0 * (0.5 + 0.5 * noise.noise(Vector((x * 0.025, y * 0.025, 22.0))))
    wob_e = 6.0 + 14.0 * noise.noise(Vector((x * 0.013, y * 0.013, 23.0)))
    inside_w = smoothstep(-80.0, 0.0, _side(x, y, PASS_WEST) + wob_w)      # PASS_WEST runs north: inside is its right
    # PASS_EAST runs straight away from the ford, so the ridge's flank along it is a long gentle slope: a steep
    # one would stand as a wall in the view from the ford
    inside_e = smoothstep(-95.0, 0.0, -_side(x, y, PASS_EAST) + wob_e)
    return inside_w * inside_e * smoothstep(20.0, 45.0, y)


def peaks(x, y):
    """0..1: the ridged shape of the mountains: broad crests and spurs with gullies between them, rougher high up."""
    v0 = 1.0 - abs(noise.noise(Vector((x / 150.0, y / 150.0, 11.3))))
    v1 = 1.0 - abs(noise.noise(Vector((x / 68.0, y / 68.0, 15.0))))
    v2 = 1.0 - abs(noise.noise(Vector((x / 31.0, y / 31.0, 18.7))))
    return (v0 * v0 + 0.45 * v1 * v1 * v0 + 0.2 * v2 * v2 * v0) / 1.65


def valley_rise(x, y):
    """The valley's own slope: from the ford the south bank rises gently southward, about a metre in ten, and
    levels out in the forest of Oldroot Edge beyond the gate. 0 north of y = -6."""
    t = -6.0 - y
    return 0.1 * (ramp(t, 14.0) - ramp(t - 70.0, 40.0))


def uplands(x, y):
    """How high the land outside the valley rises above the valley floor once clear of the boundary: the ridges
    round the valley, the mountains of the skirt beyond them, the low pass to the north-west, and the forest
    hills to the south and along the road to Oldroot Edge."""
    pk = peaks(x, y)
    # the ridges round the valley, higher to the east, and beyond them an outer ring of mountains that hides the
    # skirt's edge, falling away again just before it
    ring = max(abs(x - 26.0), abs(y - 18.0))
    mtn = (20.0 + 26.0 * smoothstep(40.0, 110.0, x)) * (0.5 + 0.7 * pk)
    mtn += 40.0 * smoothstep(170.0, 285.0, ring) * (0.55 + 0.7 * pk) - 24.0 * smoothstep(300.0, 336.0, ring)
    # south of the valley, within the strip of land the server's world runs on south (x -74..126), forest hills:
    # 10 to 20 m high by the gate with the valley's rise, and rolling on south past it, with a swell where the
    # skirt ends. The mountains either side of the strip have ragged feet
    hills = 3.5 + 8.0 * pk + 2.5 * noise.noise(Vector((x * 0.017, y * 0.017, 7.7)))
    hills += 3.0 * smoothstep(-70.0, -150.0, y) * noise.noise(Vector((x * 0.03, y * 0.03, 8.8)))
    hills += 12.0 * smoothstep(-230.0, -300.0, y)
    wob = 14.0 * noise.noise(Vector((x * 0.012, y * 0.012, 25.0)))
    strip = smoothstep(ZONE_X[0] - 30.0, ZONE_X[0] + 6.0, x + wob) * smoothstep(ZONE_X[1] + 30.0, ZONE_X[1] - 6.0, x + wob)
    w_hills = strip * smoothstep(-20.0, -42.0, y + 0.5 * wob)
    # the pass to the north-west: as low as the valley floor as far as the far forest reaches, then rolling
    # slowly up to the north
    low = (7.0 * (0.7 + 0.6 * pk) + 2.0 * noise.noise(Vector((x * 0.02, y * 0.02, 27.0)))) * smoothstep(165.0, 330.0, y)
    w_pass = pass_weight(x, y)
    u = mtn * (1.0 - w_hills) + hills * w_hills
    return u * (1.0 - w_pass) + low * w_pass


# the rim: just inside the boundary the land starts to rise steeply, so that the boundary itself stands on a
# slope too steep to climb
RIM_IN = 1.8
RIM_WIDTH = 4.0


def bluff_height(x, y):
    """How high the banks may rise straight from the water outside the valley: bluffs of 5 to 12 m in the gorge,
    a few metres of rock where the west ridge meets the lake and the creek. Every few metres the face is broken
    into buttresses and clefts, so that no stretch of it stands flat with a level top."""
    gorge = smoothstep(-6.0, 16.0, x) * smoothstep(-6.0, -26.0, y)
    big = noise.noise(Vector((x * 0.05, y * 0.05, 13.0)))
    small = noise.noise(Vector((x * 0.17, y * 0.17, 14.0)))
    return 4.5 + 4.0 * gorge + (1.0 + 1.5 * gorge) * big + (0.8 + 1.6 * gorge) * small


def world_rise(x, y, dw):
    """How far the land at (x, y), dw metres inland from the water, stands above the valley floor's own heights
    (ground_height's land): the valley's slope south, the foot of the north ridge, and outside the boundary the
    rim and the uplands, kept down to bluffs near the water and cut by the creek's gully. 0 inside the boundary
    but for the north ridge's foot and the southward slope."""
    s = valley_rise(x, y)
    w_pass = pass_weight(x, y)
    # the north ridge's foot rises gently from the foot line (zone.json) to the rim; it fades out at the line's
    # two ends, west of the valley and down the east side towards the gorge
    foot = _FOOT_INDEX.query(x, y)[0]
    if foot < 0.0:
        s += 0.2 * ramp(min(-foot, 12.0), 6.0) * (1.0 - w_pass) * smoothstep(-75.0, -45.0, x) * smoothstep(-45.0, -25.0, y)
    b = -_RIM_INDEX.query(x, y)[0] + RIM_IN + 1.0 * noise.noise(Vector((x * 0.07, y * 0.07, 3.3)))
    # past the gate the road's cutting grows shallower until the forest land closes over it
    f = smoothstep(-88.0, -130.0, y)
    if b <= 0.0:
        return s + f * uplands(x, y) if f > 0.0 else s
    # in the pass the rim is a bank of drifted snow, lower but steeper, with the land falling away behind it
    h_rim = (4.0 + 1.0 * noise.noise(Vector((x * 0.04, y * 0.04, 5.5)))) * (1.0 - w_pass) + 3.2 * w_pass
    rim = h_rim * smoothstep(0.0, RIM_WIDTH * (1.0 - 0.4 * w_pass), b)
    u = uplands(x, y)
    # how far beyond the rim the uplands reach their height: the higher, the further, so that the slopes stay
    # mostly gentle enough for the forest, with bands of rock where they steepen
    reach = (30.0 + 0.9 * max(u, 0.0)) * (1.0 - w_pass) + 12.0 * w_pass
    r = rim + (u - h_rim) * smoothstep(2.0, reach, b)
    r = r * (1.0 - f) + u * f
    # near the water the land rises no higher than a bluff; but the rim stands along the boundary right down to
    # the water, where the river and the creek leave the valley, so no one walks out along their shores
    # (the face leans back further in some places than in others)
    face = 5.0 + 2.5 * noise.noise(Vector((x * 0.08, y * 0.08, 15.0)))
    bluff = soft_min(r, bluff_height(x, y) * smoothstep(0.3, face, dw) + 0.95 * ramp(dw - 3.0, face))
    on_rim = 1.0 - smoothstep(RIM_WIDTH + 2.0, RIM_WIDTH + 10.0, b)
    r = bluff + (r - bluff) * on_rim
    # and along the creek and the gorge the snow has drifted into a steep bank at the water's edge, even where
    # the land behind it lies low (in the passes), so that no one climbs out of the stream bed onto the land
    # beyond the boundary. Not on the rim's inner face: there its gentle back would make a ramp up the rim
    lip = (2.4 + 0.8 * noise.noise(Vector((x * 0.09, y * 0.09, 16.0)))) * smoothstep(0.2, 1.5, dw) * \
        (1.0 - smoothstep(3.5, 9.0, dw)) * smoothstep(RIM_WIDTH + 1.0, RIM_WIDTH + 9.0, b)
    if lip > 0.0:
        r = (max(r, 0.0) ** 4 + lip ** 4) ** 0.25
    # the creek's gully: a step of rock at the creek's head, then a frozen stream bed climbing gently westward
    # between steep sides
    g, along = _GULLY_INDEX.query(x, y)
    if -40.0 < g < 40.0 and along > 0.0:
        floor = 3.2 * smoothstep(0.0, 3.0, along) + 0.07 * along
        # its sides fade into the ridge 30-40 m out, and the gully itself fades out over its last 40 m
        k = smoothstep(40.0, 28.0, abs(g)) * (1.0 - smoothstep(_GULLY_LEN - 40.0, _GULLY_LEN, along))
        r += (soft_min(r, floor + 0.85 * abs(g) + 0.2) - r) * k
    return s + max(r, 0.0)


def drifts(x, y):
    """The wind's drifts and the small lumps of the snow crust, on the new land beyond the valley floor."""
    return (0.16 * noise.noise(Vector((x * 0.12, y * 0.12, 9.1))) + 0.07 * noise.noise(Vector((x * 0.33, y * 0.33, 9.7))))


RELIEF_WINDOW = (-12.0, 16.0, -8.0, 20.0)   # where the trodden snow near the ford is modelled (snow_relief)
RELIEF_FEATHER = 3.0                        # beyond it the wind's crust fades out over this many metres


def relief(x, y):
    """snow_relief inside RELIEF_WINDOW; outside it the wind-cut crust of snow_relief fades out (feathered)."""
    x0, x1, y0, y1 = RELIEF_WINDOW
    if x0 < x < x1 and y0 < y < y1:
        return snow_relief(x, y)
    out = math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))
    if out >= RELIEF_FEATHER:
        return 0.0
    n1 = noise.noise(Vector((x * 1.1, y * 1.1, 2.2)))
    n2 = noise.noise(Vector((x * 2.7, y * 2.7, 3.1)))
    crust = 0.05 * (1.0 - abs(n2)) + 0.02 * noise.noise(Vector((x * 6.5, y * 6.5, 5.3)))
    return (0.085 * n1 + crust) * (1.0 - smoothstep(0.0, RELIEF_FEATHER, out))


def shores(x, y):
    """(metres inland from the village shore, metres inland from the camera-side shore, along the village shore),
    with a wobble outside the valley floor round the ford, so that the new shores are not drawn with a ruler."""
    e, along = _FAR_INDEX.query(x, y)
    n = _NEAR_INDEX.query(x, y)[0]
    k = 1.0 - keep_weight(x, y)
    if k > 0.0 and math.hypot(x - 3.0, y - 6.0) > 15.0:
        wob = k * 1.4 * noise.noise(Vector((x * 0.07, y * 0.07, 17.0)))
        e += wob
        n += wob
    return e, n, along


# The river bed. The river can be crossed at the ford and nowhere else: along the ford band (zone.json) it runs
# over a bar of gravel, a riffle, with about 0.3 m of water on it, which falls away over 1.5 to 4 m either side
# of the band; the rest of the channel lies 2 to 2.5 m deep, and so do the lake and the creek. Only the bed well
# under the water changes (the ground above SHALLOW_KEPT keeps its height), so the water's edge stays where it was.
FORD_BAND = [tuple(p) for p in ZONE["ford_band"]]
WATER_LEVEL = -0.05         # the water's surface (build_water)
RIFFLE_BED = -0.35          # the bed on the bar, under the ford band
RIFFLE_FLAT = 1.5           # metres either side of the band where the bar is level
RIFFLE_EDGE = 4.0           # where it has fallen to the channel's depth
CHANNEL_BED = -2.25         # the deep channel's bed, give or take 0.25 m
SHALLOW_KEPT = -0.3         # the bed above this keeps its height
_BAND_BOX = (min(p[0] for p in FORD_BAND) - RIFFLE_EDGE, max(p[0] for p in FORD_BAND) + RIFFLE_EDGE,
             min(p[1] for p in FORD_BAND) - RIFFLE_EDGE, max(p[1] for p in FORD_BAND) + RIFFLE_EDGE)


def line_distance(x, y, line):
    """Metres from (x, y) to the nearest point of a line of points."""
    best = 1e9
    for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
        dx, dy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(x - ax - dx * t, y - ay - dy * t))
    return best


def channel_bed(x, y):
    """The deep channel's bed at (x, y): CHANNEL_BED with slow swells of a quarter of a metre."""
    return CHANNEL_BED + 0.25 * noise.noise(Vector((x * 0.09, y * 0.09, 41.0)))


def river_bed(x, y, h):
    """The ground h of the valley (valley_ground) with the river bed deepened into the channel, and the riffle
    raised under the ford band."""
    if h >= SHALLOW_KEPT:
        return h
    deep = channel_bed(x, y)
    h += (deep - h) * smoothstep(SHALLOW_KEPT, -1.1, h)
    x0, x1, y0, y1 = _BAND_BOX
    if x0 < x < x1 and y0 < y < y1:
        d = line_distance(x, y, FORD_BAND)
        if d < RIFFLE_EDGE:
            bar = RIFFLE_BED + 0.03 * noise.noise(Vector((x * 0.8, y * 0.8, 43.0)))
            h = max(h, bar + (deep - bar) * smoothstep(RIFFLE_FLAT, RIFFLE_EDGE, d))
    return h


def ground_height(x, y):
    """The height of the ground at (x, y), or of the river bed where it lies under the water."""
    return river_bed(x, y, valley_ground(x, y))


def valley_ground(x, y):
    """The ground as the valley shapes it, before the river bed is deepened and the riffle raised (river_bed)."""
    base = 0.3 + 0.18 * noise.noise(Vector((x * 0.08, y * 0.08, 0.3))) + 0.08 * noise.noise(Vector((x * 0.4, y * 0.4, 1.7)))
    base += relief(x, y)
    keep = keep_weight(x, y)
    if keep < 1.0:
        base += (1.0 - keep) * drifts(x, y)
    e, n, _ = shores(x, y)
    dw = max(e, n)
    bed = -1.4 + 0.3 * noise.noise(Vector((x * 0.2, y * 0.2, 4)))
    if keep < 1.0:
        # outside the valley floor round the ford: a shallow shelf before the drop along the lake's shores inside
        # the boundary; none in the creek and the gorge, where the water stays deep to the foot of the rock
        b = -_RIM_INDEX.query(x, y)[0]
        shelf = smoothstep(-2.0, -8.0, b)
        width = 2.5 + 2.0 * noise.noise(Vector((x * 0.05, y * 0.05, 19.0)))
        shelved = max(bed, -0.35 - 1.3 * smoothstep(width, width + 3.0, -dw))
        deep = -1.7 + 0.3 * noise.noise(Vector((x * 0.2, y * 0.2, 4)))
        new_bed = shelved * shelf + deep * (1.0 - shelf)
        bed = bed * keep + new_bed * (1.0 - keep)
    rise = world_rise(x, y, dw)
    far_land = smoothstep(-2.5, 1.5, e)
    near_land = smoothstep(-2.6, 1.0, n)     # the bank drops into the water over a few steps
    # west of the lake the two banks meet: there the bank-side terms fade out, so the two lands agree
    west = smoothstep(-58.0, -72.0, x)
    if far_land >= near_land:
        # the village side: a snow slope from the water up to the houses
        land = base + (0.35 * smoothstep(0, 6, e) + 0.45 * smoothstep(4, 14, e) + 0.3 * smoothstep(12, 24, e)) * (1.0 - west)
        land += rise
        for px, py, pr, pz, blend in PADS:
            dd = math.hypot(x - px, y - py)
            if dd < pr + blend:
                k = 1.0 - smoothstep(pr, pr + blend, dd)
                land = land * (1 - k) + pz * k
        return bed * (1 - far_land) + land * far_land
    # the camera side rises gently westward, and further west it levels out; along the lake's south shore it
    # rises from the water over some fifteen metres, a slope one can walk
    u = max(0.0, -x - 9.0)
    tilt = 0.12 * (u if u <= 16.0 else 16.0 + 10.0 * (1.0 - math.exp(-(u - 16.0) / 10.0)))
    tilt *= 1.0 - smoothstep(-16.0, -26.0, x) * (1.0 - smoothstep(0.0, 15.0, n))
    land = base + tilt * (1.0 - west) + rise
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
PRINT_SIZE = (0.16, 0.075)    # half the length and half the width of a fresh print, in metres
PRINT_LIP = 0.012     # the height of the soft rim of snow a fresh print pushes up round itself
PRINT_REACH = 0.36    # how far from its middle a print (with its rim) changes the snow
PRINT_DEEPEST = 0.09  # prints trodden into each other sink no deeper than about this
# the trodden path from the hero camera's side of the bank up to the first stepping stone
FORD_PATH = ((0.68, -1.5), (0.8, 0.0), (0.88, 1.4), (0.98, 2.8), (1.15, 4.25))
# and on the far side, from the last of the stepping stones beyond the bridge (FAR_STONES) down the bank to the
# landing (zone.json P3's first point) and on up the spit between the boulders of the village shore, the way the
# walkers go (walkcheck.py's route R2)
SPIT_PATH = ((12.95, 12.0), (13.1, 11.7), (13.12, 11.35), (13.9, 11.12), (14.35, 11.38), (15.25, 11.65), (16.3, 11.8))
# main() stands the wanderer and the woodpile on the ground height at these points: the prints keep clear of
# them, so neither sinks into the snow
PRINTS_KEEP_CLEAR = ((0.03, 0.62), (-2.3, 1.0))
# the wanderer has stood a while and trodden the snow under the boots down into a soft hollow this deep, and
# this wide (its standard deviation in metres)
STANCE = (0.046, 0.18)


def _make_footprints():
    """Lays the prints: lanes of them up the path to the ford, the wanderer's own, the trails that join the
    path, old ones all over the rest of the trodden bank, and trampled snow where people stand. Between them the
    snow stays smooth."""
    rng = random.Random(4)
    made = []

    def put(x, y, ang, depth, age, apart=0.2, size=1.0):
        """age runs from 0, a fresh print, to 1, an old one that wind and sun have worn shallower and wider.
        size (up to 1) scales the print: smaller boots, and the toe or heel of a print half trodden over.
        A print closer than apart to one made before it is left out: prints may run into each other a little,
        but the snow does not turn to rubble."""
        if any(math.hypot(x - kx, y - ky) < PRINT_REACH for kx, ky in PRINTS_KEEP_CLEAR):
            return
        if any((x - mx) ** 2 + (y - my) ** 2 < apart ** 2 for mx, my in made):
            return
        made.append((x, y))
        for cx in range(math.floor((x - PRINT_REACH) / PRINT_CELL), math.floor((x + PRINT_REACH) / PRINT_CELL) + 1):
            for cy in range(math.floor((y - PRINT_REACH) / PRINT_CELL), math.floor((y + PRINT_REACH) / PRINT_CELL) + 1):
                FOOTPRINTS.setdefault((cx, cy), []).append((x, y, math.cos(ang), math.sin(ang), depth, age, size))

    def walk(x0, y0, x1, y1, stride, age, sway=0.12, seed=0, size=1.0):
        """A line of prints, left and right foot in turn, as one walker left them: never quite evenly spaced,
        and each foot turned its own way."""
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / stride) + 1)
        ang = math.atan2(y1 - y0, x1 - x0)
        for i in range(n):
            t = (i + rng.uniform(-0.3, 0.3)) / (n - 1)
            x = x0 + (x1 - x0) * t + sway * math.sin(t * 4.0 + seed)
            y = y0 + (y1 - y0) * t
            side = (0.12 if i % 2 else -0.12) + rng.uniform(-0.05, 0.05)
            put(x + side * math.sin(ang), y - side * math.cos(ang), ang + rng.uniform(-0.35, 0.35), rng.uniform(0.05, 0.075),
                min(1.0, max(0.0, age + rng.uniform(-0.15, 0.15))), size=size * rng.uniform(0.92, 1.0))

    # the freshest first, so that they keep their place: the wanderer came up the path from the hero camera's
    # side and stepped aside to where they stand, and has been down to the stepping stones and back
    walk(0.95, -1.2, 0.8, 0.1, 0.36, 0.0, sway=0.04, seed=8)
    walk(0.8, 0.1, 0.25, 0.55, 0.34, 0.05, sway=0.03, seed=9)
    walk(0.3, 0.8, 0.85, 2.1, 0.36, 0.15, sway=0.04, seed=7)
    # the path to the ford is walked up and down every day: three lanes of prints, the outer ones older, each
    # left by walkers of their own stride and size of boot, so that the lanes do not line up into rows
    for k, (lane, stride, size, age) in enumerate(((0.02, 0.36, 1.0, 0.2), (-0.27, 0.42, 0.85, 0.55), (0.31, 0.31, 0.92, 0.8))):
        for (ax, ay), (bx, by) in zip(FORD_PATH[:-1], FORD_PATH[1:]):
            L = math.hypot(bx - ax, by - ay)
            nx, ny = (by - ay) / L * lane, -(bx - ax) / L * lane
            walk(ax + nx, ay + ny, bx + nx, by + ny, stride, age, sway=0.05, seed=k, size=size)
    # trails that join it: through the lantern's pool to the stone, from the wanderer towards the stone, from
    # the woodpile, and in from the bottom right of the hero shot along the bank
    for k, (x0, y0, x1, y1, age) in enumerate(((-1.75, -1.2, -2.15, 2.95, 0.6), (-0.35, 0.95, -1.45, 2.6, 0.4),
                                               (-1.6, -0.9, -0.5, 0.4, 0.5), (1.95, -1.2, 1.05, 1.5, 0.55))):
        walk(x0, y0, x1, y1, 0.36, age, seed=k + 3)
    # and old prints, worn soft and shallow, all over the rest of the trodden bank between the woodpile and the
    # rocks, down to the hero camera's feet: most of them left by people going along the bank, across the view.
    # They run into each other, so the trodden snow between the newer prints is soft and uneven
    for _ in range(130):
        put(rng.uniform(-1.6, 2.3), rng.uniform(-0.8, 3.2), rng.uniform(-0.8, 0.8), rng.uniform(0.035, 0.055),
            rng.uniform(0.6, 1.0), apart=0.14, size=rng.uniform(0.75, 1.0))
    # thickest on the hero camera's side, where the walkers come up onto the bank from all over: some of these
    # prints run along the bank, some up it
    for _ in range(60):
        put(rng.uniform(-2.0, 2.4), rng.uniform(-0.9, 0.3), rng.uniform(-0.8, 0.8) + math.pi / 2 * (rng.random() < 0.4),
            rng.uniform(0.035, 0.06), rng.uniform(0.4, 1.0), apart=0.13, size=rng.uniform(0.75, 1.0))
    # people stand about in front of the stone, in the lantern's pool: soft prints here and there in its snow
    for _ in range(28):
        a = rng.uniform(0, 2 * math.pi)
        d = 0.9 * math.sqrt(rng.random())
        put(-1.4 + d * math.cos(a), 2.4 + d * math.sin(a), rng.uniform(0, 2 * math.pi), rng.uniform(0.04, 0.06),
            rng.uniform(0.4, 0.9), apart=0.16, size=rng.uniform(0.8, 1.0))
    # and along the front of the woodpile, where everyone who comes for wood stands
    for _ in range(30):
        t, d = rng.uniform(0.1, 0.95), rng.uniform(0.15, 0.6)
        put(-3.13 + 1.30 * t + 0.83 * d, -0.15 + 1.95 * t - 0.56 * d, rng.uniform(0, 2 * math.pi), rng.uniform(0.04, 0.06),
            rng.uniform(0.3, 0.8), apart=0.15, size=rng.uniform(0.8, 1.0))
    # beyond the river: the path from the last stepping stone up the village spit (SPIT_PATH), walked less often,
    # two lanes of older prints
    for k, (lane, stride, size, age) in enumerate(((0.05, 0.38, 1.0, 0.35), (-0.26, 0.42, 0.88, 0.7))):
        for (ax, ay), (bx, by) in zip(SPIT_PATH[:-1], SPIT_PATH[1:]):
            L = math.hypot(bx - ax, by - ay)
            nx, ny = (by - ay) / L * lane, -(bx - ax) / L * lane
            walk(ax + nx, ay + ny, bx + nx, by + ny, stride, age, sway=0.05, seed=k + 20, size=size)


def print_shape(dx, dy, ca, sa, depth, age, size=1.0):
    """The height one print gives the snow at (dx, dy) from its middle (negative where it is trodden in), and
    r, the square of that distance in units of the print's half length and half width. The print is a smooth
    bowl, steepest halfway down its walls, inside a low soft rim of the snow it pushed aside, which fades out
    by 1.8 times the print's size. An old print is shallower and wider, its rim lower. Works on numbers and on
    numpy arrays alike, so that footprints and print_maps draw the same shape."""
    grow = size * (1.0 + 0.25 * age)
    u = (dx * ca + dy * sa) / (PRINT_SIZE[0] * grow)
    v = (dy * ca - dx * sa) / (PRINT_SIZE[1] * grow)
    r = u * u + v * v
    inside = r - (r - 1.0) * (r > 1.0)          # r, but no more than 1: the bowl ends at the print's edge
    q = (r ** 0.5 - 1.2) / 0.6                  # across the rim, which is highest at 1.2
    q = q * q
    q = q - (q - 1.0) * (q > 1.0)
    return PRINT_LIP * (1.0 - 0.5 * age) * (1.0 - q) ** 2 - depth * (1.0 - 0.4 * age) * (1.0 - inside) ** 2, r


def trodden_in(h):
    """The snow's height from the summed heights h of the prints there: where prints are trodden into each
    other they sink no deeper than about PRINT_DEEPEST, and their rims add up. Smooth, and works on numbers
    and on numpy arrays alike."""
    d = -h * (h < 0.0)
    return h + d - d / (1.0 + (d / PRINT_DEEPEST) ** 4) ** 0.25


def footprints(x, y):
    """How deep the snow is trodden in at a point (negative on the rims of snow the boots pushed up)."""
    if not FOOTPRINTS:
        _make_footprints()
    h = 0.0
    for (fx, fy, ca, sa, depth, age, size) in FOOTPRINTS.get((math.floor(x / PRINT_CELL), math.floor(y / PRINT_CELL)), ()):
        dx = x - fx
        dy = y - fy
        if dx * dx + dy * dy < PRINT_REACH * PRINT_REACH:
            h += print_shape(dx, dy, ca, sa, depth, age, size)[0]
    kx, ky = PRINTS_KEEP_CLEAR[0]
    h -= STANCE[0] * math.exp(-((x - kx) ** 2 + (y - ky) ** 2) / (2 * STANCE[1] ** 2))
    return -trodden_in(h)


# the prints are drawn into two pictures over this stretch of ground (see print_maps): the place of its
# corner, metres per pixel, and its width and height in pixels
PRINT_MAP = (-3.0, -1.6, 0.005, 1200, 1240)


def print_maps():
    """Draws the boot prints into two pictures for the snow material, at 5 mm where the terrain's grid is
    4 cm: their height (as footprints gives it, softened by a centimetre or so), which the material turns into
    a light bump that keeps their outlines clean between the grid's points, and how hard boots have packed the
    snow of their floors, an old print's less. Packed snow is darker and bluer than the loose snow round it,
    which shows the prints even where the dusk light is too flat to bring out their shape. Blender only: the
    Unity export takes neither picture, so there the prints show by the terrain's shape alone."""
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
    height = np.zeros((h, w), np.float32)
    packed = np.zeros((h, w), np.float32)
    done = set()
    for cell in FOOTPRINTS.values():
        for p in cell:
            fx, fy, ca, sa, depth, age, size = p
            if p in done:
                continue
            done.add(p)
            i0, i1 = max(0, int((fx - PRINT_REACH - x0) / step)), min(w, int((fx + PRINT_REACH - x0) / step) + 2)
            j0, j1 = max(0, int((fy - PRINT_REACH - y0) / step)), min(h, int((fy + PRINT_REACH - y0) / step) + 2)
            if i0 >= i1 or j0 >= j1:
                continue
            dx, dy = np.meshgrid(x0 + (np.arange(i0, i1) + 0.5) * step - fx, y0 + (np.arange(j0, j1) + 0.5) * step - fy)
            near = dx * dx + dy * dy < PRINT_REACH * PRINT_REACH
            hh, r = print_shape(dx, dy, ca, sa, depth, age, size)
            box = (slice(j0, j1), slice(i0, i1))
            height[box] += np.where(near, hh, 0.0)
            # drifting snow fills an old print's floor with loose snow again
            floor = (1.0 - 0.5 * age) * 0.9 * ramp(1.0, 0.25, r)
            np.maximum(packed[box], np.where(near & (r < 1.0), floor, 0.0), out=packed[box])
    pictures = []
    for name, values in (("PrintHeight", soften(soften(trodden_in(height)))), ("PrintPacked", packed)):
        picture = bpy.data.images.new(name, w, h, alpha=False, float_buffer=True, is_data=True)
        px = np.ones((h, w, 4), np.float32)
        px[..., :3] = values[..., None]
        picture.pixels.foreach_set(px.ravel())
        # packed into the .blend (as OpenEXR, every value kept), so a saved scene keeps its prints: an image made
        # here and left unpacked comes back blank when the scene is opened again (render_views.py, the probes)
        picture.pack()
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


def woodpile_shade(x, y):
    """0..1: the snow in front of the woodpile's near end, at the bottom left of the hero shot (the terrain's
    "shade" attribute). The stack stands between it and the moon and much of the sky, but the bright snow all
    round lights a shadow on snow back up, so the render alone leaves it as pale as open snow: the snow there
    is darkened instead. The woodpile's cut face runs from (-3.13, -0.15) along (0.556, 0.831), as main()
    places it."""
    u, v = x + 3.13, y + 0.15
    out = 0.831 * u - 0.556 * v
    along = 0.556 * u + 0.831 * v
    return smoothstep(-0.6, -0.3, out) * smoothstep(1.7, 1.2, out) * smoothstep(1.35, 1.0, along)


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


def near_snow(x, y):
    """0..1: the snow the hero camera sees close up, from the woodpile across to the ice and up to the ford."""
    return smoothstep(-2.4, -1.4, y) * smoothstep(6.5, 5.5, y) * smoothstep(-4.8, -3.8, x) * smoothstep(5.8, 4.8, x)


def ford_path(x, y):
    """0..1: how much a point lies on the trodden path up to the stepping stones (FORD_PATH), or on the one from the
    stones beyond the bridge up the village spit (SPIT_PATH)."""
    best = 9.0
    if FORD_PATH[0][1] - 0.6 <= y <= FORD_PATH[-1][1] + 0.6:
        best = line_distance(x, y, FORD_PATH)
    xs, ys = [p[0] for p in SPIT_PATH], [p[1] for p in SPIT_PATH]
    if min(xs) - 0.7 <= x <= max(xs) + 0.7 and min(ys) - 0.7 <= y <= max(ys) + 0.7:
        best = min(best, line_distance(x, y, SPIT_PATH))
    if best >= 9.0:
        return 0.0
    return smoothstep(0.55, 0.3, best + 0.08 * noise.noise(Vector((x * 1.7, y * 1.7, 6.1))))


def snow_relief(x, y):
    """Wind-packed snow near the ford. Where the hero camera sees it close up it is trodden smooth: broad soft
    swells, the path to the ford packed down a little below the snow beside it, and the prints of boots.
    Further off, where nobody walks, the wind has cut its crust into ridges and small lumps."""
    n1 = noise.noise(Vector((x * 1.1, y * 1.1, 2.2)))
    n2 = noise.noise(Vector((x * 2.7, y * 2.7, 3.1)))
    near = near_snow(x, y)
    crust = 0.05 * (1.0 - abs(n2)) + 0.02 * noise.noise(Vector((x * 6.5, y * 6.5, 5.3)))
    packed = 0.04 + 0.025 * n2              # as high as the crust on the whole, without its edges
    return (0.085 * n1 + crust * (1.0 - near) + packed * near - 0.03 * ford_path(x, y) - footprints(x, y)
            - 0.05 * bare_earth(x, y) + stone_mound(x, y) + bank_mound(x, y))


def smoothstep(a, b, x):
    if a == b:
        return 1.0 if x >= b else 0.0
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


# The terrain is built in tiles, so that a view draws only the ground near it and Unity gets a collider for each
# tile: tiles of about 32 m over the zone square and 40 m round it (TILE_X, TILE_Y), and round those a coarse
# skirt of tiles about 96 m across (SKIRT_X, SKIRT_Y) that runs out some 330 m from the middle of the valley
# and climbs into the mountains round it. The tile under the hero camera's near ground (HERO_TILE) keeps the
# old terrain's grid lines exactly: 4 cm where the boot prints are, 12 cm round the ford (and adds lines about
# 6 cm apart across the path up the village spit, for its prints). Where tiles of different grids meet, both take
# every point that either has on the seam, so they share all the points of their seams and nothing can open
# between them; and each point's normal is taken from the faces of all the tiles round it, so no seam shows in
# the shading either.
TILE_X = (-114.0, -80.0, -47.0, -14.0, 18.04, 50.0, 82.0, 114.0, 140.0, 166.0)
TILE_Y = (-122.0, -94.0, -66.0, -38.0, -8.0, 26.2, 58.0, 90.0, 124.0, 158.0)
SKIRT_X = (-306.0, -210.0, -114.0, -21.0, 72.0, 166.0, 262.0, 358.0)
SKIRT_Y = (-314.0, -218.0, -122.0, -29.0, 65.0, 158.0, 254.0, 350.0)
HERO_TILE = (-14.0, 18.04, -8.0, 26.2)
# the rock comes up through the snow in crags where the ground is steeper than this many degrees, give or take a
# few; and the ground between the crags is itself bare rock only where it is BARE_SLOPE degrees steeper still (a
# slope of forty degrees holds its snow round the crags, and only the cliffs are bare)
ROCK_SLOPE = 38.0
BARE_SLOPE = 14.0


def hero_grid():
    """The old terrain's grid lines within HERO_TILE (finest where the hero camera sees trodden snow close up),
    and lines about 6 cm apart across the path up the village spit (SPIT_PATH), so that its prints keep their shape;
    they halve and quarter the old lines there."""
    x0, x1, y0, y1 = HERO_TILE
    xs = sorted(set([round(-80 + i * 1.6, 3) for i in range(101)] + [round(-14 + i * 0.12, 3) for i in range(268)]
                    + [round(-3.6 + i * 0.04, 3) for i in range(171)] + [round(3.26 + i * 0.06, 3) for i in range(36)]))
    ys = sorted(set([round(-25 + i * 1.6, 3) for i in range(141)] + [round(-8 + i * 0.12, 3) for i in range(160)]
                    + [round(11.2 + i * 0.25, 3) for i in range(60)] + [round(-1.0 + i * 0.06, 3) for i in range(10)]
                    + [round(-0.4 + i * 0.04, 3) for i in range(86)] + [round(3.06 + i * 0.06, 3) for i in range(77)]
                    + [round(10.48 + i * 0.06, 3) for i in range(12)] + [round(11.2 + i * 0.0625, 3) for i in range(20)]))
    return [x for x in xs if x0 <= x <= x1], [y for y in ys if y0 <= y <= y1]


def tile_lines(a, b, step):
    """Grid lines from a to b, ends included, about step apart."""
    n = max(3, int(math.ceil((b - a) / step - 1e-6)))
    return [round(a + (b - a) * i / n, 3) for i in range(n)] + [b]


def tile_step(x0, x1, y0, y1):
    """The grid of an inner tile: 0.8 m round the hero tile, 1 m where one walks (inside the boundary, and along
    the road on past the gate), 1.6 m on the slopes and ridges beyond."""
    hx0, hx1, hy0, hy1 = HERO_TILE
    if x0 <= hx1 and x1 >= hx0 and y0 <= hy1 and y1 >= hy0:
        return 0.8
    for i in range(9):
        for j in range(9):
            if _RIM_INDEX.query(x0 + (x1 - x0) * i / 8.0, y0 + (y1 - y0) * j / 8.0)[0] > -4.0:
                return 1.0
    return 1.6


def terrain_tiles():
    """(name, x0, x1, y0, y1, grid lines in x, grid lines in y) for every tile, the inner tiles first."""
    tiles = []
    for i in range(len(TILE_X) - 1):
        for j in range(len(TILE_Y) - 1):
            x0, x1, y0, y1 = TILE_X[i], TILE_X[i + 1], TILE_Y[j], TILE_Y[j + 1]
            if (x0, x1, y0, y1) == HERO_TILE:
                xs, ys = hero_grid()
            else:
                step = tile_step(x0, x1, y0, y1)
                xs, ys = tile_lines(x0, x1, step), tile_lines(y0, y1, step)
            tiles.append(("Terrain_%d_%d" % (i, j), x0, x1, y0, y1, xs, ys))
    n = len(SKIRT_X) - 1
    for i in range(n):
        for j in range(n):
            if 2 <= i <= n - 3 and 2 <= j <= n - 3:
                continue                    # the inner tiles' square
            x0, x1, y0, y1 = SKIRT_X[i], SKIRT_X[i + 1], SKIRT_Y[j], SKIRT_Y[j + 1]
            step = 3.0 if 1 <= i <= n - 2 and 1 <= j <= n - 2 else 6.0
            tiles.append(("TerrainSkirt_%d_%d" % (i, j), x0, x1, y0, y1, tile_lines(x0, x1, step),
                          tile_lines(y0, y1, step)))
    return tiles


def _strip(lower, upper):
    """Triangles between two rows of points that start and end at the same place: each row a list of
    (how far along, point), in order."""
    tris = []
    i = j = 0
    while i < len(lower) - 1 or j < len(upper) - 1:
        if j == len(upper) - 1 or (i < len(lower) - 1 and lower[i + 1][0] <= upper[j + 1][0]):
            tris.append((lower[i][1], lower[i + 1][1], upper[j][1]))
            i += 1
        else:
            tris.append((lower[i][1], upper[j + 1][1], upper[j][1]))
            j += 1
    return tris


def tile_faces(tile, seam_x, seam_y, vid):
    """A tile's faces: quads between its own grid lines inside, and round its edge triangles that take in every
    point of its seams (seam_x[x]: the y of every point on the line at x; seam_y likewise)."""
    _, x0, x1, y0, y1, xs, ys = tile
    W = [y for y in seam_x[x0] if y0 <= y <= y1]
    E = [y for y in seam_x[x1] if y0 <= y <= y1]
    S = [x for x in seam_y[y0] if x0 <= x <= x1]
    N = [x for x in seam_y[y1] if x0 <= x <= x1]
    xa, xb, ya, yb = xs[1], xs[-2], ys[1], ys[-2]
    faces = []
    for j in range(1, len(ys) - 2):
        for i in range(1, len(xs) - 2):
            faces.append((vid(xs[i], ys[j]), vid(xs[i + 1], ys[j]), vid(xs[i + 1], ys[j + 1]), vid(xs[i], ys[j + 1])))
    # the four sides: strips between the seam and the first grid line inside
    row, col = xs[1:-1], ys[1:-1]
    faces += _strip([(x, vid(x, y0)) for x in S if xa <= x <= xb], [(x, vid(x, ya)) for x in row])
    faces += _strip([(x, vid(x, yb)) for x in row], [(x, vid(x, y1)) for x in N if xa <= x <= xb])
    faces += _strip([(y, vid(x0, y)) for y in W if ya <= y <= yb], [(y, vid(xa, y)) for y in col])
    faces += _strip([(y, vid(xb, y)) for y in col], [(y, vid(x1, y)) for y in E if ya <= y <= yb])
    # the corners: a fan from the corner of the inner grid round the seam points between its two sides
    for apex, path in (((xa, ya), [(x0, y) for y in reversed(W) if y <= ya] + [(x, y0) for x in S if x0 < x <= xa]),
                       ((xb, ya), [(x, y0) for x in S if x >= xb] + [(x1, y) for y in E if y0 < y <= ya]),
                       ((xb, yb), [(x1, y) for y in E if y >= yb] + [(x, y1) for x in reversed(N) if xb <= x < x1]),
                       ((xa, yb), [(x, y1) for x in reversed(N) if x <= xa] + [(x0, y) for y in reversed(W) if yb <= y < y1])):
        a = vid(*apex)
        for p, q in zip(path[:-1], path[1:]):
            faces.append((a, vid(*p), vid(*q)))
    return faces


def rock_fields(x, y, z, up):
    """(crags, bare): above 0 where the rock comes up through the snow in crags (build_crags), and where the
    ground between them is bare rock, too steep for the snow to lie (up: the upward part of the ground's normal
    there). Only out on the slopes and ridges beyond the boundary: the steep rim along the boundary itself is
    drifted snow, as are the lowest few metres over the water and everything under it. The limit wanders with the
    noise, in broad sweeps and in smaller patches, so that the rock shows through the snow in ragged bands; and it
    steps with the height, so that on the steeper slopes the snow lies along ledges across the rock. Smooth
    fields, so the lines between rock and snow (where they are 0) can be drawn through the faces rather than round
    them; the bare rock lies within the crags."""
    c = Vector((x, y, 31.0))
    ledge = math.sin(z * 0.85 + 2.5 * noise.noise(c * 0.025))
    limit = ROCK_SLOPE + 4.0 * noise.noise(c * 0.06) + 2.5 * noise.noise(c * 0.2) + 4.0 * ledge
    out = -_RIM_INDEX.query(x, y)[0] - 8.0 - 3.0 * noise.noise(c * 0.05)
    # and the lowest few metres over the water are drifted snow, piled against the foot of the rock
    rest = min(0.02 * out, 0.1 * (z - 2.8 - 1.2 * noise.noise(c * 0.08)))
    return (min(math.cos(math.radians(limit)) - up, rest),
            min(math.cos(math.radians(limit + BARE_SLOPE)) - up, rest))


def rock_field(x, y, z, up):
    """Above 0 where the rock comes up through the snow in crags (rock_fields)."""
    return rock_fields(x, y, z, up)[0]


def _rock_pieces(face, r, cut):
    """A face cut along the line where the rock field r (by point) is 0: [(points, is rock)]. cut(a, b) gives
    the point where that line crosses the edge from a to b, the same for both faces along the edge."""
    rock = [r[v] > 0.0 for v in face]
    if all(rock) or not any(rock):
        return [(face, rock[0])]
    pieces = []
    tris = [face] if len(face) == 3 else [(face[0], face[1], face[2]), (face[0], face[2], face[3])]
    for t in tris:
        k = [r[v] > 0.0 for v in t]
        if all(k) or not any(k):
            pieces.append((t, k[0]))
            continue
        for p, q, w in ((t[0], t[1], t[2]), (t[1], t[2], t[0]), (t[2], t[0], t[1])):
            if (r[p] > 0.0) != (r[q] > 0.0) and (r[p] > 0.0) != (r[w] > 0.0):
                pq, pw = cut(p, q), cut(p, w)
                pieces.append(((p, pq, pw), r[p] > 0.0))
                pieces.append(((pq, q, w, pw), r[p] <= 0.0))
                break
    return pieces


def build_terrain():
    import numpy as np
    uv_rng()                # as every object does, so the objects after it keep their tile versions
    tiles = terrain_tiles()
    seam_x, seam_y = {}, {}
    for _, x0, x1, y0, y1, xs, ys in tiles:
        for x in (x0, x1):
            seam_x.setdefault(x, set()).update(ys)
        for y in (y0, y1):
            seam_y.setdefault(y, set()).update(xs)
    seam_x = {k: sorted(v) for k, v in seam_x.items()}
    seam_y = {k: sorted(v) for k, v in seam_y.items()}
    index = {}
    coords = []

    def vid(x, y):
        k = index.get((x, y))
        if k is None:
            k = index[(x, y)] = len(coords)
            coords.append((x, y, ground_height(x, y)))
        return k

    tile_faces_all = []
    for tile in tiles:
        faces = []
        for f in tile_faces(tile, seam_x, seam_y, vid):
            # every face turned up (the seams' triangles come either way round)
            area = 0.0
            for a, b in zip(f, f[1:] + f[:1]):
                area += coords[a][0] * coords[b][1] - coords[b][0] * coords[a][1]
            faces.append(f if area > 0.0 else f[::-1])
        tile_faces_all.append(faces)
    # the normals of the whole terrain, so the tiles' shading runs on across their seams
    whole = bpy.data.meshes.new("TerrainWhole")
    whole.from_pydata(coords, [], [f for faces in tile_faces_all for f in faces])
    normals = np.zeros(len(coords) * 3, np.float32)
    whole.vertex_normals.foreach_get("vector", normals)
    normals = [tuple(n) for n in normals.reshape(-1, 3).tolist()]
    bpy.data.meshes.remove(whole)
    # where the rock shows: its two fields at every point (none on the hero tile, whose snow is as it was), and
    # the faces cut along their 0 lines, first the crags' and then the bare rock's within them; the points of the
    # cuts are shared by the faces (and tiles) on either side
    hx0, hx1, hy0, hy1 = HERO_TILE
    field, bare = [], []
    for (x, y, z), n in zip(coords, normals):
        if hx0 <= x <= hx1 and hy0 <= y <= hy1:
            field.append(-1.0)
            bare.append(-1.0)
        else:
            for f, v in zip((field, bare), rock_fields(x, y, z, n[2])):
                f.append(v if v != 0.0 else -1e-6)

    def cutter(along):
        """The cut along the 0 line of one field (field or bare): the point where it crosses the edge from a to
        b, the same for both faces along the edge, with both fields carried on to it."""
        cuts = {}

        def cut(a, b):
            key = (a, b) if a < b else (b, a)
            k = cuts.get(key)
            if k is None:
                t = along[key[0]] / (along[key[0]] - along[key[1]])
                pa, pb = coords[key[0]], coords[key[1]]
                na, nb = normals[key[0]], normals[key[1]]
                n = [na[i] + (nb[i] - na[i]) * t for i in range(3)]
                ln = math.sqrt(sum(c * c for c in n)) or 1.0
                k = cuts[key] = len(coords)
                coords.append(tuple(pa[i] + (pb[i] - pa[i]) * t for i in range(3)))
                normals.append(tuple(c / ln for c in n))
                for f in (field, bare):
                    v = 0.0 if f is along else f[key[0]] + (f[key[1]] - f[key[0]]) * t
                    f.append(v if v != 0.0 or f is along else -1e-6)
            return k
        return cut

    cut_crags, cut_bare = cutter(field), cutter(bare)
    x0p, y0p, step, w, h = PRINT_MAP
    made = []
    for tile, faces in zip(tiles, tile_faces_all):
        name = tile[0]
        # (points, crags, bare rock) for every piece
        pieces = []
        for f in faces:
            for piece, crags in _rock_pieces(f, field, cut_crags):
                if crags:
                    pieces += [(q, True, rock) for q, rock in _rock_pieces(piece, bare, cut_bare)]
                else:
                    pieces.append((piece, False, False))
        used = sorted({v for f, _, _ in pieces for v in f})
        local = {g: k for k, g in enumerate(used)}
        me = bpy.data.meshes.new(name)
        me.from_pydata([coords[g] for g in used], [], [tuple(local[g] for g in f) for f, _, _ in pieces])
        # which faces the crags stand on (build_crags), and which the forest keeps off (TerrainProbe)
        me.attributes.new("crag", "BOOLEAN", "FACE").data.foreach_set("value", [crags for _, crags, _ in pieces])
        mats, uvs = [], []
        for f, _, rock in pieces:
            mats.append(1 if rock else 0)
            p = [coords[g] for g in f]
            if not rock:
                for qx, qy, qz in p:
                    uvs += (qx / 3.0, qy / 3.0)
                continue
            nx = ny = 0.0
            for (ax, ay, az), (bx, by, bz) in zip(p, p[1:] + p[:1]):      # Newell's normal of the face
                nx += (ay - by) * (az + bz)
                ny += (az - bz) * (ax + bx)
            for qx, qy, qz in p:
                # the rock's picture laid on from the side the face looks to most
                uvs += (qy / 4.0, qz / 4.0) if abs(nx) >= abs(ny) else (qx / 4.0, qz / 4.0)
        me.materials.append(M["snow"])
        if any(mats):
            me.materials.append(M["crag"])
        me.polygons.foreach_set("material_index", mats)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs)
        if name == "Terrain_%d_%d" % (TILE_X.index(HERO_TILE[0]), TILE_Y.index(HERO_TILE[2])):
            # where the snow material draws the prints and the earth of the path, and darkens the snow in the
            # woodpile's shadow (Blender only: the Unity export takes no vertex attributes)
            layers = {k: me.attributes.new(k, "FLOAT", "POINT") for k in ("prints", "earth", "shade")}
            values = {k: [] for k in layers}
            for g in used:
                x, y, _ = coords[g]
                inside = x0p <= x <= x0p + w * step and y0p <= y <= y0p + h * step
                values["prints"].append(1.0 if inside else 0.0)
                values["earth"].append(path_earth(x, y) if inside else 0.0)
                values["shade"].append(woodpile_shade(x, y) if inside else 0.0)
            for k in layers:
                layers[k].data.foreach_set("value", values[k])
        me.shade_smooth()
        me.normals_split_custom_set_from_vertices([normals[g] for g in used])
        ob = bpy.data.objects.new(name, me)
        coll("Terrain").objects.link(ob)
        made.append(ob)
    hero = next(t for t in tiles if tuple(t[1:5]) == HERO_TILE)
    hero_far(bpy.data.objects[hero[0]])
    return made


# Unity draws the hero tile from a far lighter mesh where the game camera is more than this many metres from its
# middle: its fine grid carries the prints and the trodden snow, which no one sees from there
HERO_FAR_AT = 80.0
# the share of the hero tile's triangles that the far mesh keeps: enough that it stands nowhere more than a few
# centimetres off the tile, so that its banks and the river's bed keep their shape (Crest's depth cache of the
# river bed, which looks down on the whole zone, sees the far mesh too)
HERO_FAR_SHARE = 0.07


def hero_far(tile):
    """The hero tile as Unity draws it from far off (HERO_FAR_AT; a LODGroup of the tile's own, see
    export_unity.py; Blender always renders the tile itself): the tile's mesh cut down to HERO_FAR_SHARE of its
    triangles by collapsing the edges whose loss changes its shape least, so that the prints go first and the
    banks and the river's bed keep their shape. The points round its edge stay as they are, with their normals,
    so that it meets its neighbours where the tile does. A mesh of no object, kept on the tile's mesh (far_mesh,
    far_at), so that nothing but the Unity export and tricount.py sees it."""
    me = tile.data
    bm = bmesh.new()
    bm.from_mesh(me)
    edge = {v.index for v in bm.verts if v.is_boundary}
    bm.free()
    normal = {loop.vertex_index: tuple(n.vector) for loop, n in zip(me.loops, me.corner_normals)}
    keep = {tuple(me.vertices[i].co): normal[i] for i in edge}
    # Blender's Decimate on a stand-in object: it collapses no edge that has a point of weight 0, as the edge's
    # points have (they are left out of the group)
    stand = bpy.data.objects.new(me.name + "_Decimate", me.copy())
    bpy.context.scene.collection.objects.link(stand)
    inside = stand.vertex_groups.new(name="inside")
    inside.add([i for i in range(len(me.vertices)) if i not in edge], 1.0, "REPLACE")
    mod = stand.modifiers.new("Decimate", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = HERO_FAR_SHARE
    mod.vertex_group = inside.name
    mod.use_collapse_triangulate = True
    far = bpy.data.meshes.new_from_object(stand.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    copy = stand.data
    bpy.data.objects.remove(stand)
    bpy.data.meshes.remove(copy)
    far.name = me.name + "_Far"
    far.uv_layers.active.data.foreach_set("uv", [c / 3.0 for loop in far.loops
                                                 for c in far.vertices[loop.vertex_index].co[:2]])
    kept = sum(tuple(v.co) in keep for v in far.vertices)
    far.normals_split_custom_set_from_vertices([keep.get(tuple(v.co), tuple(v.normal)) for v in far.vertices])
    far.use_fake_user = True
    me["far_mesh"] = far.name
    me["far_at"] = HERO_FAR_AT
    print("hero tile: %d triangles, %d from beyond %.0f m (all %d points of its edge kept: %s)" % (
        sum(len(p.vertices) - 2 for p in me.polygons), sum(len(p.vertices) - 2 for p in far.polygons), HERO_FAR_AT,
        len(edge), kept == len(edge)))


def terrain_objects():
    """The terrain's tiles in the scene as built."""
    return [ob for ob in bpy.data.objects if ob.name.startswith("Terrain") and ob.type == "MESH"]


# ============================================================== crags
# The rock of the steep slopes (rock_fields) broken into blocks, so that it reads as rock and not as a smooth grey
# plate: ledges that step up the slope, each a block with a face of granite standing nearly upright towards the
# valley, its two sides, and a top on which the snow lies, rounded over the block's edge so that it shows from
# below as well as from above. The blocks stand beside and above one another with their faces out of line and
# leaning back a little, as the rock splits along its joints. On the gentler slopes they stand up out of the snow,
# fewer and more turned, the snow drifted round their feet; on the cliffs they stand close, the cliff's own bare
# rock showing in the clefts between them, and where a cliff ends at the top the blocks stand taller and narrower
# with broken tops, so its skyline is broken. They are small near the boundary, where they are seen close, and
# larger further out. One object for each terrain tile they stand on (Crags_*), in the Terrain collection, so that
# they collide and are stood on like the ground, but named apart from the tiles, so that terrain_height does not
# take their tops for the ground.
CRAG_SEED = 23


def crag_size(d):
    """How big the blocks are d metres outside the boundary."""
    return 2.2 if d < 30.0 else (3.0 if d < 70.0 else (4.5 if d < 140.0 else (6.5 if d < 220.0 else 8.5)))


def build_crags():
    # the forest's trees, by the 8 m square they stand in: a block keeps clear of their trunks, and stays under
    # their crowns
    trees = {}
    for ob in coll("Forest").objects:
        if "trunk" in ob:
            key = (int(math.floor(ob.location.x / 8.0)), int(math.floor(ob.location.y / 8.0)))
            trees.setdefault(key, []).append((ob.location.x, ob.location.y, ob.location.z, ob["trunk"],
                                              0.22 * ob.dimensions.z + 0.5))

    def clear_of_trees(p, out, side, front, back, hw, top):
        """Whether a block keeps clear of every trunk (its footprint reaching front metres out of the slope from p,
        back metres into it and hw to either side) and, within the crown of a tree, stays under it (its top, at
        height top, no more than 1.3 m over the tree's foot)."""
        kx, ky = int(math.floor(p.x / 8.0)), int(math.floor(p.y / 8.0))
        span = int(math.ceil((max(front, back, hw) + 6.0) / 8.0))
        for i in range(kx - span, kx + span + 1):
            for j in range(ky - span, ky + span + 1):
                for tx, ty, tz, r, crown in trees.get((i, j), ()):
                    dx, dy = tx - p.x, ty - p.y
                    f, s = dx * out.x + dy * out.y, dx * side.x + dy * side.y
                    gap = math.hypot(max(-back - f, 0.0, f - front), max(abs(s) - hw, 0.0)) - r
                    if gap < 0.4 or (gap < crown and top > tz + 1.3):
                        return False
        return True

    def rock_at(x, y, step):
        """The crags' field at a point, as build_terrain has it there (the slope from the ground's own heights)."""
        hx = (ground_height(x + step, y) - ground_height(x - step, y)) / (2.0 * step)
        hy = (ground_height(x, y + step) - ground_height(x, y - step)) / (2.0 * step)
        return rock_field(x, y, ground_height(x, y), 1.0 / math.sqrt(1.0 + hx * hx + hy * hy))

    def toward(a, b, d):
        """The point d metres from a towards b, but no further than a little under half the way."""
        v = b - a
        return a + v * min(d / max(v.length, 1e-6), 0.45)

    count = 0
    tris = 0
    up = Vector((0.0, 0.0, 1.0))
    with uv_detour(6):
        # the blocks stand on the terrain's faces of rock, as many to a face as its area holds (fewer on the
        # gentler slopes), so a steep wall gets as many as a slope of the same size
        for t, tile in enumerate(sorted(terrain_objects(), key=lambda o: o.name)):
            me = tile.data
            crag = [False] * len(me.polygons)
            me.attributes["crag"].data.foreach_get("value", crag)
            if not any(crag):
                continue
            x0, x1 = min(v.co.x for v in me.vertices), max(v.co.x for v in me.vertices)
            y0, y1 = min(v.co.y for v in me.vertices), max(v.co.y for v in me.vertices)
            c = crag_size(-_RIM_INDEX.query(0.5 * (x0 + x1), 0.5 * (y0 + y1))[0])
            rng = random.Random(CRAG_SEED * 7919 + t)
            b = None
            for poly in me.polygons:
                if not crag[poly.index]:
                    continue
                n = poly.normal
                flat = math.hypot(n.x, n.y)
                if flat < 0.3 or n.z < 0.05:
                    continue
                grade = min(flat / n.z, 4.0)
                cliff = smoothstep(0.9, 1.5, grade)         # 0 on a slope of 42 degrees, 1 on a cliff of 56 and over
                k = int(poly.area / (c * c) * (0.55 + 0.45 * cliff) + rng.random())
                corners = [me.vertices[i].co for i in poly.vertices]
                for _ in range(k):
                    # a point on the face, and the block's own frame: out (down the face, a little turned, more on
                    # the gentler slopes), along the slope, and up
                    w0, w1 = rng.random(), rng.random()
                    if w0 + w1 > 1.0:
                        w0, w1 = 1.0 - w0, 1.0 - w1
                    r = rng.randrange(len(corners) - 2)          # one of the face's triangles
                    q0, q1, q2 = corners[0], corners[1 + r], corners[2 + r]
                    p = q0 + (q1 - q0) * w0 + (q2 - q0) * w1
                    turn = rng.uniform(-1.0, 1.0) * (0.45 - 0.2 * cliff)
                    ox, oy = n.x / flat, n.y / flat
                    out = Vector((ox * math.cos(turn) - oy * math.sin(turn), ox * math.sin(turn) + oy * math.cos(turn), 0.0))
                    side = Vector((-out.y, out.x, 0.0))
                    w = c * rng.uniform(0.6, 1.4)
                    h = c * rng.uniform(0.35, 0.9) * (0.75 + 0.25 * cliff)     # lower where it stands in the snow
                    pro = c * rng.uniform(0.0, 0.3)             # how far it stands proud of the slope
                    skew = c * rng.uniform(-0.12, 0.12)         # one end of its face standing out further than the other
                    taper = rng.uniform(0.7, 1.0)               # its back narrower than its face
                    lip = c * rng.uniform(0.1, 0.18)            # the snow rounding its top edge
                    lean = min(rng.uniform(0.04, 0.18), 0.25 / grade)
                    tilt_b, tilt_s = rng.uniform(-0.1, 0.1) * h, rng.uniform(-0.2, 0.2) * h     # its top aslant
                    jitter = [Vector((rng.uniform(-0.09, 0.09) * c, rng.uniform(-0.09, 0.09) * c,
                                      rng.uniform(-0.07, 0.07) * c)) for _ in range(8)]
                    # at the top of a cliff, where the slope above is snow again, a taller, narrower block with its
                    # top broken off aslant
                    if grade > 1.3 and rock_at(p.x - out.x * 1.1 * c, p.y - out.y * 1.1 * c, 0.5 * c) < 0.0:
                        h *= rng.uniform(1.4, 2.2)
                        w *= rng.uniform(0.6, 0.85)
                        tilt_s = rng.uniform(-0.3, 0.3) * h
                    back = h / grade + 0.25 * c + 0.4
                    sink = 0.5 + 0.45 * h + (pro + abs(skew)) * grade + 0.5 * w * abs(math.sin(turn)) * grade + 0.15 * c
                    hw = 0.5 * w
                    pl, pr = pro - skew, pro + skew
                    front = pro + abs(skew) + lean * (h + sink)
                    # on a cliff, a block whose foot would hang over the snow drifted at the cliff's foot is left out
                    if grade > 1.3 and rock_at(p.x + out.x * (front + 0.3), p.y + out.y * (front + 0.3), 0.5 * c) < 0.0:
                        continue
                    if not clear_of_trees(p, out, side, front, back, 1.05 * hw, p.z + h + abs(tilt_s) + abs(tilt_b)):
                        continue

                    def corner(f, s, u, j):
                        """A corner of the block, f out of the slope, s along it and u up from where it stands,
                        moved a little (jitter[j]), as the rock breaks."""
                        return p + out * f + side * s + up * u + jitter[j]

                    tfl, tfr = corner(pl, -hw, h - tilt_s, 0), corner(pr, hw, h + tilt_s, 1)
                    bfl = corner(pl + lean * (h + sink), -hw * 1.05, -sink, 2)
                    bfr = corner(pr + lean * (h + sink), hw * 1.05, -sink, 3)
                    tbl = corner(-back, -hw * taper, h - tilt_s + tilt_b, 4)
                    tbr = corner(-back, hw * taper, h + tilt_s + tilt_b, 5)
                    bbl, bbr = corner(-back, -hw * 1.05 * taper, -sink, 6), corner(-back, hw * 1.05 * taper, -sink, 7)
                    # the snow's edge: down the face, and back on the top
                    lfl, lfr = toward(tfl, bfl, lip), toward(tfr, bfr, lip)
                    ufl, ufr = toward(tfl, tbl, lip), toward(tfr, tbr, lip)
                    if b is None:
                        b = Builder()
                    faces = [((bfl, bfr, lfr, lfl), out, "crag"), ((lfl, lfr, ufr, ufl), out + up, "snow"),
                             ((ufl, ufr, tbr, tbl), up, "snow"),
                             ((bbl, bfl, lfl, ufl, tbl), -side, "crag"), ((bfr, bbr, tbr, ufr, lfr), side, "crag")]
                    # the back stays in the slope, unless the ground behind falls away (the top of a bluff)
                    if min(ground_height(q.x, q.y) - q.z for q in (tbl, tbr)) < 0.3:
                        faces.append(((bbr, bbl, tbl, tbr), -out, "crag"))
                    for pts, want, mat in faces:
                        normal = Vector((0.0, 0.0, 0.0))
                        for q, q2 in zip(pts[1:], pts[2:]):
                            normal += (q - pts[0]).cross(q2 - pts[0])
                        if normal.dot(want) < 0.0:
                            pts = pts[::-1]
                        f = b.bm.faces.new([b.bm.verts.new(q) for q in pts])
                        f.material_index = b.mi(M[mat])
                        for loop, q in zip(f.loops, pts):
                            if mat == "snow":
                                loop[b.uv].uv = (q.x / 3.0, q.y / 3.0)
                            else:
                                # the rock's picture laid on from the side the face looks to most, as on the
                                # terrain's rock
                                loop[b.uv].uv = (q.y / 4.0, q.z / 4.0) if abs(normal.x) >= abs(normal.y) else (q.x / 4.0, q.z / 4.0)
                        tris += len(pts) - 2
                    count += 1
            if b is not None:
                b.finish("Crags" + tile.name[len("Terrain"):], "Terrain", smooth=False)
    print("crags: %d blocks, %d triangles" % (count, tris))


# the water's sheet is built from cells this many metres square
WATER_CELL = 2.0
# and reaches this far in under the banks, so no gap can open at the shore
WATER_UNDER = 2.0


def build_water():
    """The water: a flat sheet at z -0.05 over the lake, the creek, the river and its gorge, out to WATER_UNDER
    metres in under their banks, and over any hollow of the ground below the water's level. Built row by row
    from cells WATER_CELL square: each run of wet cells in a row is one long quad. It ends a few metres inside
    the skirt's edge, where the gorge has long since turned out of sight."""
    b = Builder()
    mi = b.mi(M["water"])
    c = WATER_CELL
    x_lo, x_hi = -96.0, SKIRT_X[-1] - 4.0
    y_lo, y_hi = -140.0, 70.0
    nx, ny = int((x_hi - x_lo) / c), int((y_hi - y_lo) / c)
    reach = WATER_UNDER + c * 0.71           # from a cell's middle to its corners

    def wet(x, y):
        e, n, _ = shores(x, y)
        return max(e, n) < reach or ground_height(x, y) < -0.02

    for j in range(ny):
        ya, yb = y_lo + j * c, y_lo + (j + 1) * c
        runs = []
        start = None
        for i in range(nx + 1):
            on = i < nx and wet(x_lo + (i + 0.5) * c, ya + 0.5 * c)
            if on and start is None:
                start = i
            elif not on and start is not None:
                runs.append((start, i))
                start = None
        for i0, i1 in runs:
            xa, xb = x_lo + i0 * c, x_lo + i1 * c
            f = b.bm.faces.new([b.bm.verts.new(p) for p in ((xa, ya, -0.05), (xb, ya, -0.05), (xb, yb, -0.05),
                                                           (xa, yb, -0.05))])
            f.material_index = mi
            for loop in f.loops:
                co = loop.vert.co
                # the ripples' picture on a square tile of 4 m: they are as long as they are wide, so nothing
                # draws out into streaks that run one way whatever the camera; the columns of light the lamps leave
                # on the pool are their own reflections, drawn out towards whoever looks
                loop[b.uv].uv = (co.x / 4.0, co.y / 4.0)
    return b.finish("RiverWater", "Terrain", smooth=False)


# the quarters of rapids_foam.png: the foam pouring out from under the bridge's deck, the churned water below the
# crib and the stones, and two of standing waves
FOAM_POURING, FOAM_CHURNED, FOAM_WAVES = 0, 1, (2, 3)
# the line of the stepping stones, as (direction across it, pointing downstream) . (x, y) = RAPIDS_FROM: the
# water turns from a mirror to broken water over a few metres below it
RAPIDS_ACROSS = (0.79, -0.61)
RAPIDS_FROM = -1.1


def build_rapids():
    """Patches of white water lying on the river at the ford, placed in the world: the current runs across the ford
    band (RAPIDS_ACROSS points downstream), and the water breaks behind everything that stands in it on the riffle
    (the stepping stones, the crib, the prop, the stumps and the old post by the spit, the boulders that break the
    surface) and where it pours off the riffle's downstream edge into the deep channel. Each patch is a quad on
    the water, drawn out along the current, and shows one quarter of the foam picture, which fades out to a
    ragged edge inside its quarter."""
    b = Builder()
    mi = b.mi(M["foam"])
    rng = random.Random(17)
    down = Vector((RAPIDS_ACROSS[0], RAPIDS_ACROSS[1], 0.0)).normalized()
    side = Vector((-down.y, down.x, 0.0))
    patches = []                # (middle, length along the current, width across it)

    def behind(x, y, size, part, stretch=2.0):
        """The broken water in the lee of a thing size metres across that stands in the current at (x, y), showing
        that quarter of the foam picture."""
        length = size * stretch * rng.uniform(0.8, 1.2)
        mid = Vector((x, y, 0.0)) + down * (size * 0.4 + length * 0.35) + side * (size * rng.uniform(-0.1, 0.1))
        patches.append((mid, length, size * rng.uniform(1.0, 1.3), part))

    for x, y, _top, wx, wy, _rot in ford_stones() + far_stones():
        behind(x, y, 0.5 * (wx + wy), FOAM_CHURNED)
    frame = bridge_frame()
    behind(frame["crib"].x, frame["crib"].y, 1.9, FOAM_CHURNED)
    behind(frame["prop"].x, frame["prop"].y, 0.35, FOAM_POURING, 3.0)
    logs = fallen_logs()
    for i, t in JAM_STUMPS:
        p = logs[i][0].lerp(logs[i][1], t)
        behind(p.x, p.y, 0.35, FOAM_POURING, 3.0)
    post = frame_point(0.835, 0.494, -0.05)             # the old post by the spit (build_bridge)
    behind(post.x, post.y, 0.3, FOAM_WAVES[0], 3.0)
    q = frame_point(0.607, 0.612, -0.05)                 # the boulder below the stepping stones (main)
    behind(q.x, q.y, 0.84, FOAM_CHURNED)
    for k, (x, y, z, s) in enumerate(jam_rocks()):
        if z + 0.6 * s > WATER_LEVEL:                    # the boulders that break the surface
            behind(x, y, 2.0 * s, FOAM_WAVES[k % 2])
    # the standing waves where the riffle's downstream edge drops into the deep channel, about 2 m below the band
    band = [Vector((x, y, 0.0)) for x, y in FORD_BAND]
    for p, p2 in zip(band[:-1], band[1:]):
        count = max(1, int((p2 - p).length / 1.6))
        for k in range(count):
            mid = p.lerp(p2, (k + rng.uniform(0.25, 0.75)) / count) + down * rng.uniform(1.8, 2.3)
            patches.append((mid, rng.uniform(1.0, 1.8), rng.uniform(0.9, 1.4), FOAM_WAVES[k % 2]))
    for mid, length, width, part in patches:
        if ground_height(mid.x, mid.y) > WATER_LEVEL - 0.12:      # on the bank or in its shallows
            continue
        u0, v0 = 0.5 * (part % 2), 0.5 - 0.5 * (part // 2)
        corners = [mid + down * (length * da) + side * (width * ds) for da, ds in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5),
                                                                                   (-0.5, 0.5))]
        f = b.bm.faces.new([b.bm.verts.new((p.x, p.y, WATER_LEVEL + 0.025)) for p in corners])
        f.material_index = mi
        for loop, (du, dv) in zip(f.loops, ((0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5))):
            loop[b.uv].uv = (u0 + du, v0 + dv)
    return b.finish("RapidsFoam", "Terrain", smooth=False)


# ============================================================== props near the camera
# the rune stone's outline as the reference shot shows it, in metres from the middle of its foot and seen from
# the hero camera: (height, left edge, the line the carved band follows up the face, right edge)
STONE_OUTLINE = ((-0.30, -0.62, -0.02, 0.56), (0.00, -0.58, 0.00, 0.56), (0.45, -0.51, 0.03, 0.585), (1.12, -0.44, 0.075, 0.59),
                 (1.77, -0.31, 0.115, 0.60), (2.14, -0.215, 0.14, 0.61), (2.41, -0.12, 0.158, 0.575),
                 (2.63, -0.02, 0.172, 0.535), (2.74, 0.12, 0.18, 0.50), (2.82, 0.23, 0.26, 0.46), (2.88, 0.31, 0.33, 0.42),
                 (2.92, 0.352, 0.36, 0.388))
STONE_BAND = (-0.05, 0.46, 0.06, 2.55)    # the carved band: its left edge from that line, width, lowest and highest point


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
    mi_moss = b.mi(M["runestonemoss"])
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
            # moss grows over the left part of the face, up to a ragged line short of the carved band, and on the
            # stone's left end
            c = f.calc_center_median()
            xl, xg, xr = stone_outline(c.z)
            ragged = 0.1 * noise.noise(Vector((c.x * 4.0, 1.7, c.z * 3.0)))
            mossy = c.x < xg + gap - 0.08 + ragged if front else c.x < (xl + xr) / 2
            f.material_index = mi_moss if mossy else mi_stone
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
    # a little snow has caught on the slanting shoulder, just under the point: two smooth drifts laid along the
    # slope, the one running on from the other, so that it reads as one soft cap and not as steps
    def shoulder(z):
        xl, _, xr = stone_outline(z)
        wd = min(1.0, max(0.12, (xr - xl) / 0.75))
        return Vector((xl + 0.06, 0.07 * wd, z + 0.012)), wd

    for k, (za, zb) in enumerate(((2.64, 2.8), (2.76, 2.92))):
        (pa, _), (pb, _), (_, wd) = shoulder(za), shoulder(zb), shoulder((za + zb) / 2)
        slope = math.atan2(pb.z - pa.z, pb.x - pa.x)
        vs = b.blob((0, 0, 0), ((pb - pa).length / 2 + 0.07, 0.13 * wd + 0.03, 0.035), M["snowcap"], subdiv=2, rough=0.12,
                    seed=60 + k, flat_bottom=True)
        bmesh.ops.transform(b.bm, matrix=Matrix.Translation((pa + pb) / 2) @ Matrix.Rotation(-slope, 4, "Y"), verts=vs)
    ob = b.finish("RuneStone", "Props")
    # the serpent band is cut into the dressed face by a displacement driven by the runes mask
    front = ob.vertex_groups.new(name="front")
    rock = ob.vertex_groups.new(name="rock")
    me = ob.data
    stone_slots = {i for i, m in enumerate(me.materials) if m in (M["runestone"], M["runestonemoss"])}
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
    """An iron arm let into the rune stone, and a storm lantern hanging by its ring from a hook under the arm.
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
    # the hook: a long shank down from under the scroll, and a turn at its foot that the lantern's ring hangs in
    h0 = hang - along * 0.05 - up * 0.015
    hook = [h0, h0 - up * 0.15]
    centre = h0 - up * 0.15 + side * 0.032
    for i in range(1, 10):
        a = math.pi * (1.0 + 1.25 * i / 9)
        hook.append(centre + side * 0.032 * math.cos(a) + up * 0.032 * math.sin(a))
    wire(b, hook, 0.011)
    low = min(hook, key=lambda p: p.z)
    axis = Vector((low.x, low.y, 0))
    # heights of the lantern's parts, measured down from the hook, as the reference shows them: a ring on the
    # hook, a finial and a vented chimney under it, a roof that flares out over the glass, and a round bowl
    z_ring = low.z - 0.012
    z_tip = low.z - 0.13
    z_chimney = low.z - 0.175
    z_roof = low.z - 0.30
    z_brim = low.z - 0.40
    z_glass = z_brim - 0.26
    z_foot = z_glass - 0.075

    def at(z, r=0.0, a=0.0):
        return axis + Vector((r * math.cos(a), r * math.sin(a), z))

    # the ring hangs across the hook, and the bail runs from it down to the brim on either side
    ring = [at(z_ring) + Vector((0, 0.022 * math.cos(a), 0.022 * math.sin(a))) for a in (math.pi * i / 5 for i in range(11))]
    wire(b, ring, 0.005, segs=4)
    arch = []
    for i in range(15):
        a = math.pi * i / 14
        arch.append(at(z_brim + 0.01) + side * 0.122 * math.cos(a) + up * (z_ring - 0.032 - z_brim) * math.sin(a) ** 0.6)
    wire(b, arch, 0.006, segs=5)
    # the finial, and the chimney with four vents, through which the flame shows
    b.blob(at(z_tip - 0.028), (0.016, 0.016, 0.018), M["iron"], subdiv=2, rough=0.0)
    b.cylinder(at(z_tip - 0.02), at(z_tip), 0.008, 0.002, segs=6, side=M["iron"])
    b.cylinder(at(z_chimney), at(z_chimney + 0.03), 0.064, 0.016, segs=12, side=M["iron"], cap=M["iron"])
    b.cylinder(at(z_roof), at(z_chimney), 0.06, 0.064, segs=12, side=M["iron"], cap=M["iron"])
    for i in range(4):
        a = 2 * math.pi * i / 4 + math.pi / 4
        b.box(at((z_roof + z_chimney) / 2, 0.056, a), (0.026, 0.024, 0.04), M["glass"], rot=(0, 0, a))
    # the roof: a bell from the chimney out to the brim, which stands out over the glass
    b.cylinder(at(z_brim + 0.04), at(z_roof), 0.104, 0.06, segs=12, side=M["iron"], cap=M["iron"])
    b.cylinder(at(z_brim + 0.005), at(z_brim + 0.04), 0.13, 0.104, segs=12, side=M["iron"])
    b.cylinder(at(z_brim - 0.012), at(z_brim + 0.005), 0.112, 0.13, segs=12, side=M["iron"], cap=M["iron"])
    # the glass: a barrel, with four upright bars and two bands round it
    mid = (z_brim + z_glass) / 2
    b.cylinder(at(z_glass), at(mid), 0.09, 0.1, segs=12, side=M["glass"], cap=None)
    b.cylinder(at(mid), at(z_brim - 0.012), 0.1, 0.09, segs=12, side=M["glass"], cap=None)
    for z in (z_glass + 0.07, z_brim - 0.08):
        wire(b, [at(z, 0.106, 2 * math.pi * i / 12) for i in range(13)], 0.0045, segs=4)
    for i in range(4):
        a = 2 * math.pi * i / 4 + math.pi / 4
        wire(b, [at(z_glass, 0.1, a), at(mid, 0.11, a), at(z_brim - 0.012, 0.1, a)], 0.006, segs=4)
    # the fount: a rim under the glass and a round bowl below it
    b.cylinder(at(z_glass - 0.015), at(z_glass), 0.112, 0.104, segs=12, side=M["iron"], cap=M["iron"])
    b.cylinder(at(z_glass - 0.045), at(z_glass - 0.015), 0.095, 0.112, segs=12, side=M["iron"])
    b.cylinder(at(z_foot), at(z_glass - 0.045), 0.03, 0.095, segs=12, side=M["iron"], cap=M["iron"])
    # burner and flame
    b.cylinder(at(z_glass), at(z_glass + 0.05), 0.024, segs=8, side=M["iron"], cap=M["iron"])
    b.blob(at(z_glass + 0.115), (0.02, 0.02, 0.05), M["flame"], subdiv=2, rough=0.05)
    ob = b.finish("Lantern", "Props")
    ob.visible_shadow = False  # the candle light must pass through the glass and the guards
    return ob, at(z_glass + 0.13)


def split_piece(b, centre, y0, y1, radius, kind, turn, rng):
    """One piece of firewood lying along local Y, its cut ends at y0 (the end the hero camera sees) and y1:
    a whole round of a log (kind 0), a half (1) or a quarter (2) split from a log of this radius, turned by
    turn about its length. centre is the middle of the piece's cut end at y = 0. The ends show the log's
    end grain from its own pith, so the bark rim of the picture runs round the curved side and the split
    faces cut across the rings; the curved side is bark and the split faces are bare wood."""
    span = (2 * math.pi, math.pi, math.pi / 2)[kind]
    arc = (12, 7, 4)[kind]
    pts = []                                    # the outline of the end, relative to the log's pith
    for i in range(arc if kind == 0 else arc + 1):
        a = turn + span * i / arc
        rr = radius * rng.uniform(0.94, 1.04)
        pts.append((rr * math.cos(a), rr * math.sin(a), True))
    if kind == 2:
        pts.append((0.0, 0.0, False))           # a quarter: the corner at the pith
    xs = [p[0] for p in pts]
    zs = [p[1] for p in pts]
    mid = ((max(xs) + min(xs)) / 2, (max(zs) + min(zs)) / 2)
    pith = Vector(centre) - Vector((mid[0], 0.0, mid[1]))
    sag = Vector((rng.uniform(-0.015, 0.015), 0.0, rng.uniform(-0.01, 0.01)))     # the far end lies a little off
    front = [b.bm.verts.new(pith + Vector((x, y0, z))) for x, z, _ in pts]
    back = [b.bm.verts.new(pith + sag + Vector((x, y1, z))) for x, z, _ in pts]
    pick = uv_rng()
    ou, ov = float(pick.randrange(64)), float(pick.randrange(64))
    spin = pick.uniform(0, 2 * math.pi)
    ends = b.mi(M["woodend"])
    for ring, flip in ((front, False), (back, True)):
        f = b.bm.faces.new(list(reversed(ring)) if flip else ring)
        f.material_index = ends
        f.smooth = False
        for loop, (x, z, _) in zip(f.loops, list(reversed(pts)) if flip else pts):
            a = math.atan2(z, x) + spin
            d = 0.495 * math.hypot(x, z) / radius      # the outline reaches the picture's bark ring
            loop[b.uv].uv = (ou + 0.5 + d * math.cos(a), ov + 0.5 + d * math.sin(a))
    bark, bare = b.mi(M["firewood"]), b.mi(M["woodend"])
    u = 0.0
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        curved = pts[i][2] and pts[j][2] and not (kind == 1 and j == 0)
        f = b.bm.faces.new((front[i], front[j], back[j], back[i]))
        f.material_index = bark if curved else bare
        step = math.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
        for loop, (uu, vv) in zip(f.loops, ((u, y0), (u + step, y0), (u + step, y1), (u, y1))):
            if curved:
                loop[b.uv].uv = (ou + uu / 0.4, ov + vv / 0.4)
            else:
                # split wood: the pale rings of the end grain, drawn out along the piece
                loop[b.uv].uv = (ou + 0.3 + 0.4 * (uu - u) / max(step, 1e-6), ov + 0.45 + 0.1 * (vv - y0) / (y1 - y0))
        u += step


def build_woodpile(origin, rows=5, cols=14, length=0.5, r=0.085):
    """A stack of split firewood under snow. The pieces lie along local Y with their cut ends at y = 0, the side
    the hero camera sees: halves and quarters split from logs of every size, and a few whole rounds, each end
    pale wood ringed with bark, in rows that never quite line up. On top lies a thick, lumpy cap of snow that
    hangs over the front, and a little snow has caught on the ends of the pieces."""
    b = Builder()
    o = Vector(origin)
    rng = random.Random(3)
    tops = []
    for k in range(rows):
        n = cols - (k % 2)
        for i in range(n):
            if k == rows - 1 and (i >= n - 2 or rng.random() < 0.15):
                continue                # the top row stops short of the far end, and has gaps where pieces were taken
            x = (i + 0.5 + (k % 2) * 0.5) * 2 * r + rng.uniform(-0.015, 0.015)
            z = r + k * 2 * r * 0.86 + rng.uniform(-0.012, 0.012)
            kind = rng.choice((0, 1, 1, 1, 2, 2, 2))
            # each piece about fills its place in the stack, so the camera sees a wall of cut ends with dark
            # cracks between them, and not the pieces' sides through gaps
            radius = r * (rng.uniform(0.95, 1.08), rng.uniform(1.35, 1.55), rng.uniform(1.85, 2.1))[kind]
            # the split faces of a half lie flat or stand up; a quarter shows its bark above or below
            turn = rng.choice((0.0, math.pi / 2, math.pi, 1.5 * math.pi)) + rng.uniform(-0.35, 0.35)
            y0 = rng.uniform(-0.04, 0.025)
            split_piece(b, o + Vector((x, 0.0, z)), y0, length + rng.uniform(-0.06, 0.06), radius, kind, turn, rng)
            if rng.random() < 0.15:
                tops.append((x, y0, z + r * 0.8))
    bmesh.ops.recalc_face_normals(b.bm, faces=b.bm.faces)
    # snow caught on the ends of a few pieces, as the reference shows it
    for x, y0, z in tops:
        b.blob(o + Vector((x, y0 + 0.03, z)), (r * rng.uniform(0.5, 0.9), 0.05, r * 0.3), M["snowcap"], subdiv=1, rough=0.3,
               seed=rng.randint(0, 999), flat_bottom=True)
    # the cap: pillows of snow along the top, the front ones hanging over the cut ends, with dark clefts between
    # them. As in the reference it lies deepest over the near half, a third of a metre, and thins out towards
    # the far end, where the top row stops short and the pieces of the row below show under a little snow
    w = cols * 2 * r
    top = r + (rows - 1) * 2 * r * 0.86 + r
    lumps = 11
    for i in range(lumps):
        u = (i + 0.5) / lumps
        if u < (cols - 2) / cols:
            z, depth = top, 0.34 - 0.75 * max(0.0, u - 0.55)
        else:
            z, depth = top - 2 * r * 0.86, 0.05
        grow = depth / 0.34
        for j, yc in enumerate((0.12, 0.45, 0.8)):
            b.blob(o + Vector((w * (i + 0.5 + 0.35 * ((j % 2) - 0.5) + rng.uniform(-0.25, 0.25)) / lumps, length * yc, z - 0.03)),
                   (w / lumps * rng.uniform(0.5, 0.7) * (0.85 + 0.35 * grow), length * rng.uniform(0.16, 0.21) * (0.9 + 0.2 * grow),
                    depth * rng.uniform(0.55, 1.0)),
                   M["snowcap"], subdiv=3, rough=0.4, seed=40 + i * 3 + j, flat_bottom=True)
    b.blob(o + Vector((w + 0.1, length * 0.5, 0.0)), (0.24, length * 0.55, 0.16), M["snowcap"], subdiv=3, rough=0.3, seed=50,
           flat_bottom=True)
    return b.finish("Woodpile", "Props")


def build_fence(points, height=1.15, seed=0, rails=(0.2, 0.39, 0.58, 0.77, 0.96), post=1.0, snow=(0.06, 0.035),
                thick=0.055, wood="bark"):
    """A rough rail fence of barked poles. rails: the heights of the rails at the posts, as parts of the fence's
    height. Every rail is a pole of its own, thinner at one end, that lies askew and sags between the posts,
    and in most bays one more pole runs across the others from low to high. post: how far the posts stand
    above the fence's height. snow: half width and thickness of the snow on the rails: the wind has cleared
    most of it, and it lies in short patches on the upper rails. thick: the radius of the stoutest rail.
    wood: what the rails are made of."""
    b = Builder()
    rng = random.Random(seed)
    pts = [Vector(p) for p in points]
    up = Vector((0, 0, 1))
    for p in pts:
        top = p + Vector((rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), height * post + rng.uniform(-0.12, 0.1)))
        b.cylinder(p + Vector((0, 0, -0.3)), top, 0.07, 0.05, segs=8, side=M["bark"], cap=M["logend"], tile=0.6)
        b.blob(top + Vector((0, 0, 0.03)), (0.08, 0.08, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=rng.randint(0, 99))
    for a, c in zip(pts[:-1], pts[1:]):
        d = (c - a).normalized()
        across = Vector((-d.y, d.x, 0))
        poles = [(h + rng.uniform(-0.04, 0.04), h + rng.uniform(-0.12, 0.12), True) for h in rails]
        if rng.random() < 0.8:
            lo, hi = min(rails) + rng.uniform(0.0, 0.1), max(rails) - rng.uniform(0.0, 0.15)
            poles.append((lo, hi, False) if rng.random() < 0.5 else (hi, lo, False))
        for h0, h1, level in poles:
            # each pole lies a hand's breadth in front of the posts or behind them, and overshoots them
            off = across * rng.uniform(-0.09, 0.09)
            p0 = a + off - d * rng.uniform(0.08, 0.25) + up * (h0 * height)
            p1 = c + off + d * rng.uniform(0.08, 0.25) + up * (h1 * height)
            r0 = thick * rng.uniform(0.6, 1.0)
            rings = b.cylinder(p0, p1, r0, r0 * rng.uniform(0.65, 0.85), segs=6, side=M[wood], cap=M["logend"], tile=0.8,
                               jitter=0.2, seed=rng.randint(0, 999), rings=2)
            sag = rng.uniform(0.01, 0.05)
            for v in rings[1]:
                v.co.z -= sag
            if not level or max(h0, h1) < 0.55 or rng.random() < 0.3:
                continue
            for _ in range(rng.choice((1, 1, 2))):
                t = rng.uniform(0.15, 0.85)
                at = p0 + (p1 - p0) * t + up * (r0 * 0.8 - sag * math.sin(math.pi * t))
                vs = b.blob(Vector((0, 0, 0)), (rng.uniform(0.08, 0.25), snow[0], snow[1]), M["snowcap"], subdiv=2, rough=0.3,
                            seed=rng.randint(0, 99), flat_bottom=True, uv_off=b.part_off())
                bmesh.ops.transform(b.bm, matrix=Matrix.Translation(at) @ Matrix.Rotation(math.atan2(d.y, d.x), 4, "Z"), verts=vs)
    return b.finish("Fence_%d" % seed, "Props")


def granite_block(b, mat, size, bottom, wear, seed):
    """A square-cut block of granite, worn round along every edge, its top domed a little and dented all over,
    centred on the origin with its top at z 0 and its foot at z bottom. size is (width, depth); wear is the radius
    of the worn edges. The grid of the block's faces is dense where its edges turn and sparse between them, so the
    edges come out round and the faces flat but uneven. The foot stands in the river bed and has no face. Returns
    the faces."""
    hx, hy = size[0] * 0.5, size[1] * 0.5
    r = wear

    def stops(lo, hi, inner):
        # 0.586: where an edge turned through 22.5 degrees starts, so each edge turns in four even steps
        ends = [lo, lo + 0.586 * r, lo + r]
        mid = [lo + r + (hi - lo - 2 * r) * (k + 1) / (inner + 1) for k in range(inner)]
        return ends + mid + [hi - r, hi - 0.586 * r, hi]

    grid = (stops(-hx, hx, 5), stops(-hy, hy, 3), stops(bottom, 0.0, 2))
    verts = {}

    def vert(ijk):
        if ijk not in verts:
            verts[ijk] = b.bm.verts.new(tuple(grid[a][ijk[a]] for a in range(3)))
        return verts[ijk]

    mat_i = b.mi(mat)
    faces = []
    for axis in range(3):
        a1, a2 = [a for a in range(3) if a != axis]
        for idx, sign in ((0, -1), (len(grid[axis]) - 1, 1)):
            if axis == 2 and sign < 0:
                continue
            for s in range(len(grid[a1]) - 1):
                for t in range(len(grid[a2]) - 1):
                    quad = []
                    for ds, dt in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        ijk = [0, 0, 0]
                        ijk[axis], ijk[a1], ijk[a2] = idx, s + ds, t + dt
                        quad.append(vert(tuple(ijk)))
                    if (1 if axis != 1 else -1) != sign:      # the grid's own order faces +x, -y or +z
                        quad.reverse()
                    f = b.bm.faces.new(quad)
                    f.material_index = mat_i
                    faces.append(f)
    off = Vector((seed * 5.3, seed * 2.9, seed * 1.7))
    half = Vector((hx, hy, -0.5 * bottom))
    middle = Vector((0.0, 0.0, 0.5 * bottom))
    for v in verts.values():
        # round the box: each point of an edge or a corner moves onto a quarter circle of radius r about the
        # inner box, so the flat middle of a face stays where it is
        q = v.co - middle
        inner = Vector(tuple(max(-half[a] + r, min(half[a] - r, q[a])) for a in range(3)))
        n = (q - inner).normalized()
        p = inner + n * r
        # the faces bulge and sag a little, and the river has eaten into the edges and corners more than the faces;
        # the top is worn into a low dome, highest in the middle
        edge = 1.0 - max(abs(n.x), abs(n.y), abs(n.z))
        dent = 0.03 * noise.noise(p * 1.2 + off) + 0.012 * noise.noise(p * 4.0 + off)
        dent -= edge * 0.1 * max(0.0, noise.noise(p * 3.0 + off + Vector((9, 0, 0))))
        dome = 0.05 * max(0.0, n.z) * (1.0 - (p.x / hx) ** 2) * (1.0 - (p.y / hy) ** 2)
        v.co = middle + p + n * dent + Vector((0.0, 0.0, dome))
    for f in faces:
        f.normal_update()
    return faces


# ============================================================== the ford
# The crossing runs from the near bank over the stepping stones to the crib of the wrecked bridge, along its deck,
# and from the deck's far end over FAR_STONES to the village spit. Every step up or down along it, either way,
# stays under the player's step of 0.4 m (walkcheck.py's capsule: 0.34 m at most, from the last stone by the
# near bank onto the crib): the deck's top is about 0.73 m, the first stone beyond it 0.45 m, and the rest step
# down to the spit's shore. FAR_STONES: (x, y of the middle of the top, top height, width, depth, turn from the
# x axis in degrees).
# They pass north of the fallen logs, between the end of the deck and the old post by the spit, so that no log
# lies across them, and stand on the riffle.
FAR_STONES = ((9.62, 12.02, 0.45, 0.9, 0.8, 25), (10.55, 12.4, 0.33, 0.85, 0.8, 12),
              (11.5, 12.55, 0.22, 0.85, 0.75, 0), (12.38, 12.2, 0.12, 0.9, 0.8, -18))


def ford_stones():
    """The causeway of the ford: six blocks stepping out from the near bank to the crib of the wrecked bridge, and a
    low one beside them upstream, where the reference shows them, as build_stepping_stones takes them: (frame x,
    frame y of the middle of the top, top height, width, depth, turn from square to the placement frame's eye in
    degrees)."""
    stones = []
    for fx, fy, top, wx, wy, turn in ((0.503, 0.599, 0.15, 1.45, 0.88, -3), (0.532, 0.5785, 0.17, 1.12, 0.85, 4),
                                      (0.559, 0.555, 0.18, 1.22, 0.88, -2), (0.583, 0.5345, 0.18, 1.2, 0.88, 5),
                                      (0.607, 0.5215, 0.18, 1.0, 0.85, -4), (0.625, 0.509, 0.18, 0.95, 0.85, 3),
                                      (0.532, 0.539, 0.06, 0.66, 0.55, 20)):
        q = frame_point(fx, fy, top)
        stones.append((q.x, q.y, top, wx, wy, math.radians(turn) - math.atan2(q.x - PLACE_XY[0], q.y - PLACE_XY[1])))
    return stones


def far_stones():
    """FAR_STONES as build_stepping_stones takes them."""
    return [(x, y, top, wx, wy, math.radians(turn)) for x, y, top, wx, wy, turn in FAR_STONES]


def bridge_frame():
    """Where the wrecked bridge stands, as the hero shot shows it: the crib's middle at its middle layer and its two
    directions (v along the hero camera's line of sight, w to the right in the picture), the deck's near and far
    ends a and c (the near log's middle line), its directions e (along it) and n (across it, away from the hero
    camera), and the top of the prop under its far end."""
    view = frame_ray(0.672, 0.53)[1]
    v = Vector((view.x, view.y, 0.0)).normalized()
    w = Vector((v.y, -v.x, 0.0))
    crib = frame_point(0.672, 0.532, 0.17) + v * 0.65
    a = frame_point(0.655, 0.503, 0.58)
    c = frame_point(0.80, 0.46, 0.62)
    e = Vector((c.x - a.x, c.y - a.y, 0.0)).normalized()
    n = Vector((-e.y, e.x, 0.0))
    if n.dot(v) < 0.0:
        n = -n
    return dict(v=v, w=w, crib=crib, a=a, c=c, e=e, n=n, prop=c + n * 0.35 - e * 0.3)


# the broken span: (frame x, y, height) of both ends, the log's radius and how much of it carries snow. The
# steep ones have shed theirs
FALLEN = (((0.763, 0.489, 0.35), (0.862, 0.510, 0.2), 0.17, 0.55), ((0.760, 0.556, 0.05), (0.8635, 0.497, 0.55), 0.13, 0.65),
          ((0.820, 0.593, -0.1), (0.895, 0.476, 1.25), 0.085, 0.0), ((0.850, 0.566, 0.12), (1.03, 0.560, 0.16), 0.2, 0.65),
          ((0.800, 0.462, 0.5), (0.90, 0.488, 0.25), 0.12, 0.55), ((0.812, 0.474, 0.42), (0.93, 0.512, 0.15), 0.11, 0.45),
          ((0.74, 0.498, 0.3), (0.83, 0.525, 0.12), 0.12, 0.55), ((0.87, 0.455, 0.6), (0.97, 0.50, 0.3), 0.1, 0.45),
          ((0.78, 0.53, 0.0), (0.845, 0.47, 0.5), 0.09, 0.0), ((0.88, 0.53, 0.05), (0.99, 0.515, 0.25), 0.12, 0.55),
          ((0.905, 0.545, 0.1), (1.02, 0.50, 0.4), 0.14, 0.45), ((0.83, 0.445, 0.5), (0.915, 0.46, 0.35), 0.1, 0.55),
          ((0.93, 0.58, 0.0), (1.04, 0.545, 0.2), 0.16, 0.55))
# How each fallen log has come to rest, without moving what the hero shot shows of it: (log, which of its ends
# moved, how). 'rest': that end has gone down onto the first thing under it, found by casting rays straight down
# from the log's underside (nothing, if the log already lies on something low down: logs 0 and 6 are wedged
# under the deck and lie on log 8). 'bed': down through the rest onto the river bed or the bank. 'reach': the log
# runs on along its own line until it is stuck in the bed (the steep one, whose foot is in the deep water). They
# settle in this order, each onto those before it. Logs 3 and 12 float side by side in the deep water and are
# frozen into collars of ice (build_bridge); log 11 lies on the spit's bank as it is.
SETTLE = ((2, 0, "reach"), (10, 1, "bed"), (9, 0, "rest"), (4, 1, "rest"), (7, 1, "bed"), (5, 1, "rest"),
          (8, 0, "rest"), (6, 1, "rest"), (0, 1, "rest"), (1, 0, "bed"))
# Boulders on the riffle that logs of the span came to rest on: (log, how far along it from its first end).
# Each lies bedded in the river bed under that log (its middle at bed + 0.55 x its size, as the boulder below the
# stepping stones), just large enough to reach up to it: the two under logs 8 and 9 stay under the water.
JAM_ROCKS = ((8, 0.08), (5, 0.85), (4, 0.93), (9, 0.08))
# and the stumps of the old span's piles, under the upper ends of logs 4 and 5: (log, how far along it)
JAM_STUMPS = ((4, 0.1), (5, 0.1))


def fallen_logs():
    """The broken span's logs where the hero shot places them: [end, end, radius, snow]."""
    return [[frame_point(*e0), frame_point(*e1), r, snow] for e0, e1, r, snow in FALLEN]


def jam_rocks():
    """(x, y, z of the middle, size) of each of JAM_ROCKS."""
    logs = fallen_logs()
    out = []
    for k, t in JAM_ROCKS:
        p0, p1, r, _snow = logs[k]
        p = p0.lerp(p1, t)
        bed = ground_height(p.x, p.y)
        size = (p.z - r - bed) / 1.15           # its top, 0.6 of its size above its middle, meets the log
        out.append((p.x, p.y, bed + 0.55 * size, size))
    return out


def post_foot(top, through, bury=0.3):
    """The foot of a post that runs from top down through the point through: where its line is bury metres
    into the ground or the river bed, however deep the water is there."""
    top, through = Vector(top), Vector(through)
    down = (through - top).normalized()
    p = through
    for _ in range(4):
        p = top + down * ((top.z - (ground_height(p.x, p.y) - bury)) / -down.z)
    return p


def log_underside(p0, p1, r):
    """Points on the underside of a log from p0 to p1 of radius r, along its length and across its lower half:
    [(how far along from p0, point)]."""
    a = (p1 - p0).normalized()
    lift = (Vector((0.0, 0.0, 1.0)) - a * a.z).normalized()
    side = a.cross(lift)
    out = []
    for k in range(1, 41):
        t = k / 40.0
        c = p0.lerp(p1, t)
        for o in (-0.6, 0.0, 0.6):
            out.append((t, c + side * (r * o) - lift * (r * math.sqrt(1.0 - o * o))))
    return out


def capsule_span(p0, p1, r, x, y):
    """Where the vertical line through (x, y) runs inside a log from p0 to p1 of radius r: (lowest, highest)
    height, or None where it misses the log."""
    lo, hi = None, None
    for k in range(61):
        q = p0.lerp(p1, k / 60.0)
        d2 = (q.x - x) ** 2 + (q.y - y) ** 2
        if d2 < r * r:
            h = math.sqrt(r * r - d2)
            lo = q.z - h if lo is None else min(lo, q.z - h)
            hi = q.z + h if hi is None else max(hi, q.z + h)
    return None if lo is None else (lo, hi)


def settle_log(pivot, free, r, how, below, bury=0.02, reach=3.0):
    """Where the free end of a fallen log comes to rest, its other end (pivot) staying where it is (SETTLE says
    how). below(x, y, z, bed_only) is the height of what holds a point at (x, y, z) up: the river bed or, unless
    bed_only, the highest thing under it (more than z where the point is already inside that thing). Rays near
    the pivot are left out: the log turns about the pivot, and what it lies on there, it goes on lying on."""
    pivot, free = Vector(pivot), Vector(free)
    if how == "reach":
        a = (free - pivot).normalized()
        lift = (Vector((0.0, 0.0, 1.0)) - a * a.z).normalized()
        e = 0.0
        while e < reach:
            low = free + a * e - lift * r
            if low.z <= ground_height(low.x, low.y) - 5 * bury:
                break
            e += 0.02
        return free + a * e
    pts = log_underside(pivot, free, r)
    gaps = [(t, p, p.z - below(p.x, p.y, p.z, how == "bed")) for t, p in pts]
    zmin = min(p.z for _t, p in pts)
    if how == "rest" and any(g <= 0.02 and p.z <= zmin + 0.15 for _t, p, g in gaps):
        return free                     # it lies on something already, low down
    drops = [g / t for t, _p, g in gaps if g >= 0.0 and t >= 0.2]
    if not drops:
        return free
    return free - Vector((0.0, 0.0, min(drops) + bury))


def build_stepping_stones(path, later=()):
    """The causeway of the ford: square-cut blocks of granite standing on the river bed, each a step further out
    than the last, worn round at the edges. Frost lies thinly on their tops, in patches that leave the grey rock
    bare between them; it gathers most along the near edge.
    path: (x, y, top height, width, depth, turn). later: more blocks, built after them with UV offsets of their
    own (uv_detour), so that adding them changed nothing built before or after."""
    b = Builder()
    rng = random.Random(11)
    frost = b.mi(M["stonefrost"])

    def block(i, x, y, top, wx, wy, rot):
        bottom = min(-0.55, ground_height(x, y) - 0.15) - top     # the foot of the block, from its top
        faces = granite_block(b, M["fordstone"], (wx, wy), bottom, rng.uniform(0.12, 0.17), seed=i + 1)
        box_uv(b.bm, b.uv, faces, 0.7, b.part_off())
        # the frost: a skin over the top and the upper part of the worn edges, a few millimetres proud of the rock.
        # Its picture holds one top in each quarter (texgen.stonefrost): the near edge of the block is the bottom
        # of the quarter
        cover = [f for f in faces if f.normal.z > 0.5]
        lift = {}
        for f in cover:
            for v in f.verts:
                lift[v] = lift.get(v, Vector()) + f.normal
        skin = {v: b.bm.verts.new(v.co + n.normalized() * 0.006) for v, n in lift.items()}
        cu, cv = (i % 2) * 0.5, ((i // 2) % 2) * 0.5
        for f in cover:
            g = b.bm.faces.new([skin[v] for v in f.verts])
            g.material_index = frost
            for loop in g.loops:
                c = loop.vert.co
                loop[b.uv].uv = (cu + 0.5 * min(1.0, max(0.0, c.x / wx + 0.5)), cv + 0.5 * min(1.0, max(0.0, c.y / wy + 0.5)))
        # each block has settled with its top tipped a little towards the near bank, where the hero camera stands
        R = Matrix.Translation((x, y, top)) @ Matrix.Rotation(rot, 4, "Z") @ \
            Matrix.Rotation(rng.uniform(0.0, 0.04), 4, "X") @ Matrix.Rotation(rng.uniform(-0.03, 0.03), 4, "Y")
        bmesh.ops.transform(b.bm, matrix=R, verts=list({v for f in faces for v in f.verts}) + list(skin.values()))

    for i, stone in enumerate(path):
        block(i, *stone)
    with uv_detour(2):
        for i, stone in enumerate(later):
            block(len(path) + i, *stone)
    return b.finish("SteppingStones", "Props")


def snow_on_log(b, p0, p1, radius, seed, cover=0.8, subdiv=3):
    """A ridge of snow lying along the top of a log."""
    p0, p1 = Vector(p0), Vector(p1)
    dd = p1 - p0
    vs = b.blob((0, 0, 0), (dd.length * 0.5 * cover, radius * 0.95, radius * 0.62), M["snowcap"], subdiv=subdiv, rough=0.3,
                seed=seed, flat_bottom=True, uv_off=b.part_off())
    R = Matrix.Translation((p0 + p1) / 2 + Vector((0, 0, radius * 0.72))) @ Matrix.Rotation(math.atan2(dd.y, dd.x), 4, "Z") @ \
        Matrix.Rotation(-math.atan2(dd.z, dd.xy.length), 4, "Y")
    bmesh.ops.transform(b.bm, matrix=R, verts=vs)


def snow_patches(b, p0, p1, radius, seed, cover, width):
    """Snow lying in a few short patches along the top line of a log, with the frosted bark bare between them: about
    cover of the log's length in all. width is half the breadth of a patch as a part of the log's radius: about 0.8
    drapes it down the flanks of a log lying on its own; logs lying side by side need less, so they keep the dark
    seams between them."""
    p0, p1 = Vector(p0), Vector(p1)
    dd = p1 - p0
    rng = random.Random(seed)
    along = dd.normalized()
    up = (Vector((0, 0, 1)) - along * along.z).normalized()
    count = max(1, round(dd.length * cover / 0.45))
    for k in range(count):
        t = (k + rng.uniform(0.25, 0.75)) / count
        vs = b.blob((0, 0, 0), (rng.uniform(0.14, 0.3), radius * width, radius * width * 0.6), M["snowcap"], subdiv=2,
                    rough=0.35, seed=rng.randint(0, 999))
        R = Matrix.Translation(p0.lerp(p1, t) + up * radius * 0.78) @ Matrix.Rotation(math.atan2(dd.y, dd.x), 4, "Z") @ \
            Matrix.Rotation(-math.atan2(dd.z, dd.xy.length), 4, "Y")
        bmesh.ops.transform(b.bm, matrix=R, verts=vs)


BARK_PICTURE = 0.5      # metres of log along which the bridge's bark picture runs once


def build_bridge():
    """The wrecked log bridge: a crib of logs stacked crosswise beside the last of the stepping stones, a deck of
    round logs that rises from it towards the village bank, the posts of an older pier behind it, and beyond them
    the broken span, its logs fallen across each other into the current. Under the deck, between the crib and the
    broken span, the river pours through. Everything is placed where the reference shot shows it (frame_point),
    and stands on the river bed: the crib on a layer of logs on the riffle, the posts and the prop driven into
    the bed, and the fallen logs settled (SETTLE) onto the bed, the bank, boulders on the riffle (JAM_ROCKS), the
    stumps of the old piles (JAM_STUMPS), one another, or the ice they are frozen into."""
    b = Builder()
    rng = random.Random(21)
    up = Vector((0, 0, 1))
    bark = b.mi(M["bridgelog"])

    def log(p0, p1, r, seed, snow=0.0, width=0.8, draw=None):
        """A round log in its bark, the frost along its top, sawn ends, and patches of snow on about snow of its
        length, width as in snow_patches. Its bark picture runs from the log's top line round to its bottom line on
        both sides (see texgen.bridgelog), so the first corner of every ring is turned onto the top line. draw: the
        random numbers it takes, the bridge's own unless given."""
        draw = draw or rng
        p0, p1 = Vector(p0), Vector(p1)
        z = (p1 - p0).normalized()
        x = z.orthogonal().normalized()             # the first corner cylinder() takes before it is rolled
        top = (up - z * z.z).normalized()
        roll = math.atan2(x.cross(top).dot(z), x.dot(top))
        rings = b.cylinder(p0, p1, r, r * draw.uniform(0.85, 0.95), segs=10, side=M["bridgelog"], cap=M["bridgeend"],
                           jitter=0.08, seed=seed, roll=roll)
        segs = len(rings[0])
        where = {v: (min(i, segs - i) * 2.0 / segs, k) for k, ring in enumerate(rings) for i, v in enumerate(ring)}
        v0 = draw.random() * 8.0
        for f in {f for ring in rings for v in ring for f in v.link_faces if f.material_index == bark}:
            for loop in f.loops:
                u, k = where[loop.vert]
                loop[b.uv].uv = (u, v0 + k * (p1 - p0).length / BARK_PICTURE)
        if snow:
            snow_patches(b, p0, p1, r, seed + 1, snow, width)

    # the crib: three layers of logs packed close, square to the hero camera. The lowest and the top layer lie
    # across the view, so the hero shot sees a stack of long logs; the middle one points at the camera and shows it
    # its sawn ends between them
    frame = bridge_frame()
    v, w, crib = frame["v"], frame["w"], frame["crib"]
    for k, zc in enumerate((-0.02, 0.17, 0.36)):
        base = Vector((crib.x, crib.y, zc))
        if k == 1:
            # their ends are not flush: each log was cut to its own length and has shifted on the crib
            for j, s in enumerate((-0.42, 0.42)):
                q = base + w * s
                log(q - v * (0.75 + rng.uniform(-0.1, 0.15)), q + v * 0.7, rng.uniform(0.1, 0.12), 310 + j)
        else:
            # they stop short on the right, so the river under the deck stays open
            for j, s in enumerate((-0.48, 0.0, 0.48)):
                q = base + v * s
                log(q - w * (0.82 + rng.uniform(-0.12, 0.08)), q + w * (0.62 + rng.uniform(-0.12, 0.08)),
                    rng.uniform(0.11, 0.13), 300 + k * 10 + j, snow=0.5 if k == 2 else 0.0)
    # the deck leaves the top of the crib at a and runs to the right and a little away to c (the near log's middle
    # line at both ends), so that in the hero shot it climbs from the crib towards the posts: e runs along it, n
    # across it, away from the hero camera. It has come loose and lies askew on the crib
    a, c, e, n = frame["a"], frame["c"], frame["e"], frame["n"]
    # six logs side by side, their near ends over the crib, cut so that the ends stand one above the other in the
    # hero shot; the far end is propped on a short post above the broken span
    for i, s in enumerate((0.0, 0.23, 0.46, 0.69, 0.92, 1.15)):
        p0 = a + n * s + e * (0.7 * s + rng.uniform(-0.12, 0.08)) + Vector((0, 0, rng.uniform(-0.02, 0.02)))
        p1 = c + n * s + e * rng.uniform(-0.25, 0.15) + Vector((0, 0, rng.uniform(-0.04, 0.04)))
        log(p0, p1, rng.uniform(0.1, 0.125), 330 + 2 * i, snow=0.6, width=0.62)
    prop = frame["prop"]
    top = prop - Vector((0, 0, 0.1))
    b.cylinder(post_foot(top, Vector((prop.x, prop.y, -0.9))), top, 0.09, 0.08, segs=8, side=M["oldlog"], cap=M["logend"],
               tile=0.8, seed=420)
    # posts of the old pier still standing behind the deck, driven into the river bed: (frame x, frame y of the
    # foot, height, lean)
    for i, (fx, fy, h, lean) in enumerate(((0.835, 0.494, 1.45, 0.02), (0.682, 0.478, 0.95, -0.1), (0.718, 0.462, 0.82, 0.3),
                                           (0.590, 0.489, 0.6, 0.06), (0.6415, 0.494, 0.38, -0.05), (0.88, 0.47, 0.7, 0.2))):
        foot = frame_point(fx, fy, -0.05)
        top = foot + Vector((lean * h, lean * 0.3 * h, h))
        b.cylinder(post_foot(top, foot + Vector((0, 0, -0.9))), top, 0.085, 0.075, segs=8, side=M["oldlog"], cap=M["logend"],
                   tile=0.8, seed=400 + i)
        b.blob(top + Vector((0, 0, 0.03)), (0.09, 0.09, 0.05), M["snowcap"], subdiv=2, rough=0.25, seed=410 + i)
    # what the hero shot does not show, under the water and among the fallen logs. Built with random numbers and
    # UV offsets of their own, so the parts the hero shot shows are as they were
    spans = fallen_logs()
    own = random.Random(23)
    with uv_detour(3):
        # the crib's lowest layer, on the riffle under the water, along the line of sight like its middle layer:
        # the logs above it lie on it, and it lies on the bed
        for j, s in enumerate((-0.42, 0.42)):
            r = 0.12
            q = Vector((crib.x, crib.y, -0.12 - r)) + w * s
            log(q - v * 0.85, q + v * 0.8, r, 320 + j, draw=own)
        # boulders on the riffle that the fallen logs came to rest on, dark and wet, bare of snow
        for k, (x, y, z, s) in enumerate(jam_rocks()):
            b.blob((x, y, z), (s, s * 0.8, s * 0.6), M["wetstone"], subdiv=3, rough=0.38, seed=700 + k, nscale=1.6)
        # the stumps of the old piles, from the bed up to the underside of the log lying on each
        for k, (i, t) in enumerate(JAM_STUMPS):
            p0, p1, r, _snow = spans[i]
            q = p0.lerp(p1, t) - Vector((0, 0, r - 0.01))
            b.cylinder(post_foot(q, q - Vector((0, 0, 1))), q, 0.1, 0.09, segs=8, side=M["oldlog"], cap=M["logend"], tile=0.8,
                       seed=430 + k)
    # the broken span (FALLEN), each log settled (SETTLE) onto what lies under it: the river bed and the bank, all
    # that is built above, and the logs settled before it
    solid = BVHTree.FromBMesh(b.bm)
    down = Vector((0, 0, -1))
    placed = [(p0, p1, r) for i, (p0, p1, r, _snow) in enumerate(spans) if i not in {k for k, _e, _h in SETTLE}]

    def below(x, y, z, bed_only):
        best = ground_height(x, y)
        if bed_only:
            return best
        loc, nrm, _i, _d = solid.ray_cast(Vector((x, y, z + 0.001)), down)
        if loc is not None:
            best = max(best, z + 0.01 if nrm.z < 0.0 else loc.z)      # a face looking down: z is inside a solid
        for p0, p1, r in placed:
            span = capsule_span(p0, p1, r, x, y)
            if span is not None and span[0] <= z:
                best = max(best, span[1])
        return best

    for i, end, how in SETTLE:
        p0, p1, r, _snow = spans[i]
        pivot, free = (p1, p0) if end == 0 else (p0, p1)
        free = settle_log(pivot, free, r, how, below)
        spans[i][end] = free
        placed.append((spans[i][0], spans[i][1], r))
    for i, (p0, p1, r, snow) in enumerate(spans):
        log(p0, p1, r, 500 + 3 * i, snow=snow)
    # ice grown over the foot of the steep log where it lies in the current: low lumps of frozen spray spread along
    # the water, sunk in it a little, and a fringe of thin plates of frosted ice standing up out of them, broken
    # and leaning
    heap = frame_point(0.832, 0.598, -0.03)
    for _ in range(6):
        q = heap + Vector((rng.uniform(-0.6, 0.6), rng.uniform(-0.2, 0.2), 0.0))
        rr = rng.uniform(0.1, 0.17)
        b.blob((q.x, q.y, -0.06), (rr * 1.3, rr, rr * rng.uniform(0.4, 0.7)), M["iceshelf"], subdiv=2, rough=0.6,
               seed=rng.randint(0, 999), nscale=2.6, flat_bottom=True)
    for _ in range(12):
        q = heap + Vector((rng.uniform(-0.55, 0.55), rng.uniform(-0.15, 0.15), -0.04))
        tall = rng.uniform(0.12, 0.3)
        shard = b.box(q + Vector((0, 0, tall * 0.5)), (rng.uniform(0.06, 0.14), 0.015, tall), M["iceshelf"],
                      rot=(rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(0.0, 3.14)), tile=0.6)
        for p in shard:
            if p.co.z > q.z + tall * 0.5:     # broken off: the top edge is ragged
                p.co.z += rng.uniform(-0.12, 0.03)
    # logs 3 and 12 float side by side in the deep water, open water round them: the fast current under the deck
    # keeps it from freezing (a collar of ice along each read as two flat pale slabs under the log in the hero shot)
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
        # frost lies on the rim and the tips and runs a little way down the sheet in places; the foot is frosted too
        reach = 1 + int(2.0 * (0.5 + 0.5 * noise.noise(Vector((i * 0.23, 9.0, seed))))
                        + 1.5 * abs(noise.noise(Vector((i * 0.9, 4.0, seed)))))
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


def ice_shelf(b, center, radii, turn, seed, thick=0.09):
    """A shelf of ice lying on the water by the bank: a flat plate with a ragged, broken outline. Its top is
    frosted white; its broken edges are clear ice, which shows the dark water through it."""
    rng = random.Random(seed)
    # few corners, each at its own distance: a broken plate has straight edges and sharp corners, not a round rim
    k = 13
    turn_m = Matrix.Rotation(turn, 3, "Z")
    ring = []
    for i in range(k):
        a = 2 * math.pi * (i + rng.uniform(-0.35, 0.35)) / k
        r = rng.uniform(0.72, 1.08)
        if rng.random() < 0.2:
            r *= 0.6            # a piece broken out of the edge
        ring.append(turn_m @ Vector((radii[0] * r * math.cos(a), radii[1] * r * math.sin(a), 0.0)))
    c = Vector(center)
    top = [b.bm.verts.new(c + q + Vector((0, 0, thick * 0.45))) for q in ring]
    bot = [b.bm.verts.new(c + q * 0.95 - Vector((0, 0, thick * 0.55))) for q in ring]
    lid = b.bm.faces.new(top)
    lid.material_index = b.mi(M["icefrost"])
    edges = [b.bm.faces.new(list(reversed(bot)))]
    for i in range(k):
        j = (i + 1) % k
        edges.append(b.bm.faces.new((bot[i], bot[j], top[j], top[i])))
    for f in edges:
        f.material_index = b.mi(M["ice"])
    box_uv(b.bm, b.uv, [lid] + edges, 0.8, b.part_off())


# the crests of splash ice along the near bank, as build_ice made them: (their points, the direction along the
# bank), for the boxes that stand in for them as colliders in Unity (build_blockers)
ICE_CRESTS = []


def build_ice(shore):
    """The ice along the near bank, as the reference shot shows it: one wall of splash ice along the whole water's
    edge, leaning out over the dark water. It is made of fins, clear sheets shaped like hands whose fingers sweep up
    and downstream: a low ragged lip, rising to two great crests and to the tall shards in the corner. A rind of
    frozen foam lies at its foot, a few slabs float by it, and flat shelves of ice line the pool's edge by the
    bank. shore maps a place across the picture to the bank's edge there."""
    b = Builder()
    rng = random.Random(31)
    out = Vector((0.815, 0.578, 0.0))                # from the bank towards the open water
    # The fins, from upstream down: (frame x of both ends of the foot, height in metres, fingers as ice_fin takes
    # them, how far the fingers trail downstream, the share of the height the sheet keeps between its fingers, how
    # far it leans out, its outline). The bank's edge falls steeply down the picture under the crests, so a crest
    # rises towards its downstream end to keep its top level in the picture, as the reference's crests are
    low = ((0, 0.65), (0.08, 1.0), (0.9, 1.0), (1, 0.6))
    fins = (((0.455, 0.53), 0.2, ((0.25, 0.2, 0.6), (0.62, 0.22, 1.0), (0.9, 0.12, 0.5)), 0.35, 0.5, 0.8, low),
            # crest 1: a flared sheet above the bank's rocks, its top at y 0.66-0.69 from x 0.54 to 0.67, its fingers
            # sweeping up and downstream like flames in a wind
            ((0.48, 0.63), 0.92, ((0.2, 0.05, 0.35), (0.3, 0.05, 0.8), (0.46, 0.05, 0.35), (0.58, 0.05, 0.65),
                                  (0.78, 0.06, 0.6)), 0.75, 0.55, 0.5,
             ((0, 0.25), (0.25, 0.48), (0.5, 0.71), (0.75, 0.95), (0.9, 1.09), (1, 0.8))),
            ((0.63, 0.75), 0.24, ((0.15, 0.13, 0.8), (0.45, 0.12, 1.0), (0.8, 0.12, 0.7)), 0.35, 0.5, 0.8, low),
            # crest 2: its tallest finger reaches y 0.80 at x 0.79, the rest of its top lies at y 0.82-0.84
            ((0.725, 0.86), 0.75, ((0.191, 0.045, 0.3), (0.305, 0.05, 0.9), (0.538, 0.05, 0.3), (0.773, 0.05, 0.3)),
             0.3, 0.5, 0.5, ((0, 0.42), (0.25, 0.62), (0.5, 0.82), (0.75, 1.02), (0.9, 1.0), (1, 0.7))),
            ((0.85, 0.93), 0.22, ((0.2, 0.15, 0.8), (0.62, 0.18, 1.0)), 0.35, 0.5, 0.8, low),
            # the shards in the corner: narrow fingers standing apart, their tips at y 0.89-0.90 from x 0.96 to the
            # frame's edge
            ((0.925, 1.04), 0.7, ((0.14, 0.04, 0.45), (0.275, 0.04, 0.4), (0.38, 0.04, 0.45), (0.5, 0.05, 0.4),
                                  (0.65, 0.05, 0.4), (0.85, 0.06, 0.3)), 0.2, 0.4, 0.5,
             ((0, 0.5), (0.2, 1.0), (0.9, 1.0), (1, 0.7))))
    ICE_CRESTS.clear()
    for k, ((x0, x1), h, fingers, sweep, palm, lean, outline) in enumerate(fins):
        first = len(b.bm.verts)
        ice_fin(b, shore, x0, x1, out, h, fingers, seed=k + 1, palm=palm, fan=0.2, sweep=sweep, lean=lean, thick=0.1,
                outline=outline)
        if h > 0.4:
            # a crest: in Unity a box stands in for it as its collider (build_blockers)
            b.bm.verts.ensure_lookup_table()
            foot = shore(x1) - shore(x0)
            ICE_CRESTS.append(([b.bm.verts[j].co.copy() for j in range(first, len(b.bm.verts))],
                               Vector((foot.x, foot.y, 0.0)).normalized()))
    # the rind of frozen foam along the whole edge, heaped up under the crests
    x = 0.462
    while x < 1.06:
        crest = any(x0 < x < x1 for (x0, x1), h, *rest in fins if h > 0.4)
        r = rng.uniform(0.1, 0.16) if crest else rng.uniform(0.06, 0.1)
        p = shore(x) + out * rng.uniform(-0.16, 0.12 if crest else 0.05)
        b.blob(p + Vector((0, 0, r * 0.35)), (r * 1.3, r * 0.9, r * rng.uniform(0.6, 1.0)), M["ice" if rng.random() < 0.5 else "icefrost"],
               subdiv=2, rough=0.55, seed=rng.randint(0, 999), nscale=2.6)
        x += rng.uniform(0.006, 0.011)
    # slabs of clear ice lying in the water by the fins, sunk in it a little: the one beside crest 1 sticks out to
    # its right
    for fx, fy, sx, sy, turn in ((0.665, 0.724, 0.5, 0.3, 0.5), (0.548, 0.668, 0.34, 0.2, 1.2), (0.905, 0.93, 0.4, 0.22, 0.4)):
        p = frame_point(fx, fy, 0.03)
        vs = b.box(p, (sx, sy, 0.07), M["ice"], rot=(rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), turn), tile=0.6,
                   bevel=0.02)
        for v in vs:
            v.co += Vector((0.05 * noise.noise(v.co * 5.0), 0.05 * noise.noise(v.co * 5.0 + Vector((7, 0, 0))), 0.0))
        sink = min(v.co.z for v in vs) - (WATER_LEVEL - 0.02)
        for v in vs:
            v.co.z -= sink
    # shelves of ice along the pool's edge by the bank, and out in the water before the wanderer: (frame x and y
    # of the middle, half its width across the picture and its depth in metres, turn, whether a second, smaller
    # shelf lies on it nearer the bank, as the ice builds up there in tiers)
    for i, (fx, fy, rx, ry, turn, tier) in enumerate(((0.252, 0.464, 1.0, 0.35, -0.15, True),
                                                      (0.29, 0.505, 0.9, 0.32, 0.1, True),
                                                      (0.302, 0.556, 0.6, 0.28, -0.1, False),
                                                      (0.397, 0.537, 0.55, 0.24, 0.05, False),
                                                      (0.405, 0.575, 0.78, 0.3, -0.12, True),
                                                      (0.392, 0.616, 0.45, 0.2, 0.2, False),
                                                      (0.222, 0.451, 0.8, 0.3, 0.1, True))):
        ice_shelf(b, frame_point(fx, fy, -0.02), (rx, ry), turn, seed=60 + i)
        if tier:
            ice_shelf(b, frame_point(fx - 0.006, fy + 0.005, 0.05), (rx * 0.6, ry * 0.65), turn + 0.25, seed=80 + i)
    bmesh.ops.recalc_face_normals(b.bm, faces=b.bm.faces)
    ob = b.finish("IceShards", "Props")
    for f in ob.data.polygons:      # the shelves keep their flat faces and sharp broken edges
        if ob.data.materials[f.material_index].name == "IceFrost" and f.loop_total > 4:
            f.use_smooth = False
    return ob


# The snow on a rock lies deepest on its top and on the side away from the wind, which comes down the valley from
# the south-west: there the faces turned north and east hold more of it (SNOW_LEE: how much more, for a face turned
# wholly east, and wholly north)
SNOW_LEE = (0.3, 0.5)


def capped_rock(b, center, radii, mat, seed, depth, subdiv=3, rough=0.2, nscale=1.4, bare=0.1, full=0.5, salt=0):
    """A rock (a blob of rough) and the snow lying on it, which build_rocks' rocks share. The cap is the rock's own
    shape (the same blob) lifted off it by the depth of the snow, so it follows every bump of the rock's top: a
    soft pillow over the top, depth metres deep where the snow lies fully (where a face's lie, its upward part plus
    its lean to the lee, SNOW_LEE, is full or more), thinning down the sides to nothing where the lie is bare. There
    its rounded edge tucks 2 cm into the rock, so the snow drapes over the rock instead of sitting on it like a lid,
    and the steep sides and the windward face stay bare."""
    center = Vector(center)
    b.blob(center, radii, mat, subdiv=subdiv, rough=rough, seed=seed, nscale=nscale)
    for v in b.blob(center, radii, M["snowcap"], subdiv=subdiv, rough=rough, seed=seed, nscale=nscale):
        n = (v.co - center).normalized()
        lie = n.z + SNOW_LEE[1] * n.y + SNOW_LEE[0] * n.x + 0.12 * noise.noise(n * 2.0 + Vector((0.0, 0.0, 650.0 + salt)))
        v.co += n * (depth * smoothstep(bare, full, lie) - 0.02)


def build_rocks(spots):
    b = Builder()
    for i, (x, y, z, s) in enumerate(spots):
        wet = z <= 0.0                      # standing in the river
        if not wet and x > 1.0 and -1.5 < y < 1.5:
            # the near bank by the ice, in the bottom right of the hero shot: a few rounded rocks, brown with the
            # earth, half buried in the drifted snow, their caps drawn deepest on their north and east sides, in
            # the lee of the wind off the land; their west ends and a dark band of their south faces stay bare.
            # Small stones there are snowed under
            if s < 0.15:
                continue
            capped_rock(b, (x, y, z), (s * 1.3, s * 0.8, s * 0.75), M["bankrock"], 600 + i, s * 0.17,
                        subdiv=4 if s >= 0.3 else 3, salt=i)
            continue
        if s < 0.25:
            # small stones stay bare and dark
            b.blob((x, y, z), (s, s * 0.8, s * (0.6 if wet else 0.62)), M["wetstone"] if wet else M["boulder"], subdiv=3,
                   rough=0.38, seed=600 + i, nscale=1.6)
            continue
        # the boulders down the bank and the one in the current: their snow drapes over their tops in the same way,
        # thinner on the boulder in the river, where the spray wets its sides and only its crown holds snow
        capped_rock(b, (x, y, z), (s, s * 0.8, s * (0.6 if wet else 0.62)), M["wetstone"] if wet else M["boulder"],
                    600 + i, s * (0.11 if wet else 0.15), rough=0.38, nscale=1.6, bare=0.35 if wet else 0.22,
                    full=0.8 if wet else 0.7, salt=i)
    return b.finish("BankRocks", "Props")


def build_snow_mound():
    """The boulder under deep snow at the bottom right of the hero shot, the nearest thing in it: a broad dome
    of snow, with the dark rock showing at its two feet, where the snow on its flanks runs thin."""
    b = Builder()
    # a corner of the rock at the left foot, and its long low edge along the right foot, just past the snow
    for (x, y, sink, radii, seed) in ((1.94, -0.76, 0.07, (0.11, 0.18, 0.21), 640),
                                      (3.28, -1.06, 0.06, (0.44, 0.22, 0.2), 646)):
        b.blob((x, y, ground_height(x, y) - sink), radii, M["bankrock"], subdiv=3, rough=0.25, seed=seed, nscale=1.6)
    x, y = 2.7, -0.78
    z = ground_height(x, y)
    centre, radii = Vector((x, y, z - 0.11)), (0.78, 0.42, 0.2)
    thin = b.bm.verts.layers.float.new("thin")
    dome = b.blob(centre, radii, M["snow"], subdiv=4, rough=0.16, seed=641, flat_bottom=True)
    # the boulder's left end is blunt, where its right end runs out long and low: on the left the dome keeps its
    # height nearly to its end (|u|^4 + w^2 + h^2 = 1 there, in units of its radii), so its crown runs level.
    # Its near face is short and steep: it falls from the crown to the frame's bottom edge
    for v in dome:
        u, w, h = ((v.co - centre)[k] / radii[k] for k in range(3))
        if u < 0.0:
            left = u * u / (u * u + w * w + h * h)
            rest = 1.0 - left
            v.co = centre + (v.co - centre) * math.sqrt(2.0 / (rest + math.sqrt(rest * rest + 4.0 * left * left)))
        if w < 0.0:
            v.co.y = centre.y + (v.co.y - centre.y) * 0.67
        # down the near face and at the two ends the snow runs thin over the rock, and the dark rock under it
        # greys it (the snow material's "thin"): that shows the dome's shape against the level snow behind it
        v[thin] = max(smoothstep(-0.15, -0.7, w) * smoothstep(0.95, 0.5, h),
                      smoothstep(0.6, 0.95, abs(u)) * smoothstep(0.9, 0.5, h))
    # someone has stepped up onto it: one soft print on its near face
    ang = math.radians(75)
    for v in dome:
        if v.co.z > z - 0.05:
            v.co.z += print_shape(v.co.x - 2.47, v.co.y + 0.92, math.cos(ang), math.sin(ang), 0.05, 0.5)[0]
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
            b.cylinder(q - Vector((0, 0, 0.03)), top, 0.005, 0.001, segs=3, side=M["drygrass"])

    # a few short stalks of dry grass and a twig or two stick out of the trodden snow along the path to the
    # ford: along its edges, and where the earth shows at its top
    grass = random.Random(43)
    placed = 0
    while placed < 8:
        x, y = grass.uniform(0.0, 2.0), grass.uniform(0.6, 4.2)
        edge = ford_path(x, y)
        if near_shore(x, y) < 0.35 or not (0.05 < edge < 0.85 or bare_earth(x, y) > 0.3):
            continue
        q = Vector((x, y, ground_height(x, y)))
        if placed % 4 == 3:
            bush(q, grass.uniform(0.15, 0.24), 2, "darkwood", 0.7)
        else:
            tuft(q, grass.uniform(0.07, 0.13), grass.randint(5, 7))
        placed += 1
    return b.finish("Shrubs", "Props", smooth=False)


# ============================================================== the player character (seen from behind)
def build_character(pos, yaw):
    """The wanderer, the player's figure. The hero shot sees it from behind: a bare head with short hair, a hood
    thrown back that lies as a slack bag on the upper back, fur along the hood's rim and over the left shoulder, a
    long cloak that hangs in deep folds and swings out to the left, a sword slung across the back with its pale
    lower end showing, the right arm outside the cloak, and heavy boots. The game's camera goes all round it, so it
    is whole from every side as well: the cloak is pinned at the throat and parts in front over a belted wool
    tunic, it is lined, and its edges are hemmed; the left forearm comes out under its edge with the gloved hand on
    the belt; under the hair is a weathered man's face with a heavy brow over deep-set eyes and a short dark beard;
    the legs are in wool trousers and tall boots with turned-down tops. Its own axes: x to its right, y the way it
    faces (away from the hero camera), z up from the soles. The places and sizes of what the hero shot shows are
    read off the reference shot. Everything the hero shot sees of its back is built as before, from the same
    random numbers, so that shot keeps its figure."""
    b = Builder()
    rng = random.Random(77)
    # the parts the hero shot does not see draw their random numbers from here, so the others keep theirs
    more = random.Random(78)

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

    def tube(path, radii, mat, segs=6, flat=1.0, off=(0.0, -1.0, 0.0), shag=0.0, tile=0.3, v0=0.0, gen=None):
        """A hose through the points of path, with a radius for each point. flat squeezes it against the body
        (off is the way off the body), shag makes every ring uneven, the way fur stands. On its picture U
        runs along the hose and V round it, starting at v0. gen gives the random numbers for shag (by default
        the figure's own sequence)."""
        gen = gen or rng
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
                r = radii[i] * (1.0 + shag * (gen.random() - 0.5))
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

    def limb(path, radii, mat, segs=10, around=1.0 / 3.0, v0=0.3, up=(0.0, 1.0, 0.0), tip=False, flat=None):
        """A trouser leg, a sleeve, a boot or a finger: rings round a path, a radius for each point, with the
        picture wrapped round it (around: how much of the picture's width goes round once) and running along it
        from v0, so that the wool's painted folds run down a leg. up is a way across the path that the rings'
        first points face; flat squeezes the rings along it (a hand's fingers are a little flat). tip closes the
        far end in a point."""
        pts = [Vector(p) for p in path]
        mi = b.mi(mat)
        ref = Vector(up)
        rings = []
        for i, p in enumerate(pts):
            along = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
            out = (ref - along * ref.dot(along)).normalized()
            side = along.cross(out)
            ring = []
            for j in range(segs):
                a = 2 * math.pi * j / segs
                ring.append(b.bm.verts.new(p + (out * math.cos(a) * (flat or 1.0) + side * math.sin(a)) * radii[i]))
            rings.append(ring)
        run = [0.0]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            run.append(run[-1] + (p1 - p0).length)
        for i in range(len(pts) - 1):
            for j in range(segs):
                jj = (j + 1) % segs
                f = b.bm.faces.new((rings[i][j], rings[i][jj], rings[i + 1][jj], rings[i + 1][j]))
                f.material_index = mi
                for loop, (u, v) in zip(f.loops, ((j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1))):
                    loop[b.uv].uv = (u / segs * around, v0 + run[v])
        if tip:
            last = pts[-1] + (pts[-1] - pts[-2]).normalized() * radii[-1] * 0.8
            end = b.bm.verts.new(last)
            for j in range(segs):
                jj = (j + 1) % segs
                f = b.bm.faces.new((rings[-1][j], rings[-1][jj], end))
                f.material_index = mi
                for loop, (u, v) in zip(f.loops, ((j, run[-1]), (j + 1, run[-1]), (j + 0.5, run[-1] + radii[-1]))):
                    loop[b.uv].uv = (u / segs * around, v0 + v)
        return rings

    def lump(center, axes, radii, mat, subdiv=2, rough=0.05, seed=0):
        """A blob turned to a frame: its own x, y and z run along axes (three directions, right-handed)."""
        verts = b.blob((0.0, 0.0, 0.0), radii, mat, subdiv=subdiv, rough=rough, seed=seed)
        c = Vector(center)
        for v in verts:
            x, y, z = v.co
            v.co = c + axes[0] * x + axes[1] * y + axes[2] * z
        return verts

    def glove(wrist, fwd, palm, thumb, curl, spread=0.0, seed=0):
        """A hand in a worn leather glove: a cuff over the sleeve's end, the broad flat hand, four fingers bent at
        their two joints by curl (radians each) towards the palm, and the thumb. fwd runs from the wrist to the
        knuckles, palm out of the palm, thumb roughly towards the thumb's side."""
        w = Vector(wrist)
        f = Vector(fwd).normalized()
        p = Vector(palm)
        p = (p - f * p.dot(f)).normalized()
        t = f.cross(p)
        if t.dot(Vector(thumb)) < 0:
            t = -t
        n = t.cross(f)
        leather = M["leather"]
        limb([w - f * 0.022, w + f * 0.012], (0.043, 0.039), leather, segs=8, around=1.0, v0=0.0, up=tuple(p))
        lump(w + f * 0.05 + p * 0.002, (t, f, n), (0.039, 0.048, 0.0165), leather, subdiv=2, rough=0.04, seed=seed)
        for k, (length, r) in enumerate(((0.043, 0.0092), (0.047, 0.0097), (0.045, 0.0093), (0.036, 0.0083))):
            across = 0.0265 - 0.0175 * k
            knuckle = w + f * 0.085 + t * across + p * 0.001
            bend = curl * (1.0 + 0.12 * k)
            fan = f + t * (spread * (1.5 - k) * 0.12)
            d1 = (fan * math.cos(bend) + p * math.sin(bend)).normalized()
            d2 = (fan * math.cos(2.1 * bend) + p * math.sin(2.1 * bend)).normalized()
            mid = knuckle + d1 * length * 0.55
            limb([knuckle - f * 0.012, mid, mid + d2 * length * 0.42], (r, r * 0.95, r * 0.86), leather, segs=6,
                 around=0.25, v0=0.0, up=tuple(n), tip=True, flat=0.85)
        base = w + f * 0.028 + t * 0.027 + p * 0.01
        d1 = (f * 0.55 + t * 0.55 + p * 0.45).normalized()
        d2 = (f * 0.8 + t * 0.2 + p * 0.55).normalized()
        mid = base + d1 * 0.032
        limb([base - d1 * 0.01, mid, mid + d2 * 0.028], (0.0125, 0.0108, 0.0095), leather, segs=6, around=0.25,
             v0=0.0, up=tuple(n), tip=True)

    # The left arm, under the cloak: from the shoulder down to the elbow, then forward and in, so that the forearm
    # comes out under the cloak's left front edge and the gloved hand rests on the belt. The cloak is draped over it
    # (see the cloak below), and it is built with the other parts the hero shot does not see, at the end.
    l_shoulder, l_elbow, l_wrist = Vector((-0.186, -0.01, 1.445)), Vector((-0.262, -0.06, 1.15)), \
        Vector((-0.16, 0.112, 1.045))
    l_hand_fwd = Vector((0.85, 0.02, -0.52)).normalized()
    # what the cloak hangs over at the front: (from, to, radius) of the forearm and of the hand on the belt
    under_cloak = ((l_elbow, l_wrist, 0.049), (l_wrist, l_wrist + l_hand_fwd * 0.1, 0.034))

    # legs and boots. The weight is on the left leg and the right foot is turned out. The legs are in loose wool
    # trousers (the cloak's picture wrapped round each leg, so that two of its painted folds run down it, and the
    # cloth's own folds stand where they are painted), bloused at the knee over leg wraps: a band of pale wool wound
    # up the shin from the boot to under the knee and held by two leather thongs crossed over it, as northmen wore
    # them. Below, tall boots of soft leather whose tops are turned down, creased where the ankle bends
    def bell(z, at, width):
        return math.exp(-((z - at) / width) ** 2)

    for i, (x, turn, hip) in enumerate(((-0.15, 0.0, -0.132), (0.04, math.radians(38), 0.042))):
        heel = Vector((x, 0.0, 0.0))
        toe = Vector((math.sin(turn), math.cos(turn), 0.0))
        knee = Vector((x * 0.97 + 0.004 * i, 0.022 + 0.01 * i, 0.5))
        # the leg's middle line, by height: up the shin inside the boot, the knee, the thigh to the hip
        spine = ((0.2, heel + Vector((0, 0.01, 0.2))), (0.32, heel + Vector((0, 0.012, 0.32))),
                 (0.44, knee + Vector((0, -0.004, -0.06))), (0.5, knee), (0.66, Vector((x * 0.96, 0.006, 0.66))),
                 (0.8, Vector((x * 0.94 + hip * 0.06, -0.004, 0.8))), (0.93, Vector((hip, -0.012, 0.93))))

        def middle(z):
            return Vector((table([(h, p.x) for h, p in spine], z), table([(h, p.y) for h, p in spine], z), z))

        # round the leg: a = 0 where the knee points (half as far turned out as the foot), increasing to the left,
        # so that the faces of rings and bands made in that order look out
        ka = 0.5 * turn
        front, left = Vector((math.sin(ka), math.cos(ka), 0.0)), Vector((-math.cos(ka), math.sin(ka), 0.0))

        def shin(z, a):
            """The shin under the wraps: the calf rounds out behind, the bone is flatter in front."""
            r = table(((0.2, 0.046), (0.25, 0.047), (0.31, 0.051), (0.37, 0.051), (0.42, 0.049), (0.46, 0.049)), z)
            return r * (1.0 + 0.1 * bell(z, 0.33, 0.06) * max(0.0, -math.cos(a)) - 0.05 * max(0.0, math.cos(a)) ** 2)

        def cloth(z, a):
            """The trousers' distance from the leg's middle line: tight under the wraps, then bloused out over
            their top in uneven puckers, out over the kneecap and creased across behind the knee, and above the
            knee loose, with two long folds up the thigh where the picture paints them."""
            if z <= 0.455:
                return shin(z, a) - 0.001
            r = table(((0.455, 0.05), (0.468, 0.062), (0.48, 0.069), (0.495, 0.071), (0.515, 0.068), (0.54, 0.066),
                       (0.57, 0.067), (0.62, 0.069), (0.66, 0.071), (0.8, 0.073), (0.93, 0.068)), z)
            r += 0.007 * bell(z, 0.482, 0.016) * math.sin(7 * a + 1.3 + 2.1 * i) * (0.65 + 0.35 * math.sin(3 * a + i))
            r += 0.01 * bell(z, 0.537, 0.028) * max(0.0, math.cos(a)) ** 2
            r += 0.005 * bell(z, 0.53, 0.04) * max(0.0, -math.cos(a)) ** 1.5 * math.sin((z - 0.474) / 0.021 * math.pi)
            r += 0.008 * smoothstep(0.53, 0.62, z) * fold(2 * a + twist(z))
            return r

        def twist(z):
            """The folds of the thigh wind a little round the leg as they run down to the knee; the picture's
            painted folds are turned with them (the trousers' U below)."""
            return 0.5 + 1.7 * i + (5.0 - 10.0 * i) * (z - 0.55)

        segs = 14
        heights = (0.2, 0.3, 0.4, 0.445, 0.455, 0.462, 0.47, 0.478, 0.486, 0.495, 0.506, 0.517, 0.528, 0.539, 0.55,
                   0.562, 0.575, 0.595, 0.62, 0.66, 0.7, 0.75, 0.8, 0.865, 0.93)
        rings = []
        for z in heights:
            c = middle(z)
            rings.append([b.bm.verts.new(c + (front * math.cos(a) + left * math.sin(a)) * cloth(z, a))
                          for a in (2 * math.pi * j / segs for j in range(segs))])
        wm = b.mi(M["wool"])
        for k in range(len(heights) - 1):
            for j in range(segs):
                jj = (j + 1) % segs
                f = b.bm.faces.new((rings[k][j], rings[k][jj], rings[k + 1][jj], rings[k + 1][j]))
                f.material_index = wm
                for loop, (u, kk) in zip(f.loops, ((j, k), (j + 1, k), (j + 1, k + 1), (j, k + 1))):
                    loop[b.uv].uv = (u / segs / 3.0 + (twist(heights[kk]) - 0.5) / (12 * math.pi), 0.3 + heights[kk] - 0.2)

        # the wraps: a band 6 cm wide wound upwards from inside the boot, each turn laid over the top of the one
        # below, so that the lower edge of every turn stands out a little, rolled; they end tucked in under the
        # bloused cloth. Rows across the band: (how far across it from its lower edge, how far it stands out)
        z0, z1, pitch, steps = 0.15, 0.452, 0.041, 16
        band = 0.058
        across = ((0.0, 0.0042), (0.08, 0.0078), (0.25, 0.0072), (0.6, 0.0022), (1.0, 0.0))
        n = int(math.ceil((z1 - z0) / pitch * steps))
        mr = b.mi(M["wraps"])
        grid = []
        for k in range(n + 1):
            a = 2 * math.pi * k / steps
            edge = z0 + pitch * k / steps + 0.004 * math.sin(1.3 * a + 2.0 * i)    # wound by hand, not quite even
            row = []
            for v, out in across:
                z = min(edge + v * band, z1 + 0.004)
                lift = out if edge + v * band <= z1 + 0.004 else 0.0008
                c = middle(z)
                row.append(b.bm.verts.new(c + (front * math.cos(a) + left * math.sin(a)) * (shin(z, a) + 0.0012 + lift)))
            grid.append(row)
        for k in range(n):
            for m in range(len(across) - 1):
                f = b.bm.faces.new((grid[k][m], grid[k + 1][m], grid[k + 1][m + 1], grid[k][m + 1]))
                f.material_index = mr
                for loop, (kk, mm) in zip(f.loops, ((k, m), (k + 1, m), (k + 1, m + 1), (k, m + 1))):
                    loop[b.uv].uv = (kk * 2 * math.pi * 0.052 / steps / 0.25, across[mm][0] * band / 0.25 + 0.37 * i)

        # the two thongs, crossed over the wraps from the boot's top to under the knee and tied there
        lm = b.mi(M["leather"])
        for s, a0 in ((1.0, 0.4 + i), (-1.0, 0.4 + i + math.pi)):
            pts = []
            for k in range(25):
                t = k / 24.0
                z = 0.235 + 0.205 * t
                pts.append((z, a0 + s * 2 * math.pi * 1.45 * t))
            strip = []
            for z, a in pts:
                dirn = front * math.cos(a) + left * math.sin(a)
                c = middle(z)
                r = shin(z, a) + 0.0012 + 0.0062
                strip.append([b.bm.verts.new(c + dirn * (r + dr) + Vector((0, 0, dz)))
                              for dz, dr in ((-0.0045, 0.0008), (0.0, 0.0024), (0.0045, 0.0008))])
            for k in range(len(strip) - 1):
                for m in range(2):
                    corners = ((k, m), (k + 1, m), (k + 1, m + 1), (k, m + 1))
                    if s < 0:           # the thong that winds the other way: its faces still look out
                        corners = corners[::-1]
                    f = b.bm.faces.new([strip[kk][mm] for kk, mm in corners])
                    f.material_index = lm
                    for loop, (kk, mm) in zip(f.loops, corners):
                        loop[b.uv].uv = (kk * 0.04, mm * 0.01)
        at = 0.444
        knot = middle(at) + (front * math.cos(0.4 + i) + left * math.sin(0.4 + i)) * (shin(at, 0.4 + i) + 0.01)
        b.blob(knot, (0.011, 0.011, 0.008), M["leather"], subdiv=1, rough=0.2, seed=790 + i)
        dirn = front * math.cos(0.4 + i) + left * math.sin(0.4 + i)
        for k, (da, length) in enumerate(((-0.25, 0.05), (0.2, 0.04))):
            d2 = front * math.cos(0.4 + i + da) + left * math.sin(0.4 + i + da)
            tube([knot + dirn * 0.004, knot + d2 * 0.012 + Vector((0, 0, -0.5 * length)),
                  knot + d2 * 0.011 + Vector((0, 0, -length))], (0.0032, 0.003, 0.0026), M["leather"], segs=4,
                 flat=0.5, off=tuple(d2), gen=random.Random(791 + i))

        # the boot: a lathe round the heel's upright, of a profile (radius, height, crease) that runs up the shaft
        # from the narrow ankle over the calf, out under the turned-down top, up its outside and over its rim into the
        # boot. Its top is as high and as wide as the old boot's rolled top, so from behind it looks the same. The
        # soft leather creases across where the ankle bends (crease: out or in), most over the instep, little
        # behind; the shaft slouches in a few long folds, and the turned-down top is uneven
        prof = ((0.054, 0.03, 0), (0.056, 0.055, 0), (0.0565, 0.066, 1), (0.0545, 0.077, -1), (0.0555, 0.088, 1),
                (0.0525, 0.1, -1), (0.0545, 0.111, 1), (0.0545, 0.121, -0.5), (0.057, 0.13, 0), (0.062, 0.158, 0),
                (0.065, 0.175, 0), (0.072, 0.177, 0), (0.078, 0.19, 0), (0.0805, 0.212, 0), (0.079, 0.233, 0),
                (0.0745, 0.244, 0), (0.068, 0.241, 0))
        bsegs = 16
        toe_a = math.atan2(toe.y, toe.x)
        boot = []
        for r, z, crease in prof:
            c = heel + Vector((0.0, 0.006 * z / 0.25, z))
            row = []
            for j in range(bsegs):
                a = 2 * math.pi * j / bsegs
                facing = math.cos(a - toe_a)                    # 1 over the instep, -1 behind the heel
                rr = r + crease * 0.0045 * (0.3 + 0.7 * max(0.0, facing)) * (0.8 + 0.4 * math.sin(4 * a + z * 90.0)) + \
                    0.003 * bell(z, 0.148, 0.022) * math.sin(5 * a + 1.0 + 2.0 * i)
                zz = z + (0.006 * facing if crease else 0.0)    # the creases run down towards the heel
                if z >= 0.177:
                    rr *= 1.0 + 0.035 * math.sin(3 * a + 1.0 + 2.0 * i)
                    zz += 0.004 * math.sin(2 * a + 2.0 * i) * (z - 0.17) / 0.07
                row.append(b.bm.verts.new(c + Vector((math.cos(a) * rr, math.sin(a) * rr, zz - z))))
            boot.append(row)
        for k in range(len(prof) - 1):
            for j in range(bsegs):
                f = b.bm.faces.new((boot[k][j], boot[k][(j + 1) % bsegs], boot[k + 1][(j + 1) % bsegs], boot[k + 1][j]))
                f.material_index = lm
                for loop, (u, kk) in zip(f.loops, ((j, k), (j + 1, k), (j + 1, k + 1), (j, k + 1))):
                    loop[b.uv].uv = (u / bsegs, prof[kk][1])
        foot = heel + toe * 0.075
        spin = Matrix.Rotation(-turn, 3, "Z")
        for v in b.blob(foot + Vector((0, 0, 0.055)), (0.066, 0.155, 0.06), M["leather"], subdiv=2, rough=0.06, seed=770 + i):
            d = v.co - foot
            if d.z > 0.012:     # the instep falls towards a low toe
                d.z = 0.012 + (d.z - 0.012) * (1.0 - 0.42 * smoothstep(-0.02, 0.13, d.y))
            v.co = foot + spin @ d                                      # a foot, turned with the toe
        b.box(foot + Vector((0, 0, 0.012)), (0.135, 0.315, 0.03), M["leather"], rot=(0, 0, -turn))     # the sole
        b.box(heel + spin @ Vector((0, -0.045, 0.026)), (0.085, 0.07, 0.035), M["leather"], rot=(0, 0, -turn))  # heel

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

    def place_of(a):
        """The place on the cloak's picture of a body angle (body_angle the other way round)."""
        return a + 0.15 * math.cos(a) + 0.05 * math.sin(3 * a + 2.0)

    # The cloak is pinned at the throat (CLASP) and parts below it, a little wider towards the hem, over the
    # tunic: its two front edges at each height, as body angles round the middle of the opening. As the skirt
    # swings to the left, the opening's middle lies right of the cloak's front, over the middle of the body.
    # The points of a ring between i_right and i_left, the front the hero shot never sees, are spread between the
    # edges instead of evenly; the opening runs between the points opening and opening + 1.
    clasp = 1.5
    centre = ((0.45, 76.0), (0.7, 78.0), (1.0, 84.0), (1.3, 87.0), (1.46, 89.5))
    gap = ((0.45, 24.0), (0.64, 22.5), (0.82, 20.5), (1.0, 18.5), (1.15, 13.0), (1.26, 9.0), (1.36, 5.5), (1.46, 1.8))
    i_right = min(i for i in range(segs) if body_angle(2 * math.pi * i / segs) >= math.radians(36))
    i_left = max(i for i in range(segs) if body_angle(2 * math.pi * i / segs) <= math.radians(144))
    opening = min(range(i_right, i_left), key=lambda i: abs(body_angle(2 * math.pi * i / segs) - math.radians(70)))

    def ring_place(i, level):
        """Where on the cloak's picture the point i of a ring at a height lies."""
        place = 2 * math.pi * i / segs
        if level >= clasp or not i_right <= i <= i_left:
            return place
        mid, half = math.radians(table(centre, level)), math.radians(table(gap, level))
        p0, p1 = 2 * math.pi * i_right / segs, 2 * math.pi * i_left / segs
        if i <= opening:
            return p0 + (place_of(mid - half) - p0) * (i - i_right) / (opening - i_right)
        return place_of(mid + half) + (p1 - place_of(mid + half)) * (i - opening - 1) / (i_left - opening - 1)

    cloak_rings = []
    ring_places = []
    # the points' places, kept for the lining: a blob of more than one subdivision, made later, leaves the
    # vertices themselves unreachable from here
    cloak_co = []
    for k, level in enumerate(heights):
        t = (level - heights[0]) / (heights[-1] - heights[0])
        deep = 0.048 * max(0.0, 1.0 - t / 0.97) ** 0.7
        ring = []
        places = []
        for i in range(segs):
            place = ring_place(i, level)
            a = body_angle(place)
            # the skirt is swung to the left, which lifts the hem there and lets it hang lower on the right
            z = level + (0.015 * max(0.0, -math.sin(a)) - 0.08 * math.cos(a)) * (1 - t) ** 2
            if k < 2:       # a worn, uneven hem
                z += 0.018 * noise.noise(Vector((math.cos(a) * 3, math.sin(a) * 3, 0.5)))
            if k == 0:      # and its edge is frayed into short scallops
                z += (0.024 if i % 2 else -0.024) * (0.5 + rng.random())
            xl, xr, yb, yf = (table(rows, z) for rows in (left, right, back, front))
            swell = deep * fold(folds * place + 0.5)
            p = Vector((0.5 * (xl + xr) + math.cos(a) * (0.5 * (xr - xl) + swell),
                        0.5 * (yb + yf) + math.sin(a) * (0.5 * (yf - yb) + swell), z))
            # at the front the cloth hangs over the left forearm and hand: it stands off them
            if i_right <= i <= i_left:
                out = Vector((math.cos(a) * (yf - yb), math.sin(a) * (xr - xl), 0.0)).normalized()
                for _ in range(12):
                    need = 0.0
                    for s0, s1, r in under_cloak:
                        seg = s1 - s0
                        q = s0 + seg * max(0.0, min(1.0, (p - s0).dot(seg) / seg.length_squared))
                        need = max(need, r + 0.014 - (p - q).length)
                    if need <= 0.0:
                        break
                    p += out * (need + 0.002)
            ring.append(b.bm.verts.new(p))
            places.append(place)
        cloak_rings.append(ring)
        ring_places.append(places)
        cloak_co.append([v.co.copy() for v in ring])
    mi = b.mi(M["wool"])

    def cloak_u(k, i):
        """U on the cloak's picture of the point i of ring k (i may be segs, the first point again, a turn on)."""
        return (ring_places[k][i % segs] + 2 * math.pi * (i // segs)) / math.pi

    def parted(k):
        """Whether the cloak is open between the rings k and k + 1 (below the clasp)."""
        return heights[k + 1] < clasp

    for k in range(len(heights) - 1):
        for i in range(segs):
            j = (i + 1) % segs
            if i == opening and parted(k):
                continue  # the opening at the front, over the tunic
            f = b.bm.faces.new((cloak_rings[k][i], cloak_rings[k][j], cloak_rings[k + 1][j], cloak_rings[k + 1][i]))
            f.material_index = mi
            for loop, (ii, kk) in zip(f.loops, ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))):
                loop[b.uv].uv = (cloak_u(kk, ii), (heights[kk] - heights[0]) / (heights[-1] - heights[0]))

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
    build_head(b, skull)
    for side in (-1, 1):
        b.blob((0.002 + side * 0.082, 0.02, 1.738), (0.012, 0.022, 0.03), M["skin"], subdiv=1, rough=0.0)
    for v in b.blob((0.002, 0.01, 1.737), (0.087, 0.101, 0.108), M["hair"], subdiv=2, rough=0.08, seed=731, nscale=3.0):
        if v.co.z < 1.668 + 0.5 * (v.co.y + 0.09):        # below the hairline, which rises from the nape to the ears
            v.co = skull.lerp(v.co, 0.8)                  # the cap's edge tucks in under the skin
        elif v.co.y > 0.03 and v.co.z < 1.768 + 0.05 * smoothstep(0.03, 0.09, v.co.y):
            v.co = skull.lerp(v.co, 0.7)                  # and over the brow, under the head's own hairline

    # the right arm hangs outside the cloak: a wool sleeve with shallow folds (the upper part of the cloak's
    # picture) that the sky catches, and a gloved hand, hanging loose, its palm to the thigh
    sleeve = b.cylinder((0.23, -0.02, 1.42), (0.31, 0.004, 0.975), 0.058, 0.044, segs=8, side=M["wool"], cap=M["wool"],
                        rings=4)                  # rings keep the smoothing from drawing the sleeve's end to a point
    for f in {f for ring in sleeve for v in ring for f in v.link_faces}:
        for loop in f.loops:
            uu, vv = loop[b.uv].uv
            loop[b.uv].uv = (uu / (2 * math.pi * 0.058) / 3, 0.55 + vv)
    glove((0.311, 0.006, 0.966), (0.035, 0.05, -1.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.42, spread=0.15, seed=760)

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

    # ---- what the hero shot does not see: the cloak's lining and hemmed front edges, the clasp, the tunic and
    # belt, the left arm and hand

    # The lining: the cloak is a cloth with two sides, so it shows no hollow through its opening. A second skin a
    # little inside the first, facing in: all round the skirt, where one sees past the legs to the inside of the
    # back, and higher up on the front panels by the opening
    thick = 0.012
    lining = []
    for k, level in enumerate(heights):
        xl, xr, yb, yf = (table(rows, level) for rows in (left, right, back, front))
        cx, cy = 0.5 * (xl + xr), 0.5 * (yb + yf)
        row = []
        for i, co in enumerate(cloak_co[k]):
            a = body_angle(ring_places[k][i])
            inward = Vector((math.cos(a) * (yf - yb), math.sin(a) * (xr - xl), 0.0)).normalized()
            row.append(b.bm.verts.new(co - inward * thick + Vector((0, 0, 0.004 if k == 0 else 0.0))))
        lining.append(row)
    for k in range(len(heights) - 1):
        for i in range(segs):
            j = (i + 1) % segs
            if i == opening and parted(k):
                continue
            if heights[k + 1] > 0.82 and not i_right - 3 <= i <= i_left + 2:
                continue
            f = b.bm.faces.new((lining[k][i], lining[k + 1][i], lining[k + 1][j], lining[k][j]))
            f.material_index = mi
            for loop, (ii, kk) in zip(f.loops, ((i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k))):
                loop[b.uv].uv = (cloak_u(kk, ii), (heights[kk] - heights[0]) / (heights[-1] - heights[0]))
    # the front edges are hemmed: a rolled seam down each side of the opening, from the hem to the clasp
    for col in (opening, opening + 1):
        seam = [cloak_co[k][col].lerp(lining[k][col].co, 0.5) for k in range(len(heights)) if heights[k] < clasp]
        seam.append(cloak_co[len(seam)][col].lerp(lining[len(seam)][col].co, 0.5))
        # a thin strip of the picture runs down it, the way it runs down the cloth beside it
        limb(seam, [0.0085] * len(seam), M["wool"], segs=6, around=0.04, v0=0.05 + 0.3 * (col - opening))
    # the clasp at the throat: a ring brooch of dark iron with its pin across it
    pin_at = Vector((-0.004, 0.124, 1.497))
    ring_pts = [pin_at + Vector((math.cos(a) * 0.024, 0.006 * math.sin(a) ** 2, math.sin(a) * 0.024))
                for a in (2 * math.pi * s / 14 for s in range(15))]
    tube(ring_pts, [0.0055] * len(ring_pts), M["iron"], segs=6, off=(0.0, 1.0, 0.0), gen=more)
    b.cylinder(pin_at + Vector((-0.036, 0.004, -0.012)), pin_at + Vector((0.034, 0.004, 0.012)), 0.0035, segs=6,
               side=M["steel"], cap=M["steel"])

    # The tunic: knee-length wool, gathered in by the belt, bloused a little over it, its skirt in narrow pleats
    # (the cloak's picture again, so painted folds and pleats agree, with its sewn border at the hem). Rows:
    # height, middle (x, y), half width, front, back
    tunic = ((0.72, -0.05, -0.006, 0.205, 0.125, 0.124), (0.8, -0.048, -0.006, 0.196, 0.118, 0.12),
             (0.9, -0.045, -0.006, 0.18, 0.108, 0.111), (0.98, -0.042, -0.005, 0.167, 0.101, 0.103),
             (1.035, -0.04, -0.004, 0.158, 0.097, 0.098), (1.08, -0.036, -0.004, 0.166, 0.104, 0.099),
             (1.18, -0.026, -0.004, 0.173, 0.11, 0.103), (1.28, -0.016, -0.004, 0.18, 0.117, 0.107),
             (1.36, -0.009, -0.004, 0.185, 0.117, 0.107), (1.43, -0.004, -0.005, 0.19, 0.107, 0.099),
             (1.48, -0.001, -0.006, 0.182, 0.094, 0.089), (1.52, 0.0, -0.004, 0.13, 0.076, 0.074),
             (1.56, 0.002, 0.008, 0.068, 0.062, 0.058))
    tsegs = 40

    def tunic_point(z, a, pleat=True):
        """The tunic's surface at a height z and an angle a round the body (0 at the right side, pi/2 in front)."""
        _, cx, cy, hw, fr, bk = (table(tuple((r[0], r[c]) for r in tunic), z) for c in range(6))
        swell = 0.0
        if pleat:
            if z < 0.98:
                swell = 0.013 * ((0.98 - z) / 0.26) ** 0.8 * fold(12 * a + 0.5)
            elif 1.05 < z < 1.2:
                swell = 0.004 * math.sin(math.pi * (z - 1.05) / 0.15) * (1.0 + 0.6 * fold(9 * a + 1.3))
        depth = (fr if math.sin(a) > 0 else bk) + swell
        return Vector((cx + math.cos(a) * (hw + swell), cy + math.sin(a) * depth, z))

    trows = []
    for z, *_ in tunic:
        trows.append([b.bm.verts.new(tunic_point(z, 2 * math.pi * j / tsegs)) for j in range(tsegs)])
    for k in range(len(tunic) - 1):
        for j in range(tsegs):
            jj = (j + 1) % tsegs
            f = b.bm.faces.new((trows[k][j], trows[k][jj], trows[k + 1][jj], trows[k + 1][j]))
            f.material_index = mi
            for loop, (u, kk) in zip(f.loops, ((j, k), (j + 1, k), (j + 1, k + 1), (j, k + 1))):
                loop[b.uv].uv = (2.0 * u / tsegs, 0.95 * (tunic[kk][0] - tunic[0][0]) / (tunic[-1][0] - tunic[0][0]))

    # the belt: a band of leather round the waist with a buckle of dark iron, its tongue of steel, and the strap's
    # end hanging from it; a leather pouch on the right hip
    lm = b.mi(M["leather"])
    belt = []
    for z, out in ((1.012, -0.002), (1.012, 0.009), (1.058, 0.009), (1.058, -0.002)):
        row = []
        for j in range(tsegs):
            a = 2 * math.pi * j / tsegs
            p = tunic_point(z, a, pleat=False)
            n = Vector((math.cos(a), math.sin(a), 0.0))
            row.append(b.bm.verts.new(p + n * out))
        belt.append(row)
    for k in range(3):
        for j in range(tsegs):
            jj = (j + 1) % tsegs
            f = b.bm.faces.new((belt[k][j], belt[k][jj], belt[k + 1][jj], belt[k + 1][j]))
            f.material_index = lm
            for loop, (u, kk) in zip(f.loops, ((j, k), (j + 1, k), (j + 1, k + 1), (j, k + 1))):
                loop[b.uv].uv = (6.0 * u / tsegs, 0.05 * kk)
    buckle_a = math.radians(80)
    at = tunic_point(1.035, buckle_a, pleat=False) + Vector((0, 0.012, 0))
    for dx, dz, sx, sz in ((0.0, 0.026, 0.05, 0.008), (0.0, -0.026, 0.05, 0.008), (-0.021, 0.0, 0.008, 0.06),
                           (0.021, 0.0, 0.008, 0.06)):
        b.box(at + Vector((dx, 0.0, dz)), (sx, 0.009, sz), M["iron"])
    b.box(at + Vector((-0.004, 0.004, 0.0)), (0.034, 0.004, 0.006), M["steel"])
    b.box(at + Vector((0.034, -0.002, -0.018)), (0.026, 0.006, 0.04), M["leather"], rot=(0.0, 0.35, 0.0))
    pa = math.radians(22)
    out = Vector((math.cos(pa), math.sin(pa), 0.0))
    lump(tunic_point(0.975, pa, pleat=False) + out * 0.033,
         (out, Vector((-math.sin(pa), math.cos(pa), 0.0)), Vector((0, 0, 1))),
         (0.024, 0.05, 0.055), M["leather"], subdiv=2, rough=0.12, seed=761)

    # the left arm: a wool sleeve from the shoulder, in under the cloak, to the elbow, and the forearm out under
    # the cloak's edge to the hand on the belt
    l_mid = l_shoulder.lerp(l_elbow, 0.5) + Vector((-0.008, 0.0, 0.0))
    l_fore = l_elbow.lerp(l_wrist, 0.5) + Vector((-0.006, -0.012, 0.012))
    limb([l_shoulder, l_mid, l_elbow, l_fore, l_wrist - (l_wrist - l_elbow).normalized() * 0.008],
         (0.056, 0.052, 0.05, 0.047, 0.041), M["wool"], segs=8, around=1.0 / 3.0, v0=0.55, up=(1.0, 0.0, 0.0))
    limb([l_wrist - (l_wrist - l_elbow).normalized() * 0.035, l_wrist - (l_wrist - l_elbow).normalized() * 0.002],
         (0.047, 0.046), M["wool"], segs=8, around=1.0 / 3.0, v0=0.9, up=(1.0, 0.0, 0.0))   # its cuff
    glove(l_wrist, l_hand_fwd, (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), 0.5, spread=0.05, seed=762)

    ob = b.finish("Wanderer", "Character")
    sub = ob.modifiers.new("Subdiv", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    ob.location = pos
    ob.rotation_euler = (0, 0, yaw)
    return ob


def build_head(b, mid):
    """The wanderer's head under its hair (build_character puts the hair, the ears and the neck round it): a
    weathered man's face, gaunt, with a heavy brow over deep-set eyes, high cheekbones and a strong straight nose,
    short dark hair and a short dark beard that runs from the sideburns along the jaw and over the upper lip. It
    is lathed round an upright axis through mid (the old skull's middle): a ring at every height, its distance
    from the axis at every angle read off the shape of a skull and of a face, so the head is closed all round.
    Over the face two of the rings run along the beard's edge and the hairline instead of level, so that both
    are clean curves. The back, under the hair, is the old skull's egg; the eyes are dark iron, so they take a
    glint of light under the brow."""
    def table(rows, x):
        if x <= rows[0][0]:
            return rows[0][1]
        for (x0, v0), (x1, v1) in zip(rows[:-1], rows[1:]):
            if x <= x1:
                return v0 + (v1 - v0) * (x - x0) / (x1 - x0)
        return rows[-1][1]

    def bump(x, at, width):
        return math.exp(-((x - at) / width) ** 2)

    def egg(w, shrink=0.99):
        """The old skull's half width, front and back at a height w above its middle."""
        s = math.sqrt(max(0.0, 1.0 - (w / 0.098) ** 2))
        return 0.078 * s * shrink, 0.092 * s * shrink, 0.092 * s * shrink

    # below the cheekbones the face does not follow the egg: the jaw, narrowing to the chin, and under them the
    # throat
    jaw_w = ((-0.128, 0.046), (-0.116, 0.041), (-0.104, 0.04), (-0.092, 0.045), (-0.08, 0.051), (-0.065, 0.058),
             (-0.05, 0.065), (-0.03, 0.0735))
    jaw_f = ((-0.128, 0.05), (-0.122, 0.055), (-0.116, 0.063), (-0.11, 0.073), (-0.104, 0.08), (-0.097, 0.0845),
             (-0.088, 0.0825), (-0.08, 0.0835), (-0.072, 0.0865), (-0.064, 0.085), (-0.056, 0.0875), (-0.046, 0.089),
             (-0.035, 0.0898), (-0.02, 0.0902))
    jaw_b = ((-0.128, 0.049), (-0.1, 0.05), (-0.08, 0.055), (-0.06, 0.0715))

    # The beard's upper edge and the hairline, as heights over the angle round from the front. By the ears the
    # sideburns run up into the hair; behind them both lines blend into level rings at back_edges.
    side = 1.5
    back_edges = (-0.04, 0.03)

    def edges(phi):
        ap = abs(phi)
        a = min(ap, side)
        beard_top = table(((0.0, -0.0435), (0.25, -0.0455), (0.42, -0.041), (0.7, -0.032), (1.0, -0.018),
                           (1.2, 0.0), (1.32, 0.018), (1.42, 0.03), (1.5, 0.034)), a)
        hairline = table(((0.0, 0.066), (0.45, 0.07), (0.75, 0.073), (1.0, 0.062), (1.2, 0.048), (1.35, 0.04),
                          (1.5, 0.038)), a)
        hairline += 0.0015 * math.sin(9.0 * phi + 1.0) * smoothstep(1.3, 0.9, ap)      # short locks
        k = smoothstep(side, side + 0.6, ap)
        return beard_top + (back_edges[0] - beard_top) * k, hairline + (back_edges[1] - hairline) * k

    def beard(phi, w, top):
        """How far the short beard stands off the skin, below its edge at top: thin at the edge, then fuller,
        with a moustache over the mouth, more on the chin, and uneven all over."""
        ap = abs(phi)
        if ap >= side:
            return 0.0
        t = 0.0025 + 0.0048 * smoothstep(top, top - 0.012, w) * smoothstep(side, side - 0.2, ap)
        t += 0.0032 * bump(w, -0.052, 0.006) * smoothstep(0.55, 0.3, ap)            # the moustache
        t += 0.0055 * bump(w, -0.102, 0.013) * smoothstep(0.6, 0.15, ap)            # the chin
        t += 0.0015 * noise.noise(Vector((math.sin(phi) * 30.0, math.cos(phi) * 30.0, w * 150.0)))
        t *= 1.0 - 0.9 * bump(w, -0.064, 0.0035) * smoothstep(0.32, 0.2, ap)        # the mouth shows through
        return max(0.0, t)

    def radius(phi, w):
        """The skin's distance from the axis at an angle phi round it (0 in front, positive to the figure's right)
        and a height w above the middle."""
        ew, ef, eb = egg(w)
        if w < -0.03:
            hw, fr = table(jaw_w, w), table(jaw_f, w)
        else:
            hw, fr = ew, max(ef, table(jaw_f, w) if w < -0.02 else 0.0)
        bk = eb if w > -0.06 else table(jaw_b, w)
        s, c = math.sin(phi), math.cos(phi)
        r = 1.0 / math.sqrt((s / hw) ** 2 + (c / (fr if c > 0 else bk)) ** 2)
        if c <= 0.0:
            return r
        ap = abs(phi)
        # the face's shapes, strongest in front and gone by the ears
        f = 0.0
        f += 0.0085 * bump(w, 0.027, 0.009) * bump(phi, 0.0, 0.62)                      # the brow
        f -= 0.0025 * bump(w, 0.02, 0.008) * bump(phi, 0.0, 0.12)                       # dipping over the nose
        f -= 0.0155 * bump(w, 0.007, 0.011) * bump(ap, 0.34, 0.13)                      # the eye sockets
        f += 0.003 * bump(w, 0.016, 0.004) * bump(ap, 0.34, 0.1)                        # the upper lids
        f -= 0.003 * bump(w, 0.035, 0.012) * bump(ap, 1.05, 0.15)                       # the temples
        nose = table(((-0.047, 0.0), (-0.043, 0.004), (-0.038, 0.016), (-0.033, 0.029), (-0.027, 0.033),
                      (-0.02, 0.027), (-0.012, 0.021), (0.0, 0.012), (0.012, 0.004), (0.02, 0.0)), w)
        f += nose * bump(phi, 0.0, table(((-0.043, 0.16), (-0.036, 0.15), (-0.027, 0.12), (-0.015, 0.085),
                                          (0.012, 0.08)), w))
        f += 0.009 * bump(w, -0.032, 0.007) * bump(ap, 0.18, 0.07)                      # the nostrils' wings
        f += 0.0075 * bump(w, -0.006, 0.013) * bump(ap, 0.72, 0.2)                      # the cheekbones
        f -= 0.006 * bump(w, -0.045, 0.014) * bump(ap, 0.62, 0.18)                      # the hollow cheeks
        f -= 0.0045 * bump(w, -0.064, 0.0035) * smoothstep(0.32, 0.18, ap)              # the mouth
        f += 0.006 * bump(w, -0.097, 0.009) * bump(phi, 0.0, 0.3)                       # the chin
        f += 0.004 * bump(w, -0.06, 0.02) * bump(ap, 1.1, 0.25)                         # the jaw's muscle
        f += 0.0007 * noise.noise(Vector((s * 60.0, c * 60.0, w * 60.0)))                # weathered skin
        return r + f * c ** 0.5

    # The rings: from the throat up to the beard's edge (beard), from there up to the hairline (the face, close
    # together), and on over the crown, each a share of the way between its two edges. A ring lies where the
    # mouth is. The angles round lie close together in front.
    lower = (0.0, 0.1, 0.2, 0.3, 0.39, 0.48, 0.57, 0.645, 0.70, 0.757, 0.81, 0.87, 0.935)
    middle = tuple(i / 19 for i in range(19))
    upper = (0.0, 0.25, 0.5, 0.75, 1.0)
    bottom, crown = -0.128, 0.089
    kb, kh = len(lower), len(lower) + len(middle)
    n = 48
    angles = [math.pi * s * (0.4 + 0.6 * s * s) for s in (2.0 * j / n - 1.0 for j in range(n))]
    skin, hair = b.mi(M["skin"]), b.mi(M["hair"])
    rings = []
    heights = []
    for phi in angles:
        top, line = edges(phi)
        heights.append([bottom + (top - bottom) * u for u in lower] + [top + (line - top) * u for u in middle] +
                       [line + (crown - line) * u for u in upper])
    for k in range(len(heights[0])):
        ring = []
        for j, phi in enumerate(angles):
            w = heights[j][k]
            r = radius(phi, w)
            if k <= kb:
                r += beard(phi, w, heights[j][kb])
            elif k >= kh:
                r += 0.0028           # the hair lies on the skin
            ring.append(b.bm.verts.new(mid + Vector((math.sin(phi) * r, math.cos(phi) * r, w))))
        rings.append(ring)
    tip = b.bm.verts.new(mid + Vector((0.0, 0.0, 0.097)))
    for k in range(len(rings) - 1):
        for j in range(n):
            jj = (j + 1) % n
            # the angles turn clockwise seen from above, so the faces take their corners this way round to face out
            f = b.bm.faces.new((rings[k][j], rings[k + 1][j], rings[k + 1][jj], rings[k][jj]))
            phi = 0.5 * (angles[j] + (angles[jj] if jj else math.pi))
            f.material_index = hair if (k < kb and abs(phi) < side) or k >= kh else skin
            for loop, (jx, kx) in zip(f.loops, ((j, k), (j, k + 1), (j + 1, k + 1), (j + 1, k))):
                loop[b.uv].uv = (jx * 0.12, heights[jx % n][kx] * 4.0)
    for j in range(n):
        f = b.bm.faces.new((rings[-1][(j + 1) % n], rings[-1][j], tip))
        f.material_index = hair
        for loop, u in zip(f.loops, (j + 1, j, j + 0.5)):
            loop[b.uv].uv = (u * 0.12, 0.4)
    # the eyes, deep in their sockets under the brow
    for sgn in (-1, 1):
        phi, w = 0.34 * sgn, 0.007
        r = radius(phi, w) - 0.007
        b.blob(mid + Vector((math.sin(phi) * r, math.cos(phi) * r, w)), (0.0105, 0.0105, 0.0105), M["iron"], subdiv=2,
               rough=0.0)


# ============================================================== houses
ROOF_SNOW_TILE = 1.5  # metres of roof slope covered by one tile of the roof snow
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
        b.cylinder(end - ext * 0.1, tip, 0.15, 0.06, segs=8, side=M["carving"], cap=M["carving"])
        b.blob((end + tip) / 2 + up * 0.13, (0.28, 0.12, 0.06), M["snowcap"], subdiv=2, rough=0.2, seed=seed,
               flat_bottom=True)
        return
    neck = end + (look * 0.1 + up * 0.1 if front else look * 0.8 - up * 0.45)
    dip = 0.25 * look.x         # a turn about the gable's normal that lowers a part's front end
    tilt = -0.55                # the side seen from the ford turned up to the sky and the moon, which light it
    c = neck + look * 0.3 + up * 0.12
    # the neck and the carved head are weathered silver-grey, the one pale thing against the dark forest behind
    # the hall, as the reference shows them
    b.cylinder(end - ext * 0.5, neck, 0.22, 0.19, segs=8, side=M["carving"], cap=M["carving"])
    b.box(c, (0.86, 0.34, 0.65), M["carving"], rot=(tilt, dip, 0))
    b.box(c + look * 0.1 - up * 0.49, (0.65, 0.26, 0.18), M["carving"], rot=(tilt, 2 * dip, 0))     # the lower jaw
    b.box(c - look * 0.39 + up * 0.26, (0.39, 0.1, 0.34), M["carving"], rot=(0, -2 * dip, 0))     # the crest
    b.blob(c + look * 0.08 + up * 0.33, (0.68, 0.34, 0.27), M["snowcap"], subdiv=3, rough=0.2, seed=seed, flat_bottom=True)
    if front:
        back0, back1 = c - look * 0.39, Vector((-end.x, end.y, end.z - 0.2))
        b.cylinder(back0, back1, 0.17, 0.12, segs=8, side=M["carving"], cap=M["carving"])
        snow_on_log(b, back0, back1, 0.17, seed + 1)
        b.box(Vector((0, end.y, end.z - 0.25)), (2 * abs(end.x) - 0.48, 0.22, 0.5), M["planks"])
    else:
        snow_on_log(b, end - ext * 0.5, neck, 0.2, seed + 1)


def build_hall_front(b, W, D, top, ridge_h, cross_z, rng):
    """The hall's front gable as the reference shows it, in the hall's own frame: dark upright boards with a
    king post hanging from the crossing of the barge boards (at height cross_z), a pair of tall lit windows
    over a railed balcony on two posts; under it is the double door (build_door, from build_house). The windows,
    the balcony and the door stand right of the gable's middle, where the reference has them. Returns the windows'
    lights (window_light): where each stands, just outside its pane, and the way it faces."""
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
        lights.append((c + Vector((0, -WINDOW_OUT, 0)), Vector((0, -1, 0))))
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
    return lights


# doors (build_door): the opening between the jambs, the hall's double door, the jambs' width, the top of the
# threshold above the house's ground, the clear height from the threshold up to the lintel, and the lintel's height
DOOR_WIDTH = 1.0
DOOR_WIDE = 1.94
DOOR_JAMB = 0.12
DOOR_SILL = 0.14
DOOR_CLEAR = 1.98
DOOR_LINTEL = 0.12


def build_door(b, x, y, out, width, rng, double=False):
    """A door in a log wall, in the house's frame: an opening width wide between two squared jambs, centred at x in
    the gable wall whose middle line is at y; out (+1 or -1) is the side of the wall that is outside. A heavy lintel
    lies over it with a little snow on it, a threshold under it, and a flat step stone in front, swept clear. The
    leaf (two for a double door) is of upright planks a hand in from the wall's face, with two battens across it,
    iron strap hinges and a ring. Returns the middle of the threshold's outer edge, on the ground."""
    t = 0.3                                  # the wall's thickness: a log's diameter
    zs, zc = DOOR_SILL, DOOR_SILL + DOOR_CLEAR
    face = y + out * t / 2
    for sx in (-1, 1):                       # the jambs, from the footing up to the lintel
        b.box((x + sx * (width + DOOR_JAMB) / 2, y, zc / 2), (DOOR_JAMB, t + 0.03, zc), M["darkwood"], bevel=0.012)
    b.box((x, y, zc + DOOR_LINTEL / 2), (width + 2 * DOOR_JAMB + 0.36, t - 0.02, DOOR_LINTEL), M["darkwood"], bevel=0.015)
    b.blob((x, face, zc + DOOR_LINTEL), (width / 2 + 0.2, 0.08, 0.045), M["snowcap"], subdiv=2, rough=0.25,
           seed=rng.randint(0, 999), flat_bottom=True)
    b.box((x, y + out * 0.02, zs / 2), (width + 2 * DOOR_JAMB, t + 0.06, zs), M["darkwood"], bevel=0.02)
    b.box((x, face + out * 0.33, -0.04), (width + 0.5, 0.56, 0.2), M["stone"], tile=0.8, bevel=0.04)
    for sx in (-1, 1):                       # what the broom left at the step's ends
        b.blob((x + sx * (width / 2 + 0.3), face + out * 0.33, 0.04), (0.16, 0.3, 0.06), M["snowcap"], subdiv=2,
               rough=0.3, seed=rng.randint(0, 999), flat_bottom=True)
    yl = y - out * 0.04                      # the leaf's middle line
    yo = yl + out * 0.025                    # its outer face
    leaves = ((x - width / 2, x), (x, x + width / 2)) if double else ((x - width / 2, x + width / 2),)
    for k, (x0, x1) in enumerate(leaves):
        planks = max(3, round((x1 - x0) / 0.19))
        w = (x1 - x0) / planks
        for i in range(planks):
            vs = b.box((x0 + (i + 0.5) * w, yl + out * rng.uniform(-0.006, 0.006), (zs + zc) / 2),
                       (w - 0.012, 0.05, zc - zs - 0.01), M["planks"])
            upright_uv(b, vs, 0.9)
        hinge, sx = (x0, 1) if k == 0 else (x1, -1)          # each leaf hangs from its outer edge
        for zb in (zs + 0.38, zc - 0.38):
            b.box(((x0 + x1) / 2, yo + out * 0.012, zb), (x1 - x0 - 0.05, 0.025, 0.11), M["planks"])
            L = (x1 - x0) * 0.72
            b.box((hinge + sx * L / 2, yo + out * 0.03, zb), (L, 0.012, 0.045), M["iron"])
        # the ring, on the edge away from the hinges, hanging from a little plate
        rx, rz = hinge + sx * ((x1 - x0) - 0.14), zs + 1.0
        b.box((rx, yo + out * 0.03, rz + 0.05), (0.07, 0.012, 0.09), M["iron"])
        ring = [Vector((rx + 0.05 * math.sin(a), yo + out * 0.045, rz - 0.035 + 0.05 * math.cos(a)))
                for a in (2 * math.pi * i / 10 for i in range(11))]
        for p, q in zip(ring[:-1], ring[1:]):
            b.cylinder(p, q, 0.008, segs=5, side=M["iron"])
    return Vector((x, face + out * 0.02, 0.0))


def roof_underside(x, W, wall_top, pitch, eave=0.65, th=0.34):
    """The height of a roof's underside over the point x across the house (its frame), as build_house lays the
    slabs: the eaves come down low over the long walls."""
    tanp = math.tan(math.radians(pitch))
    ridge_h = wall_top + (W / 2) * tanp
    cx = (W / 2 + eave) / 2
    return ridge_h - tanp * (abs(x) + 0.02 * cx) + th / 2 - th / (2 * math.cos(math.radians(pitch)))


def build_house(name, W=6.0, D=8.0, wall_h=2.6, pitch=40, dragon=False, grand=False, chimney=True,
                windows=((0, 1.3),), door=None, seed=0, side_windows=None, lanterns=(), porch=False, barge="darkwood",
                banks=True, bank_gaps=()):
    """Norwegian log house. Ridge runs along local Y; the front gable faces local -Y.
    windows: (x, z) on the front gable. side_windows: (side, y, z) on the long walls, or None for a
    random few. door: (gable, x) as in HOUSES, or None. lanterns: local (x, y, z) of hanging lanterns, with the
    height of a beam to hang from as a fourth number. grand: the hall's front (build_hall_front) and one carved
    dragon head on each gable (hall_finial). banks: snow along the drip lines of the eaves, but not in bank_gaps
    ((side, y0, y1): where another wing comes through). Returns the object, where its windows glow, where its
    lanterns' glass hangs (build_village gives the glass to VillageLampGlass), the top of its chimney and its door
    (the middle of the threshold's outer edge and the way out, in its frame), or None."""
    b = Builder()
    rng = random.Random(seed)
    r = 0.15
    step = 2 * r * 0.9
    over = 0.32
    n = int(wall_h / step)
    # the door's gable wall (door_sy) and the stretch of it that the opening and its jambs take, where the logs
    # stop short; the logs above the lintel run on over it
    door_sy, cut = None, None
    if door:
        door_sy = -1 if door[0] == "front" else 1
        door_x = door[1] if door_sy < 0 else -door[1]          # seen from outside, right is +x at the front
        door_w = DOOR_WIDE if grand else DOOR_WIDTH
        cut = (door_x - door_w / 2 - DOOR_JAMB, door_x + door_w / 2 + DOOR_JAMB, DOOR_SILL + DOOR_CLEAR + DOOR_LINTEL)

    def gable_log(sy, x0, x1, z, radius, seed):
        """One log of a gable wall from x0 to x1 at the height z, in two where the door's opening is."""
        spans = [(x0, x1)]
        if sy == door_sy and z - radius < cut[2] and x0 < cut[1] and x1 > cut[0]:
            spans = [(x0, cut[0]), (cut[1], x1)]
        for a, c in spans:
            if c - a > 0.1:
                b.cylinder((a, sy * D / 2, z), (c, sy * D / 2, z), radius, segs=10, side=M["logwall"], cap=M["logend"],
                           tile=1.2, jitter=0.05, seed=seed, face=LOG_PICTURE)

    # eave walls (along Y at x=+-W/2) and gable walls (along X at y=+-D/2). The courses of the gable walls sit
    # half a log higher than those of the eave walls, so the logs cross at the corners like a notched log house
    for k in range(n):
        z = r + k * step
        for sx in (-1, 1):
            b.cylinder((sx * W / 2, -D / 2 - over, z), (sx * W / 2, D / 2 + over, z), r * rng.uniform(0.92, 1.05),
                       segs=10, side=M["logwall"], cap=M["logend"], tile=1.2, jitter=0.05, seed=rng.randint(0, 9999),
                       face=LOG_PICTURE)
        for sy in (-1, 1):
            radius = r * rng.uniform(0.92, 1.05)
            gable_log(sy, -W / 2 - over, W / 2 + over, z + step / 2, radius, rng.randint(0, 9999))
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
            gable_log(sy, -half, half, z, r * 0.95, rng.randint(0, 9999))
        z += step
    # roof slabs, a foot thick: bare straw on their edges and underside, and on their tops one even layer of snow,
    # thickest at the eave, where it ends in a rounded edge over the dark butt ends of the thatch
    eave = 0.65
    gable_over = 0.55
    slope_len = (W / 2 + eave) / math.cos(math.radians(pitch))
    th = 0.34
    half_y = (D + 2 * gable_over) * 0.5

    def slope_frame(origin, x, z):
        """The matrix that lays a part modelled lying flat at the origin onto a slope: its x axis to x, z to z."""
        return Matrix.Translation(origin) @ Matrix((x, z.cross(x), z)).transposed().to_4x4()

    def heap(center, radii, reach, onto, srng, off, mat=None, uv=None, flat=True):
        """A low heap modelled lying flat within reach of the origin along x, then laid on a slope by the matrix
        onto: roof snow unless mat says otherwise, and uv(co) gives its UVs where it carries the slope's
        texture. It has few faces: Unity gets every one of them."""
        verts = b.blob(center, radii, mat or M["roof"], subdiv=2, rough=0.3, seed=srng.randint(0, 999), flat_bottom=flat,
                       uv_off=(off[0] + srng.randrange(64), off[1] + srng.randrange(64)))
        for v in verts:
            v.co.x = max(-reach, min(reach, v.co.x))
        if uv:
            for f in {f for v in verts for f in v.link_faces}:
                for loop in f.loops:
                    loop[b.uv].uv = uv(loop.vert.co)
        bmesh.ops.transform(b.bm, matrix=onto, verts=verts)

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
        u0, v0 = srng.random() * 8.0, srng.random() * 8.0

        def snow_uv(c, u0=u0, v0=v0, off=off):
            """The roof snow's tiles laid square on the slope, wherever it lies on it."""
            return off[0] + u0 + c.x / ROOF_SNOW_TILE, off[1] + v0 + c.y / ROOF_SNOW_TILE

        top_i = b.mi(M["roof"])
        for f in {f for v in vs for f in v.link_faces}:
            f.normal_update()
            if f.normal.z > 0.7:
                f.material_index = top_i
                for loop in f.loops:
                    loop[b.uv].uv = snow_uv(loop.vert.co)
        bmesh.ops.transform(b.bm, matrix=onto, verts=vs)
        # the eave: the butt ends of the thatch make a thick, uneven dark edge, and over it the snow on the slope
        # ends in a thick rounded edge that hangs a little over it
        rolls = max(2, round(2 * half_y / 3.2))
        for k in range(rolls):
            x = (k + 0.5 + srng.uniform(-0.15, 0.15)) * 2 * half_y / rolls - half_y
            heap((x, -slope_len / 2 + 0.03, 0.0), (srng.uniform(0.6, 0.75) * 2 * half_y / rolls, 0.11, th / 2 + 0.03),
                 half_y, onto, srng, off, M["thatchbare"], flat=False)
        edges = max(3, round(2 * half_y / 1.6))
        for k in range(edges):
            x = (k + 0.5 + srng.uniform(-0.1, 0.1)) * 2 * half_y / edges - half_y
            heap((x, -slope_len / 2 + 0.16, th / 2 - 0.02), (0.75 * 2 * half_y / edges, 0.2, srng.uniform(0.11, 0.14)),
                 half_y, onto, srng, off, uv=snow_uv, flat=False)
        # relief: a few low swells of snow on the lower half
        for k in range(2):
            ry = slope_len * srng.uniform(0.07, 0.11)
            heap((srng.uniform(-0.6, 0.6) * half_y, slope_len * srng.uniform(-0.32, 0.0), th / 2),
                 (ry * srng.uniform(1.4, 2.2), ry, srng.uniform(0.05, 0.08)), half_y, onto, srng, off, uv=snow_uv)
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
                # curling neck and head, carved in the same pale wood as the hall's heads so that they show
                # against the forest
                prev = p2
                ang = math.atan2(ext.z, ext.x)
                for i in range(1, 9):
                    ang += sx * -0.0 + (0.32 if sx < 0 else -0.32) * -1
                    d = Vector((math.cos(ang), 0, math.sin(ang)))
                    q = prev + d * 0.15
                    b.cylinder(prev, q, 0.12 - i * 0.006, segs=8, side=M["carving"], cap=M["carving"])
                    prev = q
                b.blob(prev, (0.24, 0.11, 0.14), M["carving"], subdiv=2, rough=0.2, seed=rng.randint(0, 99))
                b.blob(prev + Vector((0, 0, 0.14)), (0.18, 0.11, 0.07), M["snowcap"], subdiv=2, rough=0.2,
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
            lights.append((c + Vector((0, -WINDOW_OUT, 0)), Vector((0, -1, 0))))
    # side windows
    if side_windows is None:
        side_windows = [(sx, wy, 1.35) for sx in (-1, 1) for wy in (-D / 4, D / 4) if rng.random() < 0.6]
    for sx, wy, wz in side_windows:
        c = Vector((sx * (W / 2 + r + 0.02), wy, wz))
        b.box(c, (0.06, 0.62, 0.6), M["darkwood"], tile=1.0)
        b.box(c + Vector((sx * 0.02, 0, 0)), (0.03, 0.5, 0.48), M["window"], tile=0.5)
        lights.append((c + Vector((sx * (0.02 + WINDOW_OUT), 0, 0)), Vector((sx, 0, 0))))
    threshold = None
    if door:
        x = (cut[0] + cut[1]) / 2
        threshold = (build_door(b, x, door_sy * D / 2, door_sy, door_w, rng, double=grand), Vector((0, door_sy, 0)))
        if porch:
            # a small roof over the door, heavy with snow and shedding it forwards, on two braces out of the wall.
            # No posts stand in front of the door, so the ground there stays clear to walk (walkcheck.py's apron)
            fy = door_sy * (D / 2 + r + 0.02)
            pz = 2.25 if not cut else max(2.25, cut[2] + 0.06)
            tilt, fall = -door_sy * math.radians(18), math.tan(math.radians(18))
            pivot, turn = Vector((x, fy + door_sy * 0.5, pz + 0.12)), Matrix.Rotation(tilt, 3, "X")
            b.box(pivot, (2.1, 1.25, 0.1), M["thatchbare"], rot=(tilt, 0, 0), tile=1.6)
            for px in (-0.95, 0.95):
                b.cylinder((x + px, fy, pz - 0.75), (x + px, fy + door_sy * 0.85, pz + 0.06 - 0.35 * fall), 0.05,
                           segs=8, side=M["darkwood"], cap=M["darkwood"])
            # its snow, as on the roofs: a slab over the boards, rounded over at the edge it drips from
            b.box(pivot + turn @ Vector((0, 0, 0.085)), (2.04, 1.2, 0.07), M["roof"], rot=(tilt, 0, 0), tile=1.6)
            b.cylinder(pivot + turn @ Vector((-1.02, door_sy * 0.6, 0.085)), pivot + turn @ Vector((1.02, door_sy * 0.6, 0.085)),
                       0.05, segs=8, side=M["snowcap"], cap=M["snowcap"])
            rng.randint(0, 99)      # the seed its snow once took: the house's later parts keep their shapes
    # hanging lanterns: an iron cap and a frame of iron round the glass (VillageLampGlass, see build_village), the
    # lamp inside it. Each hangs on a rod from a hook: on an iron bracket out of the nearest wall, from the
    # eave over it, or from a beam (a fourth number gives its height)
    lamps = []
    for lantern in lanterns:
        c = Vector(lantern[:3])
        b.box(c + Vector((0, 0, 0.15)), (0.23, 0.23, 0.05), M["iron"], tile=1.0)
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            b.box(c + Vector((sx * 0.088, sy * 0.088, 0.0)), (0.018, 0.018, 0.27), M["iron"])
        for s in (-1, 1):
            b.box(c + Vector((0, s * 0.088, -0.125)), (0.194, 0.018, 0.02), M["iron"])
            b.box(c + Vector((s * 0.088, 0, -0.125)), (0.018, 0.194, 0.02), M["iron"])
        hook = c.z + 0.42
        under = (roof_underside(c.x, W, top, pitch, eave, th) if abs(c.x) <= W / 2 + eave and abs(c.y) <= D / 2 + gable_over
                 else float("inf"))
        if hook >= under - 0.1:
            hook = under + 0.04                      # under the eave: it hangs from the eave itself
        elif len(lantern) > 3:
            hook = lantern[3]
        else:
            # an arm out of the nearest wall face to over the lantern, with a brace under the arm
            tip = Vector((c.x, c.y, hook))
            at = min((Vector((math.copysign(W / 2 + r, c.x), max(-D / 2, min(D / 2, c.y)), hook)),
                      Vector((max(-W / 2, min(W / 2, c.x)), math.copysign(D / 2 + r, c.y), hook))),
                     key=lambda p: (p - tip).length)
            b.cylinder(at - (tip - at).normalized() * 0.04, tip + (tip - at).normalized() * 0.03, 0.014, segs=6,
                       side=M["iron"])
            b.cylinder(at - Vector((0, 0, 0.26)), at.lerp(tip, 0.7), 0.01, segs=5, side=M["iron"])
            b.box(at - Vector((0, 0, 0.12)) + (at - tip).normalized() * 0.005, (0.06, 0.06, 0.32), M["iron"])
        b.cylinder(c + Vector((0, 0, 0.17)), Vector((c.x, c.y, hook + 0.01)), 0.012, segs=5, side=M["iron"])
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
    # the snow that slides off the roof piles up in a ridge along the drip line under each eave, with a trough
    # between it and the wall where the eave keeps the snow off; a low drift lies against the back gable. Doors are
    # in the gables, so the snow in front of them is the trodden snow of their paths (build_paths)
    if banks:
        for sx in (-1, 1):
            spans = [(-D / 2 - gable_over + 0.25, D / 2 + gable_over - 0.25)]
            for side, g0, g1 in bank_gaps:
                if side == sx:
                    spans = [s for a, c in spans for s in ((a, min(c, g0)), (max(a, g1), c))]
            for a, c in spans:
                if c - a < 0.6:
                    continue
                count = max(1, round((c - a) / 2.0))
                for k in range(count):
                    yc = a + (k + 0.5) * (c - a) / count
                    b.blob((sx * (W / 2 + eave + 0.05 + rng.uniform(-0.06, 0.06)), yc, -0.06),
                           (rng.uniform(0.42, 0.55), (c - a) / count * 0.64, rng.uniform(0.26, 0.38)), M["snowcap"],
                           subdiv=2, rough=0.3, seed=rng.randint(0, 999), flat_bottom=True)
                b.blob((sx * (W / 2 + 0.36), (a + c) / 2, -0.04), (0.28, (c - a) / 2 - 0.2, 0.13), M["snowcap"], subdiv=2,
                       rough=0.3, seed=rng.randint(0, 999), flat_bottom=True)
        if door_sy != 1:
            b.blob((0, D / 2 + 0.25, 0.0), (W / 2 + 0.5, 0.5, 0.3), M["snowcap"], subdiv=3, rough=0.25,
                   seed=rng.randint(0, 99), flat_bottom=True)
    # stone footing
    b.box((0, 0, -0.15), (W + 0.5, D + 0.5, 0.5), M["stone"], tile=0.8, bevel=0.05)
    ob = b.finish(name, "Village")
    return ob, lights, lamps, chimney_top, threshold


# ============================================================== spruce trees
def build_spruce(name, height=14.0, seed=0, lod=1.0, narrow=1.0, start=1.6, skirt=0.0, needles="needles", trunk=1.0,
                 tiers=1.0, segs=4):
    """A spruce of the near forest: a trunk, and whorls of boughs up it, each bough a card of needles that droops
    towards its tip, about half of them with snow along their top. narrow scales the boughs' reach, lod how many
    boughs a whorl has; tiers above 1 sets the whorls further apart, so the crown shows in layers; segs is how many
    quads a bough's card bends in."""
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
            nseg = segs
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
        z += rng.uniform(0.3, 0.45) * (height / 14) ** 0.5 * tiers
        whorl += 1
    # tip
    b.cylinder((0, 0, height - 0.3), (0, 0, height + 0.6), 0.03, 0.005, segs=6, side=M["bark"])
    ob = b.finish(name, "TreeProtos", smooth=False)
    return ob


# the snow-laden middle of spruce_snow.png, where the clumps lie close but still apart: (u0, v0, u1, v1)
SNOW_CLUMPS = (0.3, 0.1, 0.7, 0.8)


def build_edge_spruce(name, height=18.0, seed=0, start=2.6, reach=0.72, spacing=0.32, boughs=9, taper=1.0, trunk=0.22,
                      snow=0.85):
    """A tall spruce at the edge of the wood, close to the hero camera: a slim trunk, bare for its first metres,
    then short boughs in tiers that stand apart, so the sky shows between them. A bough reaches out nearly
    level and droops at its tip; it is rolled about its length, so its spray shows from the side as well as
    from above. Most boughs carry two clumps of snow along their top, short ridges stood up on edge: the hero
    camera looks up at these boughs, and a flat layer of snow would hide behind the needles. start: the
    height of the lowest tier; reach: the length of its boughs; spacing: the height from one tier to the
    next; boughs: how many boughs the lowest tier has; taper: below 1, the boughs shorten faster over the lower
    part of the tree, so its crown narrows within the hero shot as the reference's does. The needles are rimed
    with hoar frost, so the boughs read grey-blue against the dusk as the reference's do, and not black."""
    b = Builder()
    rng = random.Random(seed)
    up = Vector((0, 0, 1))
    b.cylinder((0, 0, -0.5), (0, 0, height), 0.22 * height / 14 * trunk, 0.02, segs=8, side=M["bark"], tile=1.0, rings=4)
    su0, sv0, su1, sv1 = SNOW_CLUMPS
    z = start
    tier = 0
    while z < height - 0.6:
        t = (z - start) / (height - start)
        count = max(5, round(boughs * (1.0 - 0.45 * t)))
        for i in range(count):
            a = 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / count + tier * 2.4
            d = Vector((math.cos(a), math.sin(a), 0))
            side = Vector((-d.y, d.x, 0))
            cone = 0.75 * max(0.0, 1.0 - t / taper) + 0.25 * (1.0 - t) if taper < 1.0 else 1.0 - t
            length = (reach * cone ** 0.9 + 0.2) * rng.uniform(0.8, 1.1)
            droop = rng.uniform(0.2, 0.35)
            roll = math.radians(rng.uniform(15, 35)) * rng.choice((-1, 1))

            def along(u, lift=0.0):
                return Vector((0, 0, z + lift)) + d * (length * u) + up * (length * (0.1 * u - droop * u ** 2.5))

            b.quad_strip([along(k / 4) for k in range(5)], [length * 0.5] * 5, [side * math.cos(roll) + up * math.sin(roll)] * 5,
                         M["needlesfrost"])
            if rng.random() < snow:
                tip = math.radians(rng.uniform(55, 75))
                edge = side * (math.cos(tip) * rng.choice((-1, 1))) + up * math.sin(tip)
                # one clump on the inner half of the bough and one on the outer, with a gap of dark needles
                # between them; each takes its own half of the snow picture
                for k, (u0, u1) in enumerate(((0.1, 0.5), (0.55, 0.95))):
                    a0, a1 = u0 + rng.uniform(0.0, 0.12), u1 - rng.uniform(0.0, 0.12)
                    w = length * rng.uniform(0.16, 0.22)
                    pts = [along(a0 + (a1 - a0) * j / 2, 0.02 + 0.5 * w * math.sin(tip)) for j in range(3)]
                    left, _ = b.quad_strip(pts, [w * 0.45, w, w * 0.45], [edge] * 3, M["needlesnow"])
                    v0, v1 = sv0 + (sv1 - sv0) * k / 2, sv0 + (sv1 - sv0) * (k + 1) / 2
                    for f in {f for v in left for f in v.link_faces}:
                        for loop in f.loops:
                            u, v = loop[b.uv].uv
                            loop[b.uv].uv = (su0 + (su1 - su0) * u, v0 + (v1 - v0) * v)
        z += spacing * rng.uniform(0.85, 1.15) * (1.0 - 0.3 * t)
        tier += 1
    b.cylinder((0, 0, height - 0.6), (0, 0, height + 0.4), 0.03, 0.005, segs=6, side=M["bark"])
    return b.finish(name, "TreeProtos", smooth=False)


# The solid part of the snow picture. Seen from 40 m and more, a whole card's feathered picture averages out to a
# grey veil, so the far spruces take their snow from this alone.
SNOW_SOLID = (0.309, 0.126, 0.355, 0.36)    # the most thickly covered strip of spruce_snow.png: (u0, v0, u1, v1)


def build_far_spruce(name, height=18.0, seed=0, narrow=1.0, boughs=16, snow=0.65, spacing=1.0):
    """A spruce of the forest more than 40 m from where anyone walks, where the cards of build_spruce would read as
    giant feathers. A dark green core (M["core"]) keeps the crown solid between the boughs. The boughs
    hang 15 to 40 degrees, so their upper side faces the camera, which sees them from level or below, and the tiers
    stand apart by most of a bough's drop, so each reads on its own. The snow is a ribbon along the top of a bough,
    cut from solid snow, so it stays a crisp pale shape. spacing is the gap between tiers as a share of that: less
    gives a fuller crown. narrow is how much broader than usual the crown is at its foot; it tapers to the usual
    top, so a broad spruce still ends in a point."""
    b = Builder()
    rng = random.Random(seed)
    b.cylinder((0, 0, -0.5), (0, 0, height), 0.22 * height / 14, 0.02, segs=8, side=M["bark"], tile=1.0, rings=4)
    reach = (height * 0.17 + 0.3) * narrow          # the longest bough, at the foot of the crown
    b.cylinder((0, 0, 0.8), (0, 0, height - 0.5), reach * 0.36, 0.02, segs=8, side=M["core"])
    z = 1.3 + rng.uniform(0, 0.4)
    tier = 0
    while z < height - 0.4:
        t = (z - 1.0) / (height - 1.0)
        length = ((0.2 + 0.8 * (1 - t) ** 1.1) * height * 0.17 + 0.3) * (1 + (narrow - 1) * (1 - t))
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
        z += max(0.45, 0.42 * length * spacing) + rng.uniform(0, 0.12)
        tier += 1
    b.cylinder((0, 0, height - 0.3), (0, 0, height + 0.6), 0.03, 0.005, segs=6, side=M["bark"])
    return b.finish(name, "TreeProtos", smooth=False)


# ============================================================== backdrop
# The ring of mountains round the valley, the far hills beyond it and the moon. mountain_ring.py gives the ring's
# shape by bearing round the middle of the valley, and texgen.py paints its picture from the same tables. North of
# the valley the placement frame sees the crest on the skyline the hero shot has always shown.
RING_STEP = 0.375               # degrees of bearing between the ring's columns
RING_SECTORS = 24               # the ring is built in this many pieces, so that a view draws only those it faces
RING_HOLLOW_ROWS = 5            # rows of snow from the terrain's edge, down into the hollow and up to the forest
RING_CLIMB_ROWS = 22            # rows of the climb from the forest's edge to the crest, closer together near the top
RING_BACK_ROWS = 3              # rows of the far side


def square_edge():
    """The terrain's outer edge: every point the terrain's tiles have on it (terrain_tiles), as (bearing round
    mountain_ring.CENTRE, x, y, height), in order of bearing from due south."""
    x0, x1, y0, y1 = SKIRT_X[0], SKIRT_X[-1], SKIRT_Y[0], SKIRT_Y[-1]
    pts = set()
    for _, tx0, tx1, ty0, ty1, xs, ys in terrain_tiles():
        if tx0 == x0:
            pts.update((x0, y) for y in ys)
        if tx1 == x1:
            pts.update((x1, y) for y in ys)
        if ty0 == y0:
            pts.update((x, y0) for x in xs)
        if ty1 == y1:
            pts.update((x, y1) for x in xs)
    cx, cy = mountain_ring.CENTRE
    return sorted((math.degrees(math.atan2(x - cx, y - cy)), x, y, ground_height(x, y)) for x, y in pts)


def ground_normal(x, y, d=2.0):
    """The ground's normal at (x, y), from ground_height."""
    n = Vector((ground_height(x - d, y) - ground_height(x + d, y), ground_height(x, y - d) - ground_height(x, y + d),
                2.0 * d))
    return n.normalized()


def build_mountains():
    """The ring of mountains round the valley (mountain_ring.py), in RING_SECTORS pieces named Mountains_00 to
    Mountains_23, clockwise from due south. Along each bearing it starts on the terrain's outer edge, on the very
    points and lines the terrain has there, and runs on as snow at the slope the ground has there (the terrain's
    Snow, laid on as the terrain lays it, and its rock where it is steep) down into a hollow and up to the
    forest's edge; then it climbs to the crest, painted (texgen.mountain: U by bearing, V by how high the
    placement frame's eye looks to see a point, mountain_ring.uv_v), and falls away behind it. The normals are
    taken over the whole ring, so no seam shows where its pieces meet, and on the terrain's edge they are the
    ground's own."""
    ring = mountain_ring
    eye, _ = frame_ray(0.5, 0.5)
    # the ring's tables are laid out for this frame and this square: they must be the same as the scene's
    assert (eye - Vector(ring.EYE)).length < 1e-6
    assert (PLACE_YAW_RIGHT, PLACE_PITCH_DOWN, PLACE_LENS, PLACE_SENSOR) == \
        (ring.YAW, ring.PITCH, ring.LENS, ring.SENSOR)
    assert (SKIRT_X[0], SKIRT_X[-1], SKIRT_Y[0], SKIRT_Y[-1]) == ring.SQUARE
    uv_rng()            # as every object does, so the objects after it keep their tile versions
    cx, cy = ring.CENTRE
    cols = int(round(360.0 / RING_STEP))
    per = cols // RING_SECTORS
    edge = square_edge()
    coords, normals, fixed = [], [], {}

    def vert(p, n=None):
        coords.append(tuple(p))
        if n is not None:
            fixed[len(coords) - 1] = tuple(n)
        return len(coords) - 1

    def on_edge(theta):
        """The point of the terrain's edge at a bearing, on the straight line between the terrain's two points
        either side of it, and its height there."""
        r0 = ring.square_radius(theta)
        x, y = ring.at_bearing(theta, r0)
        k = 0
        while k < len(edge) and edge[k][0] < theta:
            k += 1
        a, b = edge[(k - 1) % len(edge)], edge[k % len(edge)]
        span = math.hypot(b[1] - a[1], b[2] - a[2])
        s = math.hypot(x - a[1], y - a[2]) / span if span > 0 else 0.0
        return r0, x, y, a[3] + (b[3] - a[3]) * s

    # the columns: their points from the terrain's edge out over the crest, and the climb's V
    thetas = [-180.0 + i * RING_STEP for i in range(cols)]
    grid, vs = [], []
    hollow_rows = RING_HOLLOW_ROWS
    for theta in thetas:
        r0, x0, y0, z0 = on_edge(theta)
        top = ring.crest(theta)
        rf, zf = ring.forest_edge(theta)
        out = Vector((math.sin(math.radians(theta)), math.cos(math.radians(theta))))
        # the ground's slope outwards at the edge, which the snow keeps as it runs on
        s0 = max(-1.0, min(1.0, (z0 - ground_height(x0 - out.x * 4.0, y0 - out.y * 4.0)) / 4.0))
        col = [vert((x0, y0, z0), ground_normal(x0, y0))]
        vcol = [0.0]
        span = rf - r0
        for j in range(1, hollow_rows + 1):
            t = j / hollow_rows
            # from the edge at the ground's own slope, down into the hollow and level again at the forest's edge
            z = (2 * t ** 3 - 3 * t * t + 1) * z0 + (t ** 3 - 2 * t * t + t) * span * s0 + (3 * t * t - 2 * t ** 3) * zf
            x, y = ring.at_bearing(theta, r0 + span * t)
            col.append(vert((x, y, max(z, -1.5))))
            vcol.append(0.0)
        for j in range(1, RING_CLIMB_ROWS + 1):
            r = rf + (top[0] - rf) * (j / RING_CLIMB_ROWS) ** 0.7
            z = ring.ring_height(theta, r, (rf, zf), top)
            x, y = ring.at_bearing(theta, r)
            col.append(vert((x, y, z)))
            vcol.append(ring.uv_v(theta, r, z, (rf, zf), top))
        for j in range(1, RING_BACK_ROWS + 1):
            r = top[0] + ring.BACK * j / RING_BACK_ROWS
            z = ring.ring_height(theta, r, (rf, zf), top)
            x, y = ring.at_bearing(theta, r)
            col.append(vert((x, y, z)))
            vcol.append(ring.uv_v(theta, r, z, (rf, zf), top))
        grid.append(col)
        vs.append(vcol)
    # the terrain's own points on its edge, between the columns' first points, so the ring meets the terrain on
    # every one of its points
    extra = [[] for _ in range(cols)]
    for theta, x, y, z in edge:
        i = int(math.floor((theta + 180.0) / RING_STEP + 1e-9)) % cols
        if abs(theta - thetas[i]) < 1e-6 or abs(theta - (thetas[i] + RING_STEP)) < 1e-6:
            continue
        extra[i].append((theta, vert((x, y, z), ground_normal(x, y))))

    faces = []      # (sector, material, [(vertex, uv)])
    for i in range(cols):
        j_ = (i + 1) % cols
        th0, th1 = thetas[i], thetas[i] + RING_STEP
        u0, u1 = (th0 + 180.0) / 360.0, (th1 + 180.0) / 360.0
        sector = i // per
        lower = [(th0, grid[i][0])] + extra[i] + [(th1, grid[j_][0])]
        upper = [(th0, grid[i][1]), (th1, grid[j_][1])]
        rows = [(tri, None) for tri in _strip(lower, upper)]
        rows += [((grid[i][k], grid[j_][k], grid[j_][k + 1], grid[i][k + 1]), k) for k in range(1, len(grid[i]) - 1)]
        for f, k in rows:
            if k is not None and k >= hollow_rows:
                # the climb and the far side: the painted picture
                uv = {grid[i][k]: (u0, vs[i][k]), grid[j_][k]: (u1, vs[j_][k]),
                      grid[j_][k + 1]: (u1, vs[j_][k + 1]), grid[i][k + 1]: (u0, vs[i][k + 1])}
                faces.append((sector, "mountain", [(g, uv[g]) for g in f]))
                continue
            p = [Vector(coords[g]) for g in f]
            n = (p[1] - p[0]).cross(p[2] - p[0])
            steep = math.degrees(math.acos(max(-1.0, min(1.0, abs(n.z) / max(n.length, 1e-9))))) > ROCK_SLOPE + 4.0
            if steep:
                # the rock's picture laid on from the side the face looks to most, as on the terrain
                side = abs(n.x) >= abs(n.y)
                faces.append((sector, "cliff", [(g, (q.y / 4.0 if side else q.x / 4.0, q.z / 4.0))
                                                for g, q in zip(f, p)]))
            else:
                faces.append((sector, "snow", [(g, (q.x / 3.0, q.y / 3.0)) for g, q in zip(f, p)]))
    # every face turned up, the way the valley sees it
    for k, (sector, mat, corners) in enumerate(faces):
        area = 0.0
        for (a, _), (b, _) in zip(corners, corners[1:] + corners[:1]):
            area += coords[a][0] * coords[b][1] - coords[b][0] * coords[a][1]
        if area < 0.0:
            faces[k] = (sector, mat, corners[::-1])
    # the normals of the whole ring, and on the terrain's edge the ground's
    whole = bpy.data.meshes.new("RingWhole")
    whole.from_pydata(coords, [], [[g for g, _ in c] for _, _, c in faces])
    ring_normals = [tuple(v.normal) for v in whole.vertices]
    bpy.data.meshes.remove(whole)
    for g, n in fixed.items():
        ring_normals[g] = n
    made = []
    for sector in range(RING_SECTORS):
        mine = [(mat, c) for s, mat, c in faces if s == sector]
        used = sorted({g for _, c in mine for g, _ in c})
        local = {g: k for k, g in enumerate(used)}
        me = bpy.data.meshes.new("Mountains_%02d" % sector)
        me.from_pydata([coords[g] for g in used], [], [[local[g] for g, _ in c] for _, c in mine])
        names = [m for m in ("mountain", "snow", "cliff") if any(mat == m for mat, _ in mine)]
        for m in names:
            me.materials.append(M[m])
        me.polygons.foreach_set("material_index", [names.index(mat) for mat, _ in mine])
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", [t for _, c in mine for _, uv in c for t in uv])
        me.shade_smooth()
        me.normals_split_custom_set_from_vertices([ring_normals[g] for g in used])
        ob = bpy.data.objects.new(me.name, me)
        coll("Backdrop").objects.link(ob)
        made.append(ob)
    return made


def build_far_hills():
    """The far hills beyond the ring, all round it (mountain_ring.far_hills): a band FAR_R out from the middle of
    the valley, standing on ground below anything the valley sees there. They are lower than the ring's crest
    except over the low hills under the afterglow, where the hero shot has always shown them, so only there do
    they show. Haze lit by the glow veils hills that far off, so the band is one flat mauve-grey (M["farhills"]),
    lighter than the near ridge."""
    ring = mountain_ring
    b = Builder()
    mi = b.mi(M["farhills"])
    edge = []
    for i in range(360):
        theta = -180.0 + i
        x, y = ring.at_bearing(theta, ring.FAR_R)
        edge.append((b.bm.verts.new((x, y, ring.far_hills(theta))), b.bm.verts.new((x, y, -10.0))))
    for k in range(360):
        (top0, foot0), (top1, foot1) = edge[k], edge[(k + 1) % 360]
        # facing the valley
        f = b.bm.faces.new((foot0, foot1, top1, top0))
        f.material_index = mi
        u0, u1 = k / 360.0, (k + 1) / 360.0
        for loop, uv in zip(f.loops, ((u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0))):
            loop[b.uv].uv = uv
    return b.finish("FarHills", "Backdrop", smooth=False)


# The moon, where the hero shot has always shown it: its bearing and elevation from the placement frame's eye
# (degrees), and how wide it looks
MOON_AZ = -7.589
MOON_EL = 10.696
MOON_WIDTH = 1.436
MOON_DIR = Vector((math.sin(math.radians(MOON_AZ)) * math.cos(math.radians(MOON_EL)),
                   math.cos(math.radians(MOON_AZ)) * math.cos(math.radians(MOON_EL)), math.sin(math.radians(MOON_EL))))
# How far from the camera it stands: inside the sky dome of the Unity scene (950 m). Some of the ring's crest is
# farther off than that from some places, but the moon stands higher in the sky than any crest seen from the
# valley, so nothing ever comes between.
MOON_DISTANCE = 900.0


def build_moon():
    """The moon at infinity: a picture facing the camera MOON_DISTANCE out along MOON_DIR from it, which keeps that
    place whatever camera renders (follow_camera; in Unity it is a child of the sky dome, which follows the camera).
    So every view sees it at the same bearing and elevation, MOON_AZ and MOON_EL."""
    b = Builder()
    mi = b.mi(M["moon"])
    right = Vector((math.cos(math.radians(MOON_AZ)), -math.sin(math.radians(MOON_AZ)), 0.0))
    up = right.cross(MOON_DIR)
    s = MOON_DISTANCE * math.tan(math.radians(MOON_WIDTH / 2.0))
    v = [b.bm.verts.new((right * x + up * y) * s) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    f = b.bm.faces.new(v)
    f.material_index = mi
    for loop, uv in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop[b.uv].uv = uv
    offset = MOON_DIR * MOON_DISTANCE
    ob = b.finish("Moon", "Backdrop", loc=offset, smooth=False)
    # where it stands from the camera: export_unity.py hands this to Unity, which hangs it on the sky dome
    ob["follows_camera"] = list(offset)
    return ob


def follow_camera(cam):
    """Ties what stands at infinity (the moon) to the camera, at its own offset from it, wherever a view puts the
    camera (views_common.Stage moves the scene camera)."""
    for ob in bpy.data.objects:
        if "follows_camera" in ob:
            c = ob.constraints.new("COPY_LOCATION")
            c.target = cam
            c.use_offset = True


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
    """mirrored=False: mirrors (the water, the ice) do not see the bare lamp, only the glass or the window it burns
    in, which shows its glow itself: seeing both would count its light twice in the reflection."""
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


# A lit window's light. The panes glow with the fire inside (the "window" material), and each throws its light out
# through the glass: a spot lamp just outside the pane, facing straight out, its cone so wide and so soft that its
# light runs out towards the wall itself. So it lights the snow under and in front of the window, the sill and the
# eaves above it, and leaves the logs round the window dark, as the light from a pane does, the same from every
# side. Its light fades out between WINDOW_FADE metres, as the Unity light ends at its range.
WINDOW_POWER = 400.0        # watts, counted as for a lamp that shines all round: about a quarter of it gets out
WINDOW_COLOR = (1.0, 0.36, 0.06)
WINDOW_CONE = 150.0         # degrees across
WINDOW_RADIUS = 0.2         # about as wide as a pane, so its shadows are soft
WINDOW_OUT = 0.06           # metres in front of the middle of its pane
WINDOW_FADE = (5.0, 8.0)


def window_light(name, loc, outward):
    """A window's light (see WINDOW_POWER): a spot lamp at loc, facing outward."""
    ld = bpy.data.lights.new(name, "SPOT")
    ld.energy = WINDOW_POWER
    ld.color = WINDOW_COLOR
    ld.shadow_soft_size = WINDOW_RADIUS
    ld.spot_size = math.radians(WINDOW_CONE)
    ld.spot_blend = 1.0
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    ob.rotation_euler = outward.to_track_quat("-Z", "Y").to_euler()
    ob.visible_camera = False       # the pane shows the glow, not the lamp
    ob.visible_glossy = False       # mirrors see the glowing pane, which counts its light once
    coll("Lights").objects.link(ob)
    limit_range(ob, *WINDOW_FADE)
    # In Unity it casts no shadows: its cookie holds how far its light gets in each direction before it meets
    # something (export_unity.spot_light), which keeps the pool where the Blender one lies
    ob["shadows"] = False
    LAYOUT["lights"].append(dict(name=name, pos=list(loc), energy=WINDOW_POWER, color=list(WINDOW_COLOR), kind="spot",
                                 dir=list(outward)))
    return ob


# ============================================================== the forest
# The forest is laid out in world space, from the lie of the land and from where people walk, never from a camera,
# so that it closes the valley on every side whichever way one looks. place_forest throws candidate trees over the
# whole terrain and keeps each with the forest's density at its place (forest_site):
#   - the open ground stays clear: the clearings round the village and the ford, the road (on south through
#     Oldroot Edge as well), the zone's paths and walk routes, the ford, its reserved spots, the houses, the
#     gate's corridor and a strip of snow along the water. The forest's edge wanders in and out of the open
#     ground's own edge (EDGE_RAG), and in front of it young spruces stand scattered (EDGE_BAND);
#   - the forest has glades with ragged edges (GLADE), and between them clumps where the trees stand closer;
#     it thins on steep ground and gives out on bare rock and high on the mountains (TREELINE);
#   - in the wet pass north-west of the lake it is a fen of stunted spruce (FEN), low by the lake and taller up
#     the pass, so the afterglow over the pass shows above the trees from the ford (the old hero shot) and the
#     forest still closes the valley to the north.
# How tall a tree grows follows the age of its stand, a slow noise, with old stands (OLD_STANDS) where Oldroot
# Edge reaches into the valley: on the south bank and along the road, in the woods on the near bank west of the
# ford, and on the rise behind the village. An old stand's edge comes closer to the open ground and is more
# sharply drawn. Big trees are placed first, each keeping its room (tree_room), and the young ones fill the gaps.
#
# What a tree is made of depends on how near a player can come to it: within NEAR_REACH metres of walkable ground
# (inside the boundary or the gate's corridor) it is a near spruce (build_spruce), further off a far spruce
# (build_far_spruce), and beyond FAR_REACH Unity only ever draws its cards (build_tree_lods). Each tree carries
# that class, its trunk's radius and whether one can walk into it, for the Unity export.
FOREST_SEED = 99
# The clearings the forest stands back from (outlines, metres): the village on its point of land with its lanes
# and yards, and the meadow on the south bank round the ford, the croft and the start of the road.
VILLAGE_CLEARING = [(8.0, 4.0), (24.0, 2.0), (34.0, 0.0), (42.0, 4.0), (46.0, 12.0), (45.0, 22.0), (42.0, 32.0),
                    (39.0, 42.0), (36.0, 52.0), (30.0, 58.0), (22.0, 60.0), (16.0, 60.0), (11.0, 63.0), (4.0, 67.0),
                    (-4.0, 66.0), (-6.0, 58.0), (0.0, 40.0)]
FORD_MEADOW = [(-6.0, 9.0), (-6.5, 4.0), (-11.0, 0.0), (-14.0, -5.0), (-15.0, -12.0), (-13.0, -19.0), (-6.0, -19.0),
               (2.0, -17.0), (10.0, -16.0), (12.0, -10.0), (8.0, -3.0), (4.0, 4.0)]
# metres either side of a line people walk along that stay open: the road, a path or walk route, the ford
ROAD_OPEN = 3.0
PATH_OPEN = 1.8
FORD_OPEN = 3.0
# the open snow along the water: from its narrowest to its widest (metres)
SHORE_OPEN = (2.0, 5.0)
# the forest's edge wanders up to about this many metres in from the open ground's own edge, in tongues and
# bays (less in an old stand)
EDGE_RAG = 6.0
# how deep (metres) the band of scattered young spruces in front of the closed forest is, narrowest to widest,
# and how thickly they stand at its front (the share of candidates that grow there)
EDGE_BAND = (2.0, 6.0)
EDGE_SCATTER = 0.16
# the glades: where the forest's glade noise is below the first number there are none, above the second the
# forest is closed
GLADE = (-0.44, -0.30)
# old stands: (x, y, radius across x, radius across y, the least age of their trees) of the woods on the near bank
# west of the ford (trees of every age, as the old hero shot had them) and of the rise behind the village; and
# south of this y, within the strip that runs on to Oldroot Edge, the forest is old (OLDROOT_AGE)
OLD_STANDS = ((-19.0, 13.0, 17.0, 11.0, 0.5), (20.0, 82.0, 30.0, 16.0, 0.8))
OLDROOT_Y = (0.0, -18.0)
OLDROOT_AGE = 0.8
# Where people walk the forest is open woodland, its trees standing WOODLAND[2] times as far apart as in the closed
# forest, so that one can walk between them and the follow camera behind the player stays out of their crowns;
# the closed forest begins between WOODLAND[0] and WOODLAND[1] metres outside the boundary, out of the reach of the
# camera of a player at the boundary (along the gate's corridor, where the camera follows the road, at once). The
# woodland is mostly of slender spruces (NEAR_KINDS), whose crowns the camera meets less often.
WOODLAND = (8.0, 20.0, 1.6)
# the fen: west of this line (a point on it, and how far east it leans per metre north) in the low pass north of
# the water, the trees stand stunted: at most FEN_TOP[0] metres tall by the lake, FEN_TOP[1] more per metre north
# of FEN_TOP[2], and never above FEN_TOP[3] (seen from the ford, their tops stay under the afterglow)
FEN = ((1.0, 60.0), 0.05)
FEN_TOP = (5.0, 0.05, 58.0, 17.0)
TREELINE = (55.0, 95.0)     # metres above the valley floor over which the forest gives out
SLOPE_THIN = (24.0, 36.0)   # degrees over which it thins on steep ground (it never stands on bare rock)
NEAR_REACH = 40.0           # see above: near spruces within this many metres of walkable ground
FAR_REACH = 250.0           # and far spruces within this; beyond it, cards only in Unity
# the two tall spruces on the near left of the old hero shot, their trunks straight up through the picture: where
# they stand, how tall they are and how they are turned (radians)
LANDMARK_TREES = (("Spruce_Slim", -7.374, 12.9, 26.0, 4.08), ("Spruce_Edge", -7.85, 10.395, 23.0, 0.8))
# which near and far spruces the forest mixes, and how often: the near ones in the closed forest and in the
# woodland (young trees are Spruce_Young; the broad and the low far spruces stand in for old giants and stunted
# trees)
NEAR_KINDS = (("Spruce_A", 0.22, 0.12), ("Spruce_B", 0.22, 0.12), ("Spruce_C", 0.16, 0.08), ("Spruce_Near", 0.28, 0.38),
              ("Spruce_Tall", 0.12, 0.3))
FAR_KINDS = (("Spruce_Far_A", 0.34), ("Spruce_Far_B", 0.33), ("Spruce_Far_C", 0.33))
YOUNG_BELOW = 6.5           # a near tree lower than this is a young spruce
# the height each prototype is built at (the instances are scaled from it)
PROTO_HEIGHT = {"Spruce_Young": 5.0}


def poly_distance(x, y, poly):
    """Metres from a closed outline, negative inside it."""
    inside = False
    best = 1e18
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if (ay > y) != (by > y) and x < ax + (bx - ax) * (y - ay) / (by - ay):
            inside = not inside
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = ((x - ax) * dx + (y - ay) * dy) / L2 if L2 > 0.0 else 0.0
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        d = (x - ax - dx * t) ** 2 + (y - ay - dy * t) ** 2
        if d < best:
            best = d
    best = math.sqrt(best)
    return -best if inside else best


class OpenGround:
    """How far a point lies from the open ground the forest stands back from, in metres (negative inside it), as
    two numbers: from the clearings and the round open places (the zone's reserved spots, the houses' level
    ground), and from the lines people walk along (the road, the paths and walk routes, the ford) and the gate's
    corridor, whose edges the forest keeps more closely. The water is apart (forest_site)."""

    REACH = 30.0                # further than this from a piece, its exact distance does not matter

    def __init__(self):
        r = self.REACH
        self.polys = []
        for poly in (VILLAGE_CLEARING, FORD_MEADOW):
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            self.polys.append((min(xs) - r, max(xs) + r, min(ys) - r, max(ys) + r, poly))
        lines = [(ROAD, ROAD_OPEN), (ZONE["ford_band"], FORD_OPEN)]
        lines += [(pts, PATH_OPEN) for pts in ZONE["paths"].values()]
        lines += [(pts, PATH_OPEN) for pts in ZONE["routes"].values()]
        self.segs = []
        for pts, half in lines:
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                self.segs.append((min(ax, bx) - r, max(ax, bx) + r, min(ay, by) - r, max(ay, by) + r,
                                  ax, ay, bx - ax, by - ay, half))
        self.spots = []
        for spot in ZONE["reserved"]:
            sx, sy = spot["pos"]
            if spot["kind"] == "circle":
                rad = spot["r"] + 2.5
            elif spot["kind"] == "box":
                rad = 0.5 * math.hypot(*spot["size"]) + 2.5
            else:
                rad = 5.0
            self.spots.append((sx, sy, rad))
        self.spots += [(px, py, pr + blend) for px, py, pr, pz, blend in PADS]

    def distance(self, x, y, rim):
        """(from the clearings and spots, from the lines and the corridor); rim: _RIM_INDEX's distance there."""
        area = line = 1e9
        for x0, x1, y0, y1, poly in self.polys:
            if x0 <= x <= x1 and y0 <= y <= y1:
                area = min(area, poly_distance(x, y, poly))
        for sx, sy, rad in self.spots:
            d = math.hypot(x - sx, y - sy) - rad
            if d < area:
                area = d
        for x0, x1, y0, y1, ax, ay, dx, dy, half in self.segs:
            if x0 <= x <= x1 and y0 <= y <= y1:
                L2 = dx * dx + dy * dy
                t = ((x - ax) * dx + (y - ay) * dy) / L2 if L2 > 0.0 else 0.0
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                d = math.hypot(x - ax - dx * t, y - ay - dy * t) - half
                if d < line:
                    line = d
        # the gate's corridor: south of the valley the walkable ground is the road's corridor alone
        if y < -37.0:
            line = min(line, -rim - 0.5)
        return area, line


class TerrainProbe:
    """Straight down onto the terrain as built (its tiles' faces): (height, upward part of the face's normal,
    whether the face is rock, bare or with crags on it) at a point, or None off the terrain."""

    def __init__(self):
        import numpy as np
        from mathutils.bvhtree import BVHTree
        verts, polys, rock = [], [], []
        for ob in terrain_objects():
            me = ob.data
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            lv = np.empty(len(me.loops), np.int64)
            me.loops.foreach_get("vertex_index", lv)
            start = np.empty(len(me.polygons), np.int64)
            me.polygons.foreach_get("loop_start", start)
            total = np.empty(len(me.polygons), np.int64)
            me.polygons.foreach_get("loop_total", total)
            crag = np.zeros(len(me.polygons), bool)
            me.attributes["crag"].data.foreach_get("value", crag)
            base = len(verts)
            verts.extend(map(tuple, co.reshape(-1, 3).tolist()))        # the tiles stand at the origin, unturned
            lv = (lv + base).tolist()
            polys.extend(lv[s:s + t] for s, t in zip(start.tolist(), total.tolist()))
            rock.extend(crag.tolist())
        self.bvh = BVHTree.FromPolygons(verts, polys)
        self.rock = rock
        self.down = Vector((0.0, 0.0, -1.0))

    def __call__(self, x, y):
        hit, normal, index, _ = self.bvh.ray_cast(Vector((x, y, 600.0)), self.down)
        if hit is None:
            return None
        return hit.z, abs(normal.z), self.rock[index]


def tree_room(h, walk):
    """Metres a tree of height h keeps clear round its trunk for others (two trees stand at least the mean of
    their rooms apart), walk metres from walkable ground: the forest a player walks in stands a little closer
    than the far belts, which close by their numbers."""
    far = smoothstep(20.0, 60.0, walk)
    return 1.6 + 0.13 * h + far * (0.5 + 0.025 * h)


def old_stand(x, y):
    """How much an old stand the forest is at (x, y), 0..1, and the least age of its trees there."""
    old, least = 0.0, OLDROOT_AGE
    for cx, cy, rx, ry, floor in OLD_STANDS:
        w = 1.0 - smoothstep(0.75, 1.25, math.hypot((x - cx) / rx, (y - cy) / ry))
        if w > old:
            old, least = w, floor
    strip = smoothstep(ZONE_X[0] - 25.0, ZONE_X[0], x) * smoothstep(ZONE_X[1] + 25.0, ZONE_X[1], x)
    strip *= smoothstep(OLDROOT_Y[0], OLDROOT_Y[1], y)
    if strip > old:
        old, least = strip, OLDROOT_AGE
    return old, least


def near_woods(x, y):
    """0..1: how far into the woods on the near bank west of the ford (the first of OLD_STANDS) (x, y) lies."""
    cx, cy, rx, ry, _ = OLD_STANDS[0]
    return 1.0 - smoothstep(0.75, 1.25, math.hypot((x - cx) / rx, (y - cy) / ry))


def fen_weight(x, y, far_side):
    """0..1: how much of the fen (x, y) lies in: the low pass north-west of the water, west of the FEN line."""
    if not far_side:
        return 0.0
    (fx, fy), lean = FEN
    west = smoothstep(5.0, -5.0, x - fx - lean * max(0.0, y - fy))
    return pass_weight(x, y) * west if west > 0.0 else 0.0


def forest_site(x, y, r, ground, probe):
    """Whether a candidate tree at (x, y) stands, and if so (height, stand age, metres from walkable ground,
    young, clumping, how closed the forest is), using its random numbers r (each 0..1). None where it does not."""
    rim = _RIM_INDEX.query(x, y)[0]
    area, line = ground.distance(x, y, rim)
    if area < 0.6 or line < 0.6:
        return None
    e, n, _ = shores(x, y)
    dw = max(e, n)
    if dw < 1.2:
        return None
    c = Vector((x, y, 0.0))
    old, least = old_stand(x, y)
    # an old stand comes up closer to the open ground and the water, its edge more sharply drawn
    tight = 1.0 - 0.6 * old
    shore = SHORE_OPEN[0] + (SHORE_OPEN[1] - SHORE_OPEN[0]) * (0.5 + noise.noise(c / 15.0 + Vector((0, 0, 44.0))))
    shore *= 1.0 - 0.4 * old
    rag = EDGE_RAG * (0.5 + 1.1 * noise.noise(c / 26.0 + Vector((0, 0, 41.0))))
    rag += 2.5 * noise.noise(c / 8.0 + Vector((0, 0, 42.0)))
    rag = max(rag, 0.0) * tight
    # how far in from the forest's ragged edge: the lines and the water are kept more closely than the clearings
    inward_m = min(area - rag, line - 0.4 * rag, dw - shore - 0.6 * rag)
    if y < -37.0:
        # the gate's corridor runs straight, the forest's edge along it does not
        inward_m = min(inward_m, -rim - 0.5 - 3.5 * (0.5 + noise.noise(c / 9.0 + Vector((0, 0, 47.0)))))
    band = (EDGE_BAND[0] + (EDGE_BAND[1] - EDGE_BAND[0]) * (0.5 + noise.noise(c / 30.0 + Vector((0, 0, 43.0))))) * tight
    inward = smoothstep(-2.0, band, inward_m)
    if inward <= 0.0:
        return None
    # glades with ragged edges, and between them clumps where the trees stand closer; the near woods are closed
    glade = noise.noise(c / 46.0 + Vector((0, 0, 51.0))) + 0.5 * noise.noise(c / 15.0 + Vector((0, 0, 52.0)))
    clumps = smoothstep(-0.15, 0.25, noise.noise(c / 11.0 + Vector((0, 0, 53.0))))
    dens = smoothstep(GLADE[0], GLADE[1], glade) * (0.65 + 0.35 * clumps)
    dens = max(dens, near_woods(x, y))
    fen = fen_weight(x, y, e > n)
    dens *= 1.0 - 0.15 * fen
    # in front of the closed forest a thin scatter of young spruces
    dens = EDGE_SCATTER * (1.0 - inward * inward) + dens * inward * inward
    if r[2] >= dens:
        return None
    hit = probe(x, y)
    if hit is None or hit[2]:
        return None
    z, up, _ = hit
    slope = math.degrees(math.acos(min(1.0, up)))
    dens *= 1.0 - smoothstep(SLOPE_THIN[0], SLOPE_THIN[1], slope + 4.0 * noise.noise(c / 12.0 + Vector((0, 0, 45.0))))
    high = z - 1.0 + 10.0 * noise.noise(c / 40.0 + Vector((0, 0, 46.0)))
    line_left = 1.0 - smoothstep(TREELINE[0], TREELINE[1], high)
    dens *= line_left
    if r[2] >= dens:
        return None
    # open woodland where people walk, closed forest beyond the camera's reach (WOODLAND)
    if y < -37.0:
        closed = smoothstep(-1.0, 5.0, -rim + 3.0 * noise.noise(c / 20.0 + Vector((0, 0, 48.0))))
    else:
        closed = smoothstep(WOODLAND[0], WOODLAND[1], -rim + 8.0 * noise.noise(c / 25.0 + Vector((0, 0, 48.0))))
    # the stand's age, and the tree's height from it
    age = 0.5 + 0.9 * noise.noise(c / 70.0 + Vector((0, 0, 61.0))) + 0.45 * noise.noise(c / 23.0 + Vector((0, 0, 62.0)))
    age = min(max(age, 0.0), 1.0)
    if old > 0.0:
        age += (max(age, least + 0.3 * noise.noise(c / 9.0 + Vector((0, 0, 63.0)))) - age) * old
        age = min(age, 1.0)
    h = (4.0 + 20.0 * age ** 0.8) * (0.86 + 0.28 * r[3])
    h *= 0.45 + 0.55 * line_left
    # young trees: most of the scatter in front of the forest, and a few in its gaps (more in the near woods,
    # whose young spruces stood along the water in the old hero shot)
    young = r[4] < max(0.1 + 0.2 * near_woods(x, y), (1.0 - inward) ** 2)
    if young:
        h = min(h, 1.5 + 4.5 * r[3] * (0.4 + 0.6 * inward))
    if fen > 0.0:
        top = min(FEN_TOP[0] + FEN_TOP[1] * max(0.0, y - FEN_TOP[2]), FEN_TOP[3])
        h += (min(h, top * (0.65 + 0.55 * r[3])) - h) * fen
    return max(h, 1.4), age, max(0.0, -rim), young, clumps, closed


def pick_kind(kinds, u):
    total = sum(w for _, w in kinds)
    run = 0.0
    for name, w in kinds:
        run += w / total
        if u < run:
            return name
    return kinds[-1][0]


def forest_plan(probe, ground):
    """The forest as a list of trees, (prototype, x, y, height, turn, class, metres from walkable ground): the
    landmark spruces, then candidates thrown over the whole terrain and kept by forest_site, the tallest first,
    each where it keeps its room from those already standing."""
    rng = random.Random(FOREST_SEED)
    # candidates: one in each square of a grid, its squares a little larger far from walkable ground, taken in
    # blocks of BLOCK metres; always several to each tree that can stand, so that the rooms set the forest's
    # density and not the grid
    BLOCK = 12.0
    x0, x1 = SKIRT_X[0] + 6.0, SKIRT_X[-1] - 6.0
    y0, y1 = SKIRT_Y[0] + 6.0, SKIRT_Y[-1] - 6.0
    sites = []
    by = y0
    while by < y1:
        bx = x0
        while bx < x1:
            walk = max(0.0, -_RIM_INDEX.query(bx + BLOCK / 2, by + BLOCK / 2)[0])
            cell = 1.7 if walk < 60.0 else (2.0 if walk < 150.0 else 2.4)
            k = int(round(BLOCK / cell))
            cell = BLOCK / k
            for j in range(k):
                for i in range(k):
                    r = [rng.random() for _ in range(6)]
                    x = bx + (i + 0.1 + 0.8 * r[0]) * cell
                    y = by + (j + 0.1 + 0.8 * r[1]) * cell
                    site = forest_site(x, y, r, ground, probe)
                    if site is not None:
                        sites.append((x, y, r) + site)
            bx += BLOCK
        by += BLOCK
    # the tallest first, each keeping its room; the younger fill the gaps between them
    CELL = 6.0
    grid = {}

    def fits(x, y, room):
        gx, gy = int(math.floor(x / CELL)), int(math.floor(y / CELL))
        for ix in range(gx - 2, gx + 3):
            for iy in range(gy - 2, gy + 3):
                for px, py, pr in grid.get((ix, iy), ()):
                    need = 0.5 * (room + pr)
                    if (x - px) ** 2 + (y - py) ** 2 < need * need:
                        return False
        return True

    def take(x, y, room):
        grid.setdefault((int(math.floor(x / CELL)), int(math.floor(y / CELL))), []).append((x, y, room))

    trees = []
    for name, x, y, h, rot in LANDMARK_TREES:
        walk = max(0.0, -_RIM_INDEX.query(x, y)[0])
        trees.append((name, x, y, h, rot, "near", walk))
        take(x, y, tree_room(h, walk) + 1.0)
    sites.sort(key=lambda s: -s[3])
    for x, y, r, h, age, walk, young, clumps, closed in sites:
        # in a clump the trees stand closer, between clumps further apart; in the woodland further still, but
        # the near woods stand as close as the closed forest, as the old hero shot had them
        room = tree_room(h, walk) * (1.2 - 0.35 * clumps) * (WOODLAND[2] + (1.0 - WOODLAND[2]) * closed)
        room *= (1.0 - 0.3 * near_woods(x, y)) * (0.9 + 0.2 * r[5])
        if not fits(x, y, room):
            continue
        take(x, y, room)
        cls = "near" if walk < NEAR_REACH else ("far" if walk < FAR_REACH else "distant")
        u = r[5]
        if cls == "near":
            if h < YOUNG_BELOW:
                name = "Spruce_Young"
            else:
                woods = near_woods(x, y)
                kinds = tuple((k, (closed * w + (1.0 - closed) * w_wood)
                               * (1.0 + 1.5 * woods if k == "Spruce_Near" else 1.0)) for k, w, w_wood in NEAR_KINDS)
                name = pick_kind(kinds, u)
        elif h < 9.0 and u < 0.6:
            name = "Spruce_Far_Low"         # a stunted tree: broad and low
        elif h > 18.0 and age > 0.7 and u < 0.3:
            name = "Spruce_Far_Broad"       # an old giant
        else:
            name = pick_kind(FAR_KINDS, u)
        trees.append((name, x, y, h, r[0] * 2.0 * math.pi, cls, walk))
    print("forest: %d candidate sites, %d trees" % (len(sites), len(trees)))
    return trees


def place_forest(protos):
    # the left one of the two tall spruces on the near left is a tree of its own, with shorter boughs in closer
    # tiers than Spruce_Slim
    edge = build_edge_spruce("Spruce_Edge", 18, seed=8, start=2.5, reach=0.7, spacing=0.3)
    edge.location = (0, -800, 0)            # parked out of view, as main() parks the other prototypes
    by_name = {p.name: p for p in protos + [edge]}
    trunks = {name: trunk_radius(p) for name, p in by_name.items()}
    probe = TerrainProbe()
    kept = {"near": 0, "far": 0, "distant": 0}

    def foot(x, y, radius):
        """The lowest ground under a trunk of this radius, sunk a little into the snow."""
        zs = [probe(x + dx, y + dy) for dx, dy in ((0, 0), (radius, 0), (-radius, 0), (0, radius), (0, -radius))]
        return min(z[0] for z in zs if z is not None) - 0.15

    for name, x, y, h, rot, cls, walk in forest_plan(probe, OpenGround()):
        proto = by_name[name]
        s = h / PROTO_HEIGHT.get(name, 18.0)
        r_trunk = trunks[name] * s
        ob = instance(proto, (x, y, foot(x, y, r_trunk)), rot, s)
        # what the Unity export needs: the tree's class (near, far or only ever a card), its trunk's radius at a
        # person's height, and whether one can walk into it: inside the boundary, or so close outside it that
        # a player at the boundary (a capsule 0.35 m round) would touch its trunk
        reach = walk <= r_trunk + 0.5
        ob["tree_class"] = cls
        ob["walk"] = round(walk, 2)
        ob["trunk"] = round(r_trunk, 4)
        ob["collider"] = reach
        LAYOUT["instances"][-1].update(tree_class=cls, trunk=round(r_trunk, 4), collider=reach)
        kept[cls] += 1
    print("forest: %s" % ", ".join("%s %d" % kv for kv in kept.items()))


# ============================================================== tree LODs for Unity
# Unity draws each tree by how big it shows on the screen (a LODGroup): its prototype close to, a lighter tree of
# four to nine hundred triangles further off (LOD1), and far away two crossed cards (LOD2) that carry pictures of it.
# Blender renders always use the full prototypes. LOD1 is built from the prototype's own crown as its mesh has it
# (crown_of). The cards' pictures are drawn here from the prototype's mesh, from the front and from the side,
# into one atlas (TREE_ATLAS), which export_unity.py saves with the textures.
# Where each tree switches, in metres from the game camera (tree_switches, worked out for every tree and kept
# on it as lod_at): a tree as big as TREE_LOD's reference switches to LOD1 at lod1 and to its cards at lod2; a
# smaller tree sooner, as it shows smaller (Unity switches by the height a tree shows on the screen), but never
# nearer than near_min and card_min, so no tree changes close to the player; every tree is culled at cull. fov
# is the game camera's (upright) field of view and bias Unity's LOD bias (QualitySettings.lodBias), with which
# HearthfieldFordBuilder turns the distances into the LODGroup's screen heights.
TREE_ATLAS = "spruce_cards.png"
ATLAS_CELL = (128, 256)         # pixels of one picture, across and up
ATLAS_GRID = (8, 4)             # pictures across and up the atlas
ATLAS_SAMPLES = 3               # each pixel of a picture is drawn from this many samples across and up
TREE_LOD = dict(lod1=45.0, lod2=250.0, near_min=25.0, card_min=90.0, cull=400.0, fov=60.0, bias=2.0,
                reference="Spruce_A")
NEEDLE_MATS = ("SpruceNeedles", "SpruceNeedlesNear", "SpruceNeedlesFrost")


def tree_switches(size, reference):
    """Where a tree whose LODGroup is size metres switches from its prototype to LOD1 and from LOD1 to its cards
    (metres from the game camera), the reference tree's LODGroup being reference metres."""
    k = size / reference
    near = max(TREE_LOD["near_min"], TREE_LOD["lod1"] * k)
    card = max(TREE_LOD["card_min"], TREE_LOD["lod2"] * k, near + 10.0)
    return near, min(card, TREE_LOD["cull"] - 10.0)


def trunk_radius(ob):
    """A tree prototype's trunk radius at its foot (local metres), from its bark faces, as walkcheck.py takes it."""
    me = ob.data
    bark = {i for i, m in enumerate(me.materials) if m and m.name == "Bark"}
    best = 0.0
    for p in me.polygons:
        if p.material_index in bark:
            for vi in p.vertices:
                co = me.vertices[vi].co
                if co.z < 1.0:
                    best = max(best, math.hypot(co.x, co.y))
    return best or 0.2


def crown_of(ob, bins=36):
    """A tree prototype's crown as its mesh has it: its top, the foot of its crown, how far its boughs reach in
    each of `bins` slices of its height, its trunk's radius, its needle material, the share of its boughs that
    carry snow, and the radius of its core (0 for none)."""
    import numpy as np
    me = ob.data
    names = [m.name if m else "" for m in me.materials]
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    top = float(co[:, 2].max())
    counts, needle_v, core_v = {}, [], []
    for p in me.polygons:
        n = names[p.material_index]
        counts[n] = counts.get(n, 0) + 1
        if n in NEEDLE_MATS:
            needle_v.extend(p.vertices)
        elif n == "SpruceCore":
            core_v.extend(p.vertices)
    pts = co[np.unique(np.array(needle_v))]
    rad = np.hypot(pts[:, 0], pts[:, 1])
    k = np.clip((pts[:, 2] / top * bins).astype(int), 0, bins - 1)
    reach = np.zeros(bins)
    np.maximum.at(reach, k, rad)
    # a slice that no bough tip happens to reach takes the reach of its neighbours
    reach = np.maximum(reach, np.maximum(np.roll(reach, 1), np.roll(reach, -1)) * 0.9)
    needle = max((n for n in counts if n in NEEDLE_MATS), key=lambda n: counts[n])
    core_r = float(np.hypot(co[core_v, 0], co[core_v, 1]).max()) if core_v else 0.0
    return dict(top=top, foot=float(pts[:, 2].min()), reach=reach.tolist(), width=float(rad.max()),
                trunk=trunk_radius(ob), needle=needle, snow=min(1.0, counts.get("SpruceSnow", 0) / counts[needle]),
                core=core_r)


def reach_at(crown, z):
    """How far the boughs reach at height z, between the slices of crown_of."""
    reach = crown["reach"]
    f = min(max(z / crown["top"] * len(reach) - 0.5, 0.0), len(reach) - 1.0)
    i = min(int(f), len(reach) - 2)
    return reach[i] + (reach[i + 1] - reach[i]) * (f - i)


def remap_uv(b, verts, rect):
    """Lays the faces of a strip (its left verts, from quad_strip) onto part of their picture: (u0, v0, u1, v1)."""
    u0, v0, u1, v1 = rect
    for f in {f for v in verts for f in v.link_faces}:
        for loop in f.loops:
            u, v = loop[b.uv].uv
            loop[b.uv].uv = (u0 + (u1 - u0) * u, v0 + (v1 - v0) * v)


def build_lod1(name, crown, seed):
    """A lighter version of a prototype for the middle distance: 9 to 12 tiers of a few boughs each, every bough
    one card, as long as the prototype's boughs reach there and a little wider than theirs, so the crown still
    closes (the long boughs of the lower crown bend in two quads, the short ones above are one); snow on as many
    boughs as the prototype has, in the prototype's way (a layer on top of the near spruces' boughs, a ribbon cut
    from solid snow on the far spruces', clumps on the edge spruces'), one quad each; a six-sided trunk, and a
    dark core: the far spruces' own, and for the others one in the shape of their crown, so that between the
    few boughs one sees dark needles, not the sky. Every card is rolled about its bough, up or down in turn, so
    that seen from the side it still shows."""
    b = Builder()
    rng = random.Random(seed)
    top, width = crown["top"], crown["width"]
    needles = bpy.data.materials[crown["needle"]]
    snow = M["needlesnow"]
    style = "far" if crown["core"] else ("edge" if crown["needle"] == "SpruceNeedlesFrost" else "near")
    b.cylinder((0, 0, -0.5), (0, 0, top - 0.3), crown["trunk"], 0.02, segs=6, side=M["bark"], rings=1)
    if crown["core"]:
        b.cylinder((0, 0, 0.8), (0, 0, top - 0.5), crown["core"], 0.02, segs=6, side=M["core"])
    else:
        foot = crown["foot"] + 0.3
        mid = foot + 0.45 * (top - foot)
        r_foot, r_mid = 0.33 * reach_at(crown, foot + 0.5), 0.33 * reach_at(crown, mid)
        b.cylinder((0, 0, foot), (0, 0, mid), r_foot, r_mid, segs=6, side=M["core"])
        b.cylinder((0, 0, mid), (0, 0, top - 0.6), r_mid, 0.05, segs=6, side=M["core"])
    tiers = 12 if top > 10.0 else 9
    per = max(5, min(9, int(round(4.0 + 1.2 * width * 18.0 / max(top, 1.0)))))
    z_lo, z_hi = crown["foot"] + 0.1, top - 0.5
    up = Vector((0, 0, 1))
    for k in range(tiers):
        z = z_lo + (z_hi - z_lo) * (k + 0.2 + 0.6 * rng.random()) / tiers
        t = (z - z_lo) / (z_hi - z_lo)
        length = reach_at(crown, max(z - 0.25 * width, 0.0)) * 1.2 + 0.1
        count = per if t < 0.7 else max(4, per - 2)
        for i in range(count):
            a = 2 * math.pi * (i + 0.35 * rng.random()) / count + k * 2.4
            d = Vector((math.cos(a), math.sin(a), 0))
            roll = math.radians(rng.uniform(25, 40)) * (1 if i % 2 else -1)
            s = (Vector((-d.y, d.x, 0)) * math.cos(roll) + up * math.sin(roll)).normalized()
            droop = math.radians(rng.uniform(20, 32) + 10 * (1 - t))

            def along(u, lift=0.0):
                return Vector((0, 0, z + lift)) + d * (length * u * math.cos(droop)) + Vector(
                    (0, 0, length * (0.08 * u - math.sin(droop) * u ** 1.3)))

            steps = (0.0, 0.5, 1.0) if t < 0.45 else (0.0, 1.0)
            b.quad_strip([along(u) for u in steps], [length * 0.7] * len(steps), [s] * len(steps), needles)
            if rng.random() >= crown["snow"]:
                continue
            if style == "near":
                b.quad_strip([along(u, 0.06 + 0.02 * u) for u in (0.0, 1.0)], [length * 0.7] * 2, [s] * 2, snow)
            else:
                tip = math.radians(rng.uniform(40, 60) if style == "far" else rng.uniform(55, 75))
                side = (s * math.cos(tip) + up * math.sin(tip)).normalized()
                w = length * (0.17 if style == "far" else 0.22)
                pts = [along(0.15 + 0.75 * u, 0.05 + 0.5 * w * math.sin(tip)) for u in (0.0, 1.0)]
                left, _ = b.quad_strip(pts, [w * 0.7, w * 0.7], [side] * 2, snow)
                remap_uv(b, left, SNOW_SOLID if style == "far" else SNOW_CLUMPS)
    return b.finish(name, "TreeProtos", smooth=False)


def card_box(crown):
    """Where a prototype's cards stand, in its own metres, and the scale of their pictures: the crown fills its
    picture across or up, from just below the ground to the top of the tree."""
    z0 = -0.35
    tall = crown["top"] + 0.1 - z0
    wide = 2.0 * crown["width"] * 1.04 + 0.2
    scale = min(ATLAS_CELL[1] / tall, ATLAS_CELL[0] / wide)        # pixels per metre
    return dict(z0=z0, half=ATLAS_CELL[0] / scale / 2.0, height=ATLAS_CELL[1] / scale, scale=scale)


def cell_rect(cell):
    """The UV rectangle of a picture in the atlas, half a pixel in from its edges: (u0, v0, u1, v1)."""
    col, row = cell
    w, h = ATLAS_CELL[0] * ATLAS_GRID[0], ATLAS_CELL[1] * ATLAS_GRID[1]
    return ((col * ATLAS_CELL[0] + 0.5) / w, (row * ATLAS_CELL[1] + 0.5) / h,
            ((col + 1) * ATLAS_CELL[0] - 0.5) / w, ((row + 1) * ATLAS_CELL[1] - 0.5) / h)


def build_cards(name, box, cells):
    """Two crossed cards through the trunk, one facing the front (-Y) and one the side (-X), each carrying the
    prototype's picture from that side, and each with a back of its own (Unity draws a face from its front
    only). Their normals lean up and out, so they take the light as a crown's upper side does."""
    b = Builder()
    mi = b.mi(M["cards"])
    hw, z0, z1 = box["half"], box["z0"], box["z0"] + box["height"]
    normals = []
    up = Vector((0, 0, 1))
    for cell, (corners, facing) in zip(cells, (
            ([(-hw, 0, z0), (hw, 0, z0), (hw, 0, z1), (-hw, 0, z1)], Vector((0, -1, 0))),
            ([(0, hw, z0), (0, -hw, z0), (0, -hw, z1), (0, hw, z1)], Vector((-1, 0, 0))))):
        u0, v0, u1, v1 = cell_rect(cell)
        uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        for sign in (1.0, -1.0):
            vs = [b.bm.verts.new(c) for c in corners]
            f = b.bm.faces.new(vs if sign > 0 else list(reversed(vs)))
            f.material_index = mi
            for loop in f.loops:
                loop[b.uv].uv = uvs[vs.index(loop.vert)]
            normals.append((facing * (0.6 * sign) + up * 0.8).normalized())
    ob = b.finish(name, "TreeProtos", smooth=True)
    ob.data.normals_split_custom_set([normals[p.index] for p in ob.data.polygons for _ in p.loop_indices])
    return ob


def card_textures():
    """For each material a prototype can have: (its picture as linear red, green, blue and alpha, or None; its
    tint; the alpha below which the card is cut away)."""
    import numpy as np
    out = {}
    for name in NEEDLE_MATS + ("SpruceSnow", "SpruceCore", "Bark"):
        spec = MATSPEC.get(name)
        if spec is None:
            continue
        pic = None
        if spec["albedo"]:
            img = image(spec["albedo"])
            w, h = img.size
            px = np.empty(w * h * 4, np.float32)
            img.pixels.foreach_get(px)
            pic = px.reshape(h, w, 4)
            rgb = pic[..., :3]
            pic[..., :3] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        out[name] = (pic, np.array(spec["tint"], np.float32), 0.45 if spec["alpha"] else -1.0)
    return out


def draw_card(ob, crown, box, side, textures):
    """A prototype's picture from one side, as the card shows it: (rows up, columns across, linear red, green,
    blue and coverage). Each face of the mesh is laid down with its picture and its alpha cut, the nearest in
    front; deep inside the crown the needles are shaded darker."""
    import numpy as np
    me = ob.data
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    vi = np.empty(n * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", vi)
    li = np.empty(n * 3, np.int64)
    me.loop_triangles.foreach_get("loops", li)
    mi = np.empty(n, np.int64)
    me.loop_triangles.foreach_get("material_index", mi)
    uv = np.empty(len(me.loops) * 2)
    me.uv_layers.active.data.foreach_get("uv", uv)
    tri = co[vi].reshape(n, 3, 3)
    tuv = uv.reshape(-1, 2)[li].reshape(n, 3, 2)
    names = [m.name if m else "" for m in me.materials]
    ss = ATLAS_SAMPLES
    w, h = ATLAS_CELL[0] * ss, ATLAS_CELL[1] * ss
    sc = box["scale"] * ss
    if side == "front":         # seen from -Y: x to the right, nearer is smaller y
        cx, depth = (tri[..., 0] + box["half"]) * sc, tri[..., 1]
    else:                       # seen from -X: -y to the right, nearer is smaller x
        cx, depth = (box["half"] - tri[..., 1]) * sc, tri[..., 0]
    cy = (tri[..., 2] - box["z0"]) * sc
    zbuf = np.full((h, w), np.inf)
    rgb = np.zeros((h, w, 3), np.float32)
    for t in range(n):
        pic, tint, cut = textures.get(names[mi[t]], (None, np.zeros(3, np.float32), -1.0))
        xs, ys = cx[t], cy[t]
        x0, x1 = max(int(np.floor(xs.min())), 0), min(int(np.ceil(xs.max())), w - 1)
        y0, y1 = max(int(np.floor(ys.min())), 0), min(int(np.ceil(ys.max())), h - 1)
        if x0 > x1 or y0 > y1:
            continue
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
        l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
        l2 = 1.0 - l0 - l1
        inside = (l0 >= 0.0) & (l1 >= 0.0) & (l2 >= 0.0)
        if not inside.any():
            continue
        d = l0 * depth[t, 0] + l1 * depth[t, 1] + l2 * depth[t, 2]
        zr = zbuf[y0:y1 + 1, x0:x1 + 1]
        ok = inside & (d < zr)
        if not ok.any():
            continue
        if pic is not None:
            u = l0 * tuv[t, 0, 0] + l1 * tuv[t, 1, 0] + l2 * tuv[t, 2, 0]
            v = l0 * tuv[t, 0, 1] + l1 * tuv[t, 1, 1] + l2 * tuv[t, 2, 1]
            ph, pw = pic.shape[:2]
            texel = pic[np.floor(v * ph).astype(np.int64) % ph, np.floor(u * pw).astype(np.int64) % pw]
            ok &= texel[..., 3] >= cut
            col = texel[..., :3] * tint
        else:
            col = np.broadcast_to(tint, gx.shape + (3,))
        if not ok.any():
            continue
        # the point's distance from the trunk against the crown's reach at its height: the deeper, the darker
        p = l0[..., None] * tri[t, 0] + l1[..., None] * tri[t, 1] + l2[..., None] * tri[t, 2]
        deep = np.hypot(p[..., 0], p[..., 1]) / np.maximum(
            np.interp(p[..., 2], np.linspace(0.0, crown["top"], len(crown["reach"])), crown["reach"]), 0.2)
        shade = 0.55 + 0.45 * np.clip(deep, 0.0, 1.0)
        zr[ok] = d[ok]
        rgb[y0:y1 + 1, x0:x1 + 1][ok] = (col * shade[..., None])[ok]
    hit = np.isfinite(zbuf)
    cover = hit.reshape(ATLAS_CELL[1], ss, ATLAS_CELL[0], ss).mean(axis=(1, 3))
    total = (rgb * hit[..., None]).reshape(ATLAS_CELL[1], ss, ATLAS_CELL[0], ss, 3).sum(axis=(1, 3))
    count = hit.reshape(ATLAS_CELL[1], ss, ATLAS_CELL[0], ss).sum(axis=(1, 3))
    out = np.zeros((ATLAS_CELL[1], ATLAS_CELL[0], 4), np.float32)
    out[..., :3] = total / np.maximum(count, 1)[..., None]
    out[..., 3] = cover
    return out


def bake_atlas(pictures):
    """The atlas of the cards' pictures, as an image packed into the scene: pictures is [(cell, picture)].
    Round each picture the colour of its edge is carried out into the clear pixels, so the picture's smaller
    copies (mip maps) do not take a dark rim from them."""
    import numpy as np
    W, H = ATLAS_CELL[0] * ATLAS_GRID[0], ATLAS_CELL[1] * ATLAS_GRID[1]
    atlas = np.zeros((H, W, 4), np.float32)
    for (col, row), pic in pictures:
        atlas[row * ATLAS_CELL[1]:(row + 1) * ATLAS_CELL[1], col * ATLAS_CELL[0]:(col + 1) * ATLAS_CELL[0]] = pic
    rgb, solid = atlas[..., :3].copy(), atlas[..., 3] > 0.0
    for _ in range(24):
        if solid.all():
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros(solid.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            s = np.roll(solid, (dy, dx), axis=(0, 1))
            acc += np.roll(rgb, (dy, dx), axis=(0, 1)) * s[..., None]
            cnt += s
        grow = ~solid & (cnt > 0)
        rgb[grow] = acc[grow] / cnt[grow][..., None]
        solid = solid | grow
    srgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(np.maximum(rgb, 0.0), 1.0 / 2.4) - 0.055)
    atlas[..., :3] = np.clip(srgb, 0.0, 1.0)
    img = bpy.data.images.new(TREE_ATLAS, W, H, alpha=True)
    img.pixels.foreach_set(atlas.ravel())
    img.pack()
    _MATS[("img", TREE_ATLAS)] = img
    return img


def build_tree_lods():
    """LOD1 and the cards of every tree prototype, the atlas of the cards' pictures, and on each prototype's
    mesh what Unity's LODGroup wants: its LOD meshes, its size and middle (local metres), its trunk's radius."""
    seq = _UV_SEQ[0]
    protos = sorted((ob for ob in coll("TreeProtos").objects if ob.type == "MESH"), key=lambda o: o.name)
    crowns = [crown_of(ob) for ob in protos]
    textures = card_textures()
    pictures, boxes, cells = [], [], []
    for k, (ob, crown) in enumerate(zip(protos, crowns)):
        box = card_box(crown)
        pair = [((2 * k + i) % ATLAS_GRID[0], (2 * k + i) // ATLAS_GRID[0]) for i in (0, 1)]
        pictures += [(pair[0], draw_card(ob, crown, box, "front", textures)),
                     (pair[1], draw_card(ob, crown, box, "side", textures))]
        boxes.append(box)
        cells.append(pair)
    bake_atlas(pictures)
    M["cards"] = material("SpruceCards", TREE_ATLAS, None, tint=(1.0, 1.0, 1.0), rough=0.9, spec=0.3, alpha=True)
    for k, (ob, crown, box, pair) in enumerate(zip(protos, crowns, boxes, cells)):
        lod1 = build_lod1(ob.name + "_LOD1", crown, seed=100 + k)
        lod2 = build_cards(ob.name + "_LOD2", box, pair)
        for i, lod in enumerate((lod1, lod2)):
            lod.location = (40.0 * (i + 1), -500.0 - 20.0 * k, 0.0)       # parked out of view
            lod.hide_render = True
        me = ob.data
        me["lod1"], me["lod2"] = lod1.data.name, lod2.data.name
        me["tree_size"] = round(max(crown["top"] + 0.5, 2.0 * crown["width"]), 4)
        me["tree_mid"] = round((crown["top"] - 0.5) / 2.0, 4)
        me["trunk"] = round(crown["trunk"], 4)
        print("tree LODs %-18s LOD0 %5d  LOD1 %5d  LOD2 %d triangles (before two-sided copies)" % (
            ob.name, sum(len(p.vertices) - 2 for p in me.polygons),
            sum(len(p.vertices) - 2 for p in lod1.data.polygons), sum(len(p.vertices) - 2 for p in lod2.data.polygons)))
    # where every tree switches, for export_unity.py and tricount.py
    reference = bpy.data.objects[TREE_LOD["reference"]].data["tree_size"]
    SCENE["tree_lod"] = dict(TREE_LOD, reference_size=reference)
    for ob in coll("Forest").objects:
        if "tree_size" in ob.data:
            ob["lod_at"] = [round(d, 2) for d in tree_switches(ob.data["tree_size"] * ob.scale.z, reference)]
    _UV_SEQ[0] = seq


# The village: the hall with its gable to the ford and a cross wing through it, a store house beyond it, the
# long house, the house behind, and two small ones on the pool. They stand at least 3 m apart wall to wall and
# 2 m apart eave to eave (village_spacing checks it), and every one has a door onto a lane of the zone
# (zone.json "paths") with room in front of it; the trodden snow (build_paths) runs from each door to its lane.
# x, y = centre; z = the level ground it stands on; rot = turn about Z (the front gable faces local -Y).
# door: which wall the door is in ("front" or "back", the gable ends: the eaves come down too low over the
# long walls) and how far right of the wall's middle it stands, seen from outside. lanterns: (x, y, z) in the
# house's frame, a fourth number the height of a beam it hangs from; the others hang from an iron bracket on the
# nearest wall, or from the eave over them. join: the house it is built through, as one building with it.
HOUSES = [
    # the hall's lanterns hang under its balcony, from the joists either side of the door
    dict(name="Hall", x=24.3, y=37.0, z=1.35, rot=-1.08, W=7.4, D=8.0, wall_h=2.2, pitch=47.5, dragon=True, grand=True,
         windows=(), door=("front", 0.45), side_windows=((1, -2.9, 1.3), (-1, -2.9, 1.3)), barge="planks",
         lanterns=((1.87, -4.62, 1.72, 2.19), (-1.2, -4.93, 1.75, 2.19)), chimney=(0.0, 1.6),
         bank_gaps=((-1, -2.2, 3.8), (1, -2.2, 3.8))),
    # the wing crosses the hall at right angles, under one roof with it: its gables stand out of the hall's long
    # walls, and its door is in the one towards the green
    dict(name="HallWing", x=25.10, y=37.20, z=1.35, rot=0.4908, W=4.6, D=8.8, wall_h=2.2, pitch=54, dragon=True,
         windows=((0.0, 2.6),), side_windows=(), door=("front", -1.15), chimney=None, join="Hall", banks=False),
    dict(name="StoreHouse", x=35.3, y=31.3, z=1.35, rot=-0.5208, W=5.0, D=5.0, wall_h=2.0, pitch=42,
         windows=((-1.0, 1.25),), side_windows=((1, 1.0, 1.2),), door=("front", 0.9), chimney=None),
    dict(name="LongHouse", x=14.5, y=49.6, z=0.7, rot=0.268, W=3.9, D=10.5, wall_h=2.3, pitch=54,
         windows=((0.0, 2.9),), side_windows=((-1, 2.6, 1.3),), porch=True, door=("front", -0.975),
         lanterns=((1.35, -5.75, 1.75), (-2.2, 3.9, 1.5)), chimney=(0.0, -1.2)),
    dict(name="BackHouse", x=22.4, y=51.3, z=1.0, rot=0.25, W=3.6, D=6.0, wall_h=2.2, pitch=54,
         windows=((-1.1, 1.3), (1.1, 1.3)), side_windows=(), door=("front", 0.0), chimney=None),
    dict(name="PoolHouse", x=3.75, y=59.1, z=0.45, rot=0.8, W=3.4, D=9.0, wall_h=2.0, pitch=52,
         windows=((0.55, 2.45),), side_windows=((-1, -1.2, 1.2),), door=("front", -0.75),
         lanterns=((-1.95, 0.6, 1.25), (-1.95, 2.2, 1.25)), chimney=(0.0, 0.5)),
    # the hut's walls are as high as a man's reach (2 m): lower, its steep roof came down over its window, and the
    # window's light fell on the underside of the thatch
    dict(name="PoolHut", x=-5.0, y=64.45, z=0.8, rot=-0.6, W=2.6, D=5.0, wall_h=2.0, pitch=52,
         windows=(), side_windows=((1, 0.8, 1.1),), door=("front", 0.0),
         lanterns=((-0.85, -2.85, 1.55), (0.85, -2.85, 1.55)), chimney=(0.0, 0.0), smoke=False),
]
# level ground under every house, and the hall's forecourt behind its low wall
PADS.extend((h["x"], h["y"], max(h["W"], h["D"]) / 2 + 1.0, h["z"], 4.0) for h in HOUSES)
PADS.append((20.4, 30.6, 4.6, 1.3, 1.6))
HOUSE_LAMP_COLOR = (1.0, 0.22, 0.015) # the lamps on the houses: deep orange, they light tarred wood
PILLAR_LAMP_COLOR = (1.0, 0.3, 0.06)  # the lantern pillar's and the steps' lamps: the reference's pools there are amber


# ---- the zone's lanes: every path of zone.json is a lane LANE_WIDTH metres wide, and nothing stands in it
LANE_WIDTH = ZONE["clearance"]["lane_width"]
LANES = [[tuple(p) for p in pts] for pts in ZONE["paths"].values()]


def lane_distance(x, y, lanes=None):
    """How far (x, y) lies from the middle line of the nearest of the zone's lanes (or of the given polylines)."""
    best = float("inf")
    for pts in LANES if lanes is None else lanes:
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            dx, dy = bx - ax, by - ay
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-12)))
            best = min(best, math.hypot(x - ax - dx * t, y - ay - dy * t))
    return best


def off_lanes(x, y, r=0.0):
    """Whether a thing reaching r metres round (x, y) stands clear of the zone's lanes."""
    return lane_distance(x, y) >= LANE_WIDTH / 2 + r + 0.1


def ghost_builder():
    """A builder whose parts are thrown away: a part left out of the scene is built into it instead, so that the
    parts after it draw the same random numbers (places, sizes and texture offsets) as when it was there."""
    b = Builder.__new__(Builder)
    b.bm = bmesh.new()
    b.uv = b.bm.loops.layers.uv.new("UVMap")
    b.mats, b.uv_off, b.bevelled = [], (0, 0), False
    return b


# The village's lamps. Each lamp is a point light inside the glass of a lantern, and that glass glows. The glass of
# them all is one object, VillageLampGlass (build_lamp_glass), which casts no shadow (in Unity either), so that the
# lamp inside lights what is round it; the lantern's iron frame and cap do cast theirs. The lamps on the posts, the
# step lamp and the lantern pillar's lamp cast shadows in Unity as well (eight at most); the lanterns on the houses
# light no more than a few metres round them, without shadows there.
LAMP_GLASS = []
HOUSE_LAMP_REACH = 7.0
POST_LAMP_COLOR = (1.0, 0.33, 0.07)
# the lamp posts: where they stand, iron crooks (their lantern hanging over the lane beside them) or squared posts of
# tarred wood with the lantern on top, and the lamp's strength and reach. They stand at the joints of the lanes, a
# little off them, and one on the bank below the white stones, where the village's light lies on the snow
LAMP_POSTS = [("PostLamp_Landing", (17.36, 18.85), "post", 700.0, 8.0),
              ("PostLamp_Green", (21.47, 13.68), "post", 700.0, 8.0),
              ("PostLamp_Lanes", (14.02, 38.62), "crook", 700.0, 8.0),
              ("PostLamp_Backyard", (22.14, 47.04), "post", 650.0, 7.5),
              ("PostLamp_Bank", (10.65, 25.85), "crook", 800.0, 8.5)]


def lamp_glass(center, size, turn=0.0):
    """Hands a lantern's glass to VillageLampGlass."""
    LAMP_GLASS.append((Vector(center), tuple(size), turn))


def village_lamp(name, at, watts, color, reach, shadows=False):
    """The lamp inside the glass of a lantern at `at`. It lights no further than reach metres (limit_range, which
    Unity's range follows); shadows marks one of the few that cast shadows in Unity too."""
    ob = point_light(name, Vector(at), watts, color, 0.05, mirrored=False)
    limit_range(ob, reach * 0.55, reach)
    if shadows:
        ob["shadows"] = True
    return ob


def build_lamp_glass():
    """The glass of all the village's lanterns in one object, which casts no shadow."""
    b = Builder()
    for c, size, turn in LAMP_GLASS:
        b.box(c, size, M["houseglass"], rot=(0, 0, turn), tile=1.0)
    ob = b.finish("VillageLampGlass", "Village")
    ob.visible_shadow = False
    ob["cast_shadows"] = False
    return ob


def lantern_head(b, c, turn, seed):
    """An iron lantern with its glass at c (lamp_glass): a base, four corner posts, a low pyramid roof with a ring
    on its point, and snow on the roof. Returns the top of its ring."""
    gw, gh = 0.2, 0.3
    R = Matrix.Rotation(turn, 3, "Z")
    lamp_glass(c, (gw, gw, gh), turn)
    b.box(c - Vector((0, 0, gh / 2 + 0.02)), (gw + 0.07, gw + 0.07, 0.04), M["iron"], rot=(0, 0, turn))
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        b.box(c + R @ Vector((sx * gw / 2, sy * gw / 2, 0)), (0.024, 0.024, gh + 0.02), M["iron"], rot=(0, 0, turn))
    top = c + Vector((0, 0, gh / 2))
    b.box(top + Vector((0, 0, 0.015)), (gw + 0.09, gw + 0.09, 0.03), M["iron"], rot=(0, 0, turn))
    b.cylinder(top + Vector((0, 0, 0.03)), top + Vector((0, 0, 0.2)), 0.2, 0.02, segs=4, side=M["iron"], cap=M["iron"],
               roll=turn + math.pi / 4)
    b.blob(top + Vector((0, 0, 0.085)), (0.12, 0.12, 0.05), M["snowcap"], subdiv=2, rough=0.25, seed=seed, flat_bottom=True)
    ring = top + Vector((0, 0, 0.25))
    for k in range(8):
        a0, a1 = 2 * math.pi * k / 8, 2 * math.pi * (k + 1) / 8
        p = ring + R @ Vector((0.035 * math.sin(a0), 0, 0.035 * math.cos(a0)))
        q = ring + R @ Vector((0.035 * math.sin(a1), 0, 0.035 * math.cos(a1)))
        b.cylinder(p, q, 0.008, segs=5, side=M["iron"])
    return ring + Vector((0, 0, 0.035))


def build_lamp_posts():
    """The village's lamp posts (LAMP_POSTS), each with its lamp in its lantern's glass."""
    b = Builder()
    for k, (name, (x, y), kind, watts, reach) in enumerate(LAMP_POSTS):
        g = terrain_ground(x, y)
        # the lane beside it: the crook's arm reaches out over its edge, and the post's lantern faces it
        best, to = float("inf"), Vector((1, 0, 0))
        for pts in LANES:
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                dx, dy = bx - ax, by - ay
                t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-12)))
                d = math.hypot(ax + dx * t - x, ay + dy * t - y)
                if d < best:
                    best, to = d, Vector((ax + dx * t - x, ay + dy * t - y, 0)).normalized()
        turn = math.atan2(to.y, to.x)
        if kind == "post":
            b.box((x, y, g + 0.85), (0.17, 0.17, 2.3), M["darkwood"], rot=(0, 0, turn), bevel=0.02)
            b.box((x, y, g + 1.96), (0.25, 0.25, 0.1), M["darkwood"], rot=(0, 0, turn), bevel=0.02)
            b.box((x, y, g + 1.84), (0.21, 0.21, 0.05), M["darkwood"], rot=(0, 0, turn), bevel=0.01)
            for sx in (-1, 1):          # snow on the collar either side of the lantern
                b.blob(Vector((x, y, g + 2.02)) + Matrix.Rotation(turn, 3, "Z") @ Vector((sx * 0.1, 0, 0)), (0.05, 0.12, 0.03),
                       M["snowcap"], subdiv=2, rough=0.2, seed=300 + 2 * k + (sx > 0), flat_bottom=True)
            c = Vector((x, y, g + 2.2))
            lantern_head(b, c, turn, 320 + k)
        else:
            top = Vector((x, y, g + 3.25))      # its lantern hangs over the lane's edge, higher than a head
            b.cylinder((x, y, g - 0.4), top, 0.05, 0.035, segs=8, side=M["iron"], cap=M["iron"])
            b.cylinder((x, y, g - 0.05), (x, y, g + 0.25), 0.08, 0.06, segs=8, side=M["iron"], cap=M["iron"])
            tip = top + to * 0.62 - Vector((0, 0, 0.08))
            b.cylinder(top - Vector((0, 0, 0.08)) - to * 0.03, tip + to * 0.03, 0.022, segs=6, side=M["iron"], cap=M["iron"])
            # the scroll under the arm: a quarter circle from the pole out to the arm
            prev = None
            for i in range(7):
                a = (math.pi / 2) * i / 6
                p = Vector((x, y, top.z - 0.4)) + to * (0.32 * math.sin(a)) + Vector((0, 0, 0.32 * (1 - math.cos(a))))
                if prev is not None:
                    b.cylinder(prev, p, 0.012, segs=5, side=M["iron"])
                prev = p
            snow_on_log(b, top - Vector((0, 0, 0.08)), tip, 0.03, 300 + k)
            c = tip - Vector((0, 0, 0.62))
            hook = lantern_head(b, c, turn, 320 + k)
            b.cylinder(hook, tip, 0.01, segs=5, side=M["iron"])
        village_lamp(name, c, watts, POST_LAMP_COLOR, reach, shadows=True)
    b.finish("LampPosts", "Village")


_TERRAIN = []


def terrain_tree():
    """terrain_bvh, built once (after build_terrain)."""
    if not _TERRAIN:
        _TERRAIN.append(terrain_bvh())
    return _TERRAIN[0]


def terrain_ground(x, y):
    """The height of the terrain's mesh at (x, y), where a ray cast meets it (ground_height where it meets none).
    The mesh runs straight between its points where ground_height curves, so what must sit on the snow as it is
    drawn (the firewood, the lamp posts, the paths) is seated on this."""
    hit = terrain_tree().ray_cast(Vector((x, y, 500.0)), Vector((0, 0, -1)))[0]
    return hit.z if hit is not None else ground_height(x, y)


def firewood_stack(b, w0, w1, top, rng, seed):
    """Firewood stacked along the line w0-w1 on the slope, the cut ends of the logs towards the ford and snow heaped
    along its top at the height top. The bottom logs lie half in the snow, so that from the ford the stack is cut
    wood from its top down to the slope, as in the reference. Every log follows the ground under it: each of its
    ends lies as high over the ground there as its course, and the whole log is raised where the ground between
    them bulges up, so that none floats over a dip or sinks into a hump. The courses lie a little closer than round
    logs would, as the logs are drawn with few sides: so every log bears on the two under it."""
    along = (w1 - w0)
    along.z = 0.0
    ang = math.atan2(along.y, along.x)
    out = Vector((along.y, -along.x, 0.0)).normalized()
    r = 0.09
    cols = int(along.length / (2 * r))
    for k in range(-1, 6):
        lift = 0.13 + r + k * 2 * r * 0.76
        for i in range(cols - k % 2):
            c = w0.lerp(w1, (i + 0.5 + 0.5 * (k % 2)) / cols)
            if terrain_ground(c.x, c.y) + lift > top - r * 0.5:
                continue
            jit = rng.uniform(-0.01, 0.01)
            front, back = c + out * rng.uniform(0.24, 0.32), c - out * 0.25
            za, zb = terrain_ground(front.x, front.y) + lift + jit, terrain_ground(back.x, back.y) + lift + jit
            rise = max([0.0] + [terrain_ground(*front.lerp(back, t).xy) + lift + jit - (za + (zb - za) * t)
                                for t in (0.25, 0.5, 0.75)])
            b.cylinder((front.x, front.y, za + rise), (back.x, back.y, zb + rise), r * rng.uniform(0.85, 1.12),
                       segs=rng.choice((5, 6)) + 2, side=M["firewood"], cap=M["woodend"], tile=0.8, jitter=0.15,
                       seed=seed + (k + 2) * 97 + i)
    heaps = max(1, cols // 3)
    for i in range(heaps):
        c = w0.lerp(w1, (i + 0.5 + rng.uniform(-0.2, 0.2)) / heaps)
        vs = b.blob((0, 0, 0), (along.length / heaps * rng.uniform(0.6, 0.85), 0.33, rng.uniform(0.07, 0.13)), M["snowcap"],
                    subdiv=2, rough=0.45, seed=seed + 200 + i, flat_bottom=True, uv_off=b.part_off())
        bmesh.ops.transform(b.bm, matrix=Matrix.Translation((c.x, c.y, top - 0.08)) @ Matrix.Rotation(ang, 4, "Z"), verts=vs)


def build_village_shore():
    """The village side of the ford, as the reference shows it: the hall's forecourt behind a low wall of stacked
    firewood, wooden steps up to it with a lamp on a post beside them, a railed boardwalk along the pool that
    climbs to the long house, two standing stones deep in snow, a lantern on a stone pillar, dark rocks down the slope
    and old posts in the water. Nothing stands in the zone's lanes (off_lanes): what would is built into a ghost
    builder and thrown away, so that the rest keeps its places. Every lamp burns inside its lantern's glass."""
    b = Builder()
    ghost = ghost_builder()
    rng = random.Random(123)

    def on_ground(fx, fy):
        """The point of the bank that the hero camera sees at (fx, fy) of its picture."""
        eye, d = frame_ray(fx, fy)
        t = 2.0
        while t < 200.0 and (eye + d * t).z > ground_height(*(eye + d * t).xy):
            t += 0.05
        return eye + d * t

    # ---- the forecourt's front: a long low wall of firewood on a footing of rough stone. Its top stays below the
    # hall's door, as in the reference. Left of the steps a shorter stack of firewood carries on along the slope
    w0 = frame_point(0.762, 0.372, 0.9)
    w1 = frame_point(0.897, 0.372, 0.95)
    along = (w1 - w0)
    along.z = 0.0
    ang = math.atan2(along.y, along.x)
    n = int(along.length / 0.62)
    for i in range(n):
        c = w0.lerp(w1, (i + 0.5) / n)
        b.box((c.x, c.y, terrain_ground(c.x, c.y) - 0.12), (along.length / n * rng.uniform(1.0, 1.15), 0.62, 0.34),
              M["wallstone"], rot=(rng.uniform(-0.04, 0.04), 0, ang + rng.uniform(-0.06, 0.06)), tile=0.9, bevel=0.05)
    firewood_stack(b, w0, w1, 1.45, rng, 0)
    firewood_stack(ghost, on_ground(0.700, 0.379), on_ground(0.734, 0.381), 1.4, rng, 1000)    # it stood in a lane
    # ---- wooden steps up to the forecourt at the left end of the wall. Each is a solid block that stands a little
    # higher than the slope at its back, with snow over its tread, so that from the ford every step shows as a
    # white edge over a riser of worn wood
    foot = frame_point(0.744, 0.384, 0.5)
    head = foot.lerp(frame_point(0.752, 0.350, 1.3), 0.47)
    run = (head - foot)
    run.z = 0
    tang = math.atan2(run.y, run.x)
    s0, s1 = foot - run, foot + run * 0.8
    steps = 5
    depth = (s1 - s0).length / steps
    z = -1.0
    for k in range(steps):
        c = s0.lerp(s1, (k + 0.5) / steps)
        back = s0.lerp(s1, (k + 1.0) / steps)
        z = max(z + 0.08, ground_height(back.x, back.y) + 0.08, ground_height(c.x, c.y) + 0.14)
        b.box((c.x, c.y, z - 0.35), (depth * 1.04, 1.3, 0.7), M["stepwood"], rot=(0, 0, tang), tile=0.9, bevel=0.03)
        vs = b.blob((0, 0, 0), (depth * 0.5, 0.62, 0.06), M["snowcap"], subdiv=2, rough=0.25, seed=100 + k, flat_bottom=True)
        bmesh.ops.transform(b.bm, matrix=Matrix.Translation((c.x, c.y, z)) @ Matrix.Rotation(tang, 4, "Z"), verts=vs)
    # ---- a lamp on a post beside the top of the steps, on the side of the lane up the bank (P8), its lamp in its
    # glass: it lights the steps, the lane and the snow round it
    side = Vector((-run.y, run.x, 0)).normalized()
    q = s1 + run.normalized() * 0.25 + side * 1.05
    gz = ground_height(q.x, q.y)
    lamp = Vector((q.x, q.y, gz + 1.75))
    b.cylinder((q.x, q.y, gz - 0.3), lamp - Vector((0, 0, 0.17)), 0.07, 0.06, segs=8, side=M["darkwood"], cap=M["logend"])
    lantern_head(b, lamp, tang, 900)
    village_lamp("StepLamp", lamp, 520.0, PILLAR_LAMP_COLOR, 6.5, shadows=True)
    # ---- a railed boardwalk on the top of the bank along the pool, in front of the small houses, and its ramp up
    # to the long house's porch. Posts every half metre carry two rails on the water side, the upper one with a
    # ridge of snow
    walk = []
    for m in range(92, 105):
        p = far_point(float(m), 0.0)
        walk.append(Vector((p.x, p.y, max(0.4, ground_height(p.x, p.y) + 0.28))))
    lh = next(h for h in HOUSES if h["name"] == "LongHouse")
    porch = Matrix.Translation((lh["x"], lh["y"], 0.0)) @ Matrix.Rotation(lh["rot"], 4, "Z") @ \
        Vector((-lh["W"] / 4 - 1.0, -lh["D"] / 2 - 1.1, 0.0))
    porch.z = ground_height(porch.x, porch.y) + 0.2
    ramp = [walk[-1].lerp(porch, t / 5) for t in range(1, 6)]
    # the ramp keeps its deck clear of the bank under it, across the deck's whole breadth
    for k, q in enumerate(ramp):
        d = (ramp[k + 1] if k + 1 < len(ramp) else q) - (ramp[k - 1] if k else walk[-1])
        across = Vector((d.y, -d.x, 0.0)).normalized() * 0.7
        q.z = max(q.z, max(ground_height(*(q + across * f).xy) for f in (-1.0, 0.0, 1.0)) + 0.2)
    walk += ramp
    rail_h = 0.85
    for i, (a, c) in enumerate(zip(walk[:-1], walk[1:])):
        d = c - a
        heading = math.atan2(d.y, d.x)
        pitch = -math.atan2(d.z, d.xy.length)
        water = Vector((d.y, -d.x, 0.0)).normalized()        # the land lies to the left of the way along the shore
        mid = (a + c) / 2
        b.box(mid - Vector((0, 0, 0.05)), (d.length + 0.06, 1.4, 0.1), M["planks"], rot=(0, pitch, heading), tile=1.0)
        # the deck's edge board on the water side: from the ford the deck itself is seen edge on, and this board
        # draws the boardwalk as a dark band under its rail, as in the reference. Over the bank it reaches down
        # no further than the ground
        edge = mid + water * 0.7
        low = max(mid.z - 0.36, max(ground_height(*(edge + d * f).xy) for f in (-0.5, 0.0, 0.5)) + 0.02)
        if mid.z - 0.04 - low > 0.06:
            b.box(Vector((edge.x, edge.y, (mid.z - 0.04 + low) / 2)), (d.length + 0.06, 0.06, mid.z - 0.04 - low), M["darkwood"],
                  rot=(0, pitch, heading), tile=1.0)
        vs = b.blob((0, 0, 0), (d.length * 0.52, 0.6, 0.05), M["snowcap"], subdiv=2, rough=0.3, seed=rng.randint(0, 999),
                    flat_bottom=True, uv_off=b.part_off())
        bmesh.ops.transform(b.bm, matrix=Matrix.Translation(mid) @ Matrix.Rotation(heading, 4, "Z") @ Matrix.Rotation(pitch, 4, "Y"),
                            verts=vs)
        for t in ((0.0, 0.5, 1.0) if i == len(walk) - 2 else (0.0, 0.5)):
            q = a.lerp(c, t)
            for k in (-1, 1):
                s = q + water * 0.65 * k
                g = ground_height(s.x, s.y)
                b.cylinder((s.x, s.y, min(g, -0.05) - 0.5), (s.x, s.y, q.z + (rail_h if k > 0 else 0.0)), 0.085, segs=6,
                           side=M["darkwood"], cap=M["logend"], tile=0.6)
        for h, rr in ((0.45, 0.04), (rail_h - 0.03, 0.05)):
            b.cylinder(a + water * 0.65 + Vector((0, 0, h)), c + water * 0.65 + Vector((0, 0, h)), rr, segs=6,
                       side=M["planks"], cap=M["logend"], tile=0.8)
        vs = b.blob((0, 0, 0), (d.length * 0.48, 0.07, 0.05), M["snowcap"], subdiv=2, rough=0.25, seed=rng.randint(0, 999),
                    flat_bottom=True, uv_off=b.part_off())
        bmesh.ops.transform(b.bm, matrix=Matrix.Translation(mid + water * 0.65 + Vector((0, 0, rail_h + 0.03)))
                            @ Matrix.Rotation(heading, 4, "Z") @ Matrix.Rotation(pitch, 4, "Y"), verts=vs)
    # the bank under the ramp: a heap of brown-grey rocks down to the water with a little snow caught on the biggest,
    # where the reference keeps the shore dark
    for fx, fy, r in ((0.535, 0.372, 0.45), (0.548, 0.381, 0.55), (0.561, 0.370, 0.5), (0.573, 0.383, 0.6),
                      (0.586, 0.372, 0.5), (0.596, 0.386, 0.45), (0.556, 0.390, 0.4), (0.579, 0.393, 0.45)):
        q = on_ground(fx, fy)
        z = ground_height(q.x, q.y)
        bb = b if off_lanes(q.x, q.y, r) else ghost
        bb.blob((q.x, q.y, z + r * 0.1), (r, r * 0.85, r * 0.7), M["bankrock"], subdiv=2, rough=0.3, seed=rng.randint(0, 999))
        if r > 0.45:
            bb.blob((q.x, q.y, z + r * 0.72), (r * 0.5, r * 0.4, r * 0.1), M["snowcap"], subdiv=2, rough=0.3,
                    seed=rng.randint(0, 999))
    # ---- two standing stones on the slope below the long house, deep in snow: rough slabs of granite, broader one way
    # than the other and leaning a little, with snow lying only where their faces look up: on their crowns and their
    # shoulders. The second stood in the lane up the bank (P8) and stands back from it, on the slope above the pool
    for n, (fx, fy, h, rx) in enumerate(((0.6265, 0.377, 1.45, 0.31), (0.6575, 0.377, 1.7, 0.5))):
        q = frame_point(fx, fy, 0.6)
        if n == 1:
            q = Vector((9.6, 30.7, 0.0))
        z = ground_height(q.x, q.y)
        seed = rng.randint(0, 99)
        srng = random.Random(seed)
        face = srng.uniform(0, math.pi)                 # the way its broad faces look
        lean = Vector((srng.uniform(-0.12, 0.12), srng.uniform(-0.12, 0.12), 0.0))
        place = Matrix.Translation((q.x, q.y, z)) @ Matrix.Rotation(face, 4, "Z")

        def stone_shape(vs, grow):
            for v in vs:        # a slab that narrows towards a blunt crown, its foot deep in the snow
                k = max(0.0, v.co.z / h)
                v.co.x *= (1.0 - 0.32 * k) * grow
                v.co.y *= (1.0 - 0.45 * k) * grow
                v.co.x += lean.x * v.co.z
                v.co.y += lean.y * v.co.z
                v.co.z *= grow
            bmesh.ops.transform(b.bm, matrix=place, verts=vs)

        stone_shape(b.blob((0, 0, h * 0.32), (rx * 1.25, rx * 0.62, h * 0.72), M["stone"], subdiv=4, rough=0.2, seed=seed,
                           nscale=3.0), 1.0)
        snow = b.blob((0, 0, h * 0.32), (rx * 1.25, rx * 0.62, h * 0.72), M["snowcap"], subdiv=4, rough=0.2, seed=seed, nscale=3.0)
        stone_shape(snow, 1.035)
        faces = {f for v in snow for f in v.link_faces}
        for f in faces:
            f.normal_update()
        bmesh.ops.delete(b.bm, geom=[f for f in faces if f.normal.z < 0.5 + 0.25 * noise.noise(f.calc_center_median() * 3.0)],
                         context="FACES")
        b.blob((q.x, q.y, z + 0.02), (rx * 1.6, rx * 1.3, 0.1), M["snowfar"], subdiv=2, rough=0.3, seed=rng.randint(0, 99),
               flat_bottom=True)
    # ---- rocks on the slope and along the water's edge: dark faces under caps of snow, a ledge of big blocks below
    # the white stones and a row of them under the forecourt's wall. Right of the hall the reference has a heap of
    # big dark boulders with only their tops under snow
    spots = [(0.640, 0.383, 0.6), (0.60, 0.40, 0.45), (0.585, 0.392, 0.35), (0.70, 0.405, 0.4), (0.775, 0.42, 0.5),
             (0.86, 0.425, 0.55), (0.83, 0.405, 0.35), (0.665, 0.412, 0.3), (0.72, 0.42, 0.3), (0.62, 0.388, 0.55),
             (0.632, 0.402, 0.5), (0.652, 0.398, 0.45)]
    under_wall = [(0.785, 0.388, 0.4), (0.80, 0.396, 0.35), (0.818, 0.386, 0.3), (0.84, 0.393, 0.45), (0.858, 0.386, 0.35),
                  (0.875, 0.394, 0.4), (0.888, 0.388, 0.4)]
    boulders = [(0.90, 0.428, 0.75), (0.928, 0.432, 0.5), (0.94, 0.458, 0.85), (0.965, 0.415, 0.5), (0.982, 0.42, 0.6),
                (0.99, 0.47, 0.5), (0.91, 0.415, 0.55), (0.962, 0.43, 0.6), (0.92, 0.45, 0.6), (0.975, 0.395, 0.45)]
    for i, (fx, fy, r) in enumerate(spots + under_wall + boulders):
        q = on_ground(fx, fy)
        z = ground_height(q.x, q.y)
        bb = b if off_lanes(q.x, q.y, r) else ghost
        bb.blob((q.x, q.y, z + r * 0.05), (r, r * 0.85, r * 0.7), M["bankrock"] if i < len(spots) else M["stone"], subdiv=3,
                rough=0.35, seed=rng.randint(0, 999))
        bb.blob((q.x, q.y + 0.05, z + r * 0.62), (r * 0.72, r * 0.58, r * 0.16), M["snowcap"], subdiv=2, rough=0.35,
                seed=rng.randint(0, 999))
    # ---- more stones, large and small, scattered down the slope: dark heads showing through the snow, and
    # patches where the snow has slid off the frozen earth
    waterline = ((0.55, 0.412), (0.61, 0.43), (0.682, 0.428), (0.82, 0.455), (0.895, 0.505), (1.0, 0.54))
    placed = 0
    while placed < 70:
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
            b.blob((q.x, q.y, z + 0.01), (r * 2.6, r * 1.9, 0.05), M["earth"], subdiv=2, rough=0.5, seed=rng.randint(0, 999),
                   flat_bottom=True, nscale=3.0)
            continue
        bb = b if off_lanes(q.x, q.y, r) else ghost
        bb.blob((q.x, q.y, z + r * 0.15), (r, r * rng.uniform(0.7, 0.95), r * rng.uniform(0.55, 0.8)), M["stone"], subdiv=2,
                rough=0.4, seed=rng.randint(0, 999))
        if rng.random() < 0.6:
            bb.blob((q.x, q.y + r * 0.1, z + r * 0.62), (r * 0.7, r * 0.6, r * 0.2), M["snowcap"], subdiv=2, rough=0.3,
                    seed=rng.randint(0, 999))
    # ---- the rail fence along the path in front of the long house, as far as the steps; the lane up the bank (P8)
    # runs through where its western posts stood, and it ends at the lane. What is left of it on either side of the
    # lane stands only where three posts or more still stand in a row: a post or two alone would read as a stray
    # frame beside the lane
    rail = [frame_point(fx, fy, 0.75) for fx, fy in ((0.598, 0.362), (0.625, 0.363), (0.652, 0.364), (0.680, 0.365), (0.708, 0.366),
                                                       (0.735, 0.367))]
    keep = [off_lanes(q.x, q.y, 0.3) for q in rail]
    k = 0
    while k < len(keep):
        n = 0
        while k + n < len(keep) and keep[k + n]:
            n += 1
        if 0 < n < 3:
            keep[k:k + n] = [False] * n
        k += max(n, 1)
    for q, kept in zip(rail, keep):
        z = ground_height(q.x, q.y)
        bb = b if kept else ghost
        bb.cylinder((q.x, q.y, z - 0.3), (q.x, q.y, z + 1.05), 0.06, segs=7, side=M["darkwood"], cap=M["logend"], tile=0.6)
        bb.blob((q.x, q.y, z + 1.08), (0.08, 0.08, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=rng.randint(0, 99))
    for (a, c), kept in zip(zip(rail[:-1], rail[1:]), (ka and kc for ka, kc in zip(keep[:-1], keep[1:]))):
        bb = b if kept else ghost
        for h in (0.5, 0.9):
            za = ground_height(a.x, a.y) + h
            zc = ground_height(c.x, c.y) + h
            bb.cylinder((a.x, a.y, za), (c.x, c.y, zc), 0.045, segs=6, side=M["planks"], cap=M["logend"], tile=0.8)
            snow_on_log(bb, (a.x, a.y, za), (c.x, c.y, zc), 0.055, rng.randint(0, 999))
    # ---- old posts in the pool, dark, driven into its bed, with a little ice where they meet the water
    for i, (fx, fy, h, lean) in enumerate(((0.421, 0.457, 0.55, 0.1), (0.4645, 0.460, 0.8, -0.25), (0.5065, 0.494, 0.22, 0.0),
                                           (0.552, 0.452, 0.5, 0.15))):
        q = frame_point(fx, fy, -0.05)
        top = Vector((q.x + lean * h, q.y, h))
        b.cylinder(post_foot(top, Vector((q.x, q.y, -1.2))), top, 0.09, 0.08, segs=8, side=M["darkwood"], cap=M["logend"],
                   tile=0.6)
        b.blob(top + Vector((0, 0, 0.03)), (0.1, 0.1, 0.05), M["snowcap"], subdiv=2, rough=0.25, seed=rng.randint(0, 99))
        b.blob((q.x, q.y, -0.05), (0.15, 0.14, 0.03), M["iceshelf"], subdiv=2, rough=0.3, seed=rng.randint(0, 99), flat_bottom=True)
    # ---- drifts down the slope left of the hall: the bank is rough ground. Right of it the boulders lie bare
    placed = 0
    while placed < 34:
        fx = rng.uniform(0.575, 0.89)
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
        r = rng.uniform(0.7, 1.9)
        bb = b if off_lanes(q.x, q.y, 0.7 * r) else ghost
        bb.blob((q.x, q.y, z - 0.05), (r, r * rng.uniform(0.5, 0.8), rng.uniform(0.16, 0.42)), M["snowfar"], subdiv=3,
                rough=0.35, seed=rng.randint(0, 999), flat_bottom=True)
    # ---- the lantern pillar right of the wall: a tall rough stone with a lantern on its crown, set in a collar of
    # iron. The lamp in the lantern's glass lights the stone's top and lays its warm pool on the snow round it
    q = frame_point(0.919, 0.377, 0.93)
    z = ground_height(q.x, q.y)
    to_cam = Vector((PLACE_XY[0] - q.x, PLACE_XY[1] - q.y, 0.0)).normalized()     # towards the placement frame's eye
    vs = b.blob((q.x, q.y, z + 0.62), (0.36, 0.3, 0.84), M["stone"], subdiv=3, rough=0.12, seed=rng.randint(0, 99), nscale=2.5)
    for v in vs:
        k = max(0.0, (v.co.z - z) / 1.46)
        v.co.x = q.x + (v.co.x - q.x) * (1 - 0.55 * k)
        v.co.y = q.y + (v.co.y - q.y) * (1 - 0.55 * k)
    crown = max(v.co.z for v in vs)
    b.cylinder((q.x, q.y, crown - 0.16), (q.x, q.y, crown + 0.03), 0.12, 0.11, segs=10, side=M["iron"], cap=M["iron"])
    lamp = Vector((q.x, q.y, crown + 0.03 + 0.02 + 0.15))
    lantern_head(b, lamp, math.atan2(to_cam.y, to_cam.x), 910)
    b.blob((q.x, q.y, z - 0.02), (0.75, 0.6, 0.14), M["snowfar"], subdiv=3, rough=0.3, seed=rng.randint(0, 99), flat_bottom=True)
    village_lamp("PillarLamp", lamp, 900.0, PILLAR_LAMP_COLOR, 7.0, shadows=True)
    # a dark post right of the pillar's pool, as in the reference
    q = on_ground(0.952, 0.407)
    z = ground_height(q.x, q.y)
    bb = b if off_lanes(q.x, q.y, 0.1) else ghost
    bb.cylinder((q.x, q.y, z - 0.3), (q.x, q.y, z + 0.95), 0.1, 0.09, segs=8, side=M["darkwood"], cap=M["logend"], tile=0.6)
    bb.blob((q.x, q.y, z + 0.98), (0.12, 0.12, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=rng.randint(0, 99))
    # ---- a low rail fence along the top of the forecourt wall, whose first post stands at the right of the top
    # of the steps, and a hand rail with snow on it down their left side. They come last, so that the parts
    # above keep their places and texture offsets
    tops = []
    for k, q in enumerate((s0, s1)):
        q = q + Vector((-run.y, run.x, 0)).normalized() * 0.72
        z = ground_height(q.x, q.y)
        b.cylinder((q.x, q.y, z - 0.3), (q.x, q.y, z + 0.85), 0.07, segs=7, side=M["darkwood"], cap=M["darkwood"])
        b.blob((q.x, q.y, z + 0.88), (0.09, 0.09, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=150 + k)
        tops.append(Vector((q.x, q.y, z + 0.78)))
    b.cylinder(tops[0], tops[1], 0.045, segs=6, side=M["planks"], cap=M["darkwood"])
    snow_on_log(b, tops[0], tops[1], 0.055, 152)
    posts = [w0.lerp(w1, t) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    for k, q in enumerate(posts):
        b.cylinder((q.x, q.y, 1.0), (q.x, q.y, 1.86), 0.06, segs=7, side=M["darkwood"], cap=M["darkwood"])
        b.blob((q.x, q.y, 1.89), (0.08, 0.08, 0.05), M["snowcap"], subdiv=2, rough=0.2, seed=160 + k)
    for k, (a, c) in enumerate(zip(posts[:-1], posts[1:])):
        b.cylinder((a.x, a.y, 1.76), (c.x, c.y, 1.76), 0.05, segs=6, side=M["planks"], cap=M["darkwood"])
        snow_on_log(b, (a.x, a.y, 1.76), (c.x, c.y, 1.76), 0.06, 170 + k)
    ghost.bm.free()
    return b.finish("VillageShore", "Village")


# the doors of the houses, as build_village records them: (house, the middle of the threshold's outer edge on the
# ground, the way out, the door's width). build_paths runs a path from each to its lane
DOORS = []


def door_marker(house, at, out, width, paths=True):
    """An empty, Door_<house>, in the Doors collection: where the house's door is (the middle of its threshold's
    outer edge, on the ground) and which way it opens, its arrow (local +Z) lying level and pointing out of the
    door; heading (degrees clockwise from north), clear (the height under its lintel), width and sill (the
    threshold's height) ride along on it. Unity gets them as markers (export_unity.py "doors"). paths: a path
    runs from it to the village's lanes (build_paths); the croft's runs to the road instead (ROAD_SPURS)."""
    heading = math.degrees(math.atan2(out.x, out.y)) % 360.0
    ob = bpy.data.objects.new("Door_" + house, None)
    ob.empty_display_type = "SINGLE_ARROW"
    ob.empty_display_size = 0.8
    ob.location = at
    ob.rotation_euler = (-math.pi / 2, 0.0, -math.radians(heading))     # the arrow (+Z) lies along the way out
    ob["heading"] = round(heading, 2)
    ob["clear"] = DOOR_CLEAR
    ob["width"] = width
    ob["sill"] = DOOR_SILL
    coll("Doors").objects.link(ob)
    if paths:
        DOORS.append((house, Vector(at), Vector(out).normalized(), width))
    return ob


def build_village():
    smoke = []
    for i, h in enumerate(HOUSES):
        x, y, z, rz = h["x"], h["y"], h["z"], h["rot"]
        chim = h.get("chimney", (0.0, 0.0))
        ob, glows, lamps, top, door = build_house(
            h["name"], h["W"], h["D"], h["wall_h"], h["pitch"], h.get("dragon", False), h.get("grand", False),
            chim, h.get("windows", ()), h.get("door"), seed=i * 17, side_windows=h.get("side_windows"),
            lanterns=h.get("lanterns", ()), porch=h.get("porch", False), barge=h.get("barge", "darkwood"),
            banks=h.get("banks", True), bank_gaps=h.get("bank_gaps", ()))
        ob.location = (x, y, z)
        ob.rotation_euler = (0, 0, rz)
        # the object's own matrix_world is not up to date until Blender next updates the scene
        mw = Matrix.Translation((x, y, z)) @ Matrix.Rotation(rz, 4, "Z")
        LAYOUT["instances"].append(dict(proto=ob.name, pos=[x, y, z], rot_z=rz, scale=1.0, unique=True))
        for j, (lp, out) in enumerate(glows):
            window_light("HouseLight_%d_%d" % (i, j), mw @ lp, mw.to_3x3() @ out)
        # the lanterns' lamps burn inside their glass, and light only a few metres round them
        for j, lp in enumerate(lamps):
            lamp_glass(mw @ lp, (0.17, 0.17, 0.24), rz)
            village_lamp("HouseLamp_%d_%d" % (i, j), mw @ lp, 1500.0, HOUSE_LAMP_COLOR, HOUSE_LAMP_REACH)
        if door is not None:
            door_marker(h["name"], mw @ door[0], mw.to_3x3() @ door[1],
                        DOOR_WIDE if h.get("grand") else DOOR_WIDTH)
        if top is not None and h.get("smoke", True):
            smoke.append(mw @ top)
    return smoke


# ============================================================== the zone's features
# What stands on the reserved spots of zone.json besides the houses: the smithy by the green, the three market stalls
# and the well on the green, the watch tower over the ford with a brazier on the landing below it, the outer post at
# the forest mouth (a brazier and the guards' lean-to beside the road), the barracks yard at the end of the back lane
# and the ford-warden's croft on the near bank. Each is built in its spot's own frame (Frame), every part seated on
# the ground under it, of the houses' tarred logs, dark planks, iron and snow-laden roofs. They are in the Village
# collection, the croft a house like the others, and but for the croft they have no colliders of their own
# (export_unity.py NO_COLLIDER): Unity gets plain boxes for what one would walk into instead (feature_box, in the
# Blockers collection), and none round what one could only snag on. Their fires burn in FeatureFire, which casts no
# shadow, so that the lamp in each fire lights what is round it; of their lamps only the forge's casts shadows in
# Unity (the village's eighth: the lamp posts, the step lamp and the pillar lamp have the other seven). All of it is
# built inside its own sequence of UV offsets (uv_detour), so the rest of the scene keeps its tile versions.
SPOT = {s["name"]: s for s in ZONE["reserved"]}
FEATURE_SPOTS = {}      # each feature object: the reserved spots it stands in on purpose (zone_clearance)
FEATURE_WHOLE = []      # what the ground-fit report takes as one piece, as it takes a house
FEATURE_HANGING = []    # and what burns in the air on purpose
ROAD_SPURS = []         # paths of trodden snow from a door to the road, laid with the road (build_paths)
ROAD_PATCHES = []       # ground trodden every way beside the road: (centre, radius)
ROAD_EARTH = []         # frozen earth on those: (centre, radius, count)
FIRES = []              # what burns: (place, size, seed) for FeatureFire, see build_fire
FIRE_COLOR = (1.0, 0.34, 0.07)


def feature_materials():
    """The materials only the features use. Their pictures are painted by texgen.py (FEATURE_TEXTURES)."""
    # hammered iron, dark, with rust in its pits: the smith's work, the braziers, the bands of the barrels
    M["forgediron"] = material("ForgedIron", "iron_albedo.png", "iron_normal.png", tint=(1.4, 1.4, 1.4), rough=0.6,
                               metal=0.6, normal_strength=1.2)
    M["charcoal"] = material("Charcoal", "charcoal_albedo.png", "charcoal_normal.png", rough=0.85, spec=0.3,
                             normal_strength=1.5)
    # glowing coals: their own light where the picture glows, dark charcoal between
    M["embers"] = material("Embers", "embers_albedo.png", "charcoal_normal.png", rough=0.9, emission=(1.0, 1.0, 1.0),
                           emission_strength=7.0)
    M["fireflame"] = material("FireFlame", None, None, tint=lin("ffb860"), emission=(1.0, 0.44, 0.11),
                              emission_strength=7.0, rough=1.0, spec=0.0)
    M["firecore"] = material("FireCore", None, None, tint=lin("ffe0a0"), emission=(1.0, 0.7, 0.34),
                             emission_strength=10.0, rough=1.0, spec=0.0)
    M["hide"] = material("StallHide", "hide_albedo.png", "hide_normal.png", tint=(0.6, 0.54, 0.48), rough=0.75, spec=0.3)
    M["wicker"] = material("Wicker", "wicker_albedo.png", "wicker_normal.png", tint=(0.85, 0.8, 0.75), rough=0.85,
                           spec=0.25, normal_strength=1.2)
    M["rope"] = material("Rope", "rope_albedo.png", "rope_normal.png", tint=(0.66, 0.62, 0.56), rough=0.9, spec=0.2)
    M["smithyfloor"] = material("SmithyFloor", "smithyfloor_albedo.png", "smithyfloor_normal.png", rough=0.95, spec=0.25,
                                normal_strength=1.2)
    # the forge's stones where the fire blackens them: the hearth's top and the chimney inside the smithy
    M["sootstone"] = material("SootStone", "astra_granite_albedo.png", "astra_granite_normal.png", tint=(0.17, 0.16, 0.155),
                              rough=0.9, spec=0.3, normal_strength=1.4, tiles="granite")
    M["quench"] = material("QuenchWater", None, None, tint=(0.004, 0.005, 0.005), rough=0.08, spec=0.7)
    M["fish"] = material("DriedFish", "hide_albedo.png", "hide_normal.png", tint=(0.8, 0.78, 0.72), rough=0.5, spec=0.45)
    M["peltred"] = material("PeltFox", "fur_albedo.png", "fur_normal.png", tint=(1.05, 0.5, 0.24), rough=1.0, spec=0.05,
                            normal_strength=2.0)
    M["peltdark"] = material("PeltBear", "fur_albedo.png", "fur_normal.png", tint=(0.34, 0.25, 0.18), rough=1.0, spec=0.05,
                             normal_strength=2.0)
    M["sack"] = material("Sackcloth", "rope_albedo.png", "wool_normal.png", tint=(0.62, 0.58, 0.52), rough=0.95, spec=0.1)
    M["shield"] = material("ShieldPaint", "planks_albedo.png", "planks_normal.png", tint=(0.5, 0.08, 0.045), rough=0.7)


class Frame:
    """A feature's own frame: x to its right, y the way it faces (facing: degrees clockwise from north), z up from
    the height z0. Calling it turns a local point into the world's; m is the matrix that does it."""

    def __init__(self, x, y, facing=0.0, z0=0.0):
        f = math.radians(facing)
        self.right = Vector((math.cos(f), -math.sin(f), 0.0))
        self.fwd = Vector((math.sin(f), math.cos(f), 0.0))
        self.turn = -f
        self.o = Vector((x, y, z0))
        self.rot = Matrix.Rotation(self.turn, 4, "Z")
        self.m = Matrix.Translation(self.o) @ self.rot

    def __call__(self, lx, ly, lz=0.0):
        return self.o + self.right * lx + self.fwd * ly + Vector((0.0, 0.0, lz))

    def local(self, p):
        """A world point in the frame."""
        d = Vector(p) - self.o
        return Vector((d.dot(self.right), d.dot(self.fwd), d.z))

    def ground(self, lx, ly):
        """The height of the ground under a local point, in the frame's z."""
        p = self(lx, ly)
        return terrain_ground(p.x, p.y) - self.o.z

    def lowest(self, lx, ly, rx, ry=None):
        """The lowest ground under the rectangle rx by ry (half sizes, along x and y) round a local point."""
        ry = rx if ry is None else ry
        return min(self.ground(lx + sx * rx, ly + sy * ry) for sx in (-1, 0, 1) for sy in (-1, 0, 1))

    def highest(self, lx, ly, rx, ry=None):
        ry = rx if ry is None else ry
        return max(self.ground(lx + sx * rx, ly + sy * ry) for sx in (-1, 0, 1) for sy in (-1, 0, 1))


def spot_frame(name, z0=None):
    """The frame of a reserved spot, its z0 the ground at its middle unless given."""
    s = SPOT[name]
    return Frame(s["pos"][0], s["pos"][1], s.get("facing", 0.0),
                 terrain_ground(*s["pos"]) if z0 is None else z0)


def fbox(b, F, c, size, mat, tilt=(0.0, 0.0, 0.0), tile=1.0, bevel=0.0, upright=False, uv_off=None, shape=None,
         bevel_segs=2):
    """A box in the frame F: c its middle, size along the frame's axes, tilted by tilt (radians about the frame's
    x, y and z). Its UVs are laid in the frame, so the planks' grain runs along the box however the frame turns;
    upright lays the planks picture up the box instead (upright_uv). shape(co), when given, moves each of its points
    (in the frame) before the box is set in the world. bevel_segs=1 cuts the bevel as a single chamfer: for the many
    small stones of a course, at less than half the triangles."""
    vs = b.box(c, size, mat, rot=tilt, tile=tile, bevel=bevel, uv_off=uv_off, bevel_segs=bevel_segs)
    if upright:
        upright_uv(b, vs, tile)
    if shape is not None:
        for v in vs:
            shape(v.co)
    bmesh.ops.transform(b.bm, matrix=F.m, verts=vs)
    return vs


def fcyl(b, F, p0, p1, r0, r1=None, **kw):
    """A cylinder between two points of the frame F (Builder.cylinder's arguments otherwise)."""
    return b.cylinder(F(*p0), F(*p1), r0, r1, **kw)


def fblob(b, F, c, radii, mat, subdiv=2, rough=0.25, seed=0, flat=True, turn=0.0, tilt=0.0, nscale=1.6, shape=None):
    """A blob (Builder.blob) at the point c of the frame F, turned by turn about z and tipped by tilt about x;
    shape(co) may move its points first, about its middle."""
    vs = b.blob((0, 0, 0), radii, mat, subdiv=subdiv, rough=rough, seed=seed, flat_bottom=flat, nscale=nscale,
                uv_off=b.part_off())
    if shape is not None:
        for v in vs:
            shape(v.co)
    bmesh.ops.transform(b.bm, matrix=F.m @ Matrix.Translation(Vector(c)) @ Matrix.Rotation(turn, 4, "Z") @
                        Matrix.Rotation(tilt, 4, "X"), verts=vs)
    return vs


def worn(vs, rng, amount=0.02, scale=3.0):
    """Knocks the points of a part about a little, so that squared timber and cut stone show wear."""
    off = Vector((rng.uniform(0, 99), rng.uniform(0, 99), rng.uniform(0, 99)))
    for v in vs:
        p = v.co * scale + off
        v.co += Vector((noise.noise(p), noise.noise(p + Vector((7.1, 0, 0))), noise.noise(p + Vector((0, 7.1, 0))))) * amount


def drift(b, F, lx, ly, radii, rng, turn=0.0):
    """A drift of snow on the ground at a local point of F: its foot under the snow round it, so it rises out of it,
    its top swelling gently out of the snow round it rather than standing on it like a cushion."""
    g = F.lowest(lx, ly, radii[0] * 0.7, radii[1] * 0.7)

    def settle(co):
        if co.z > 0.0:
            co.z *= min(1.0, co.z / radii[2]) ** 2

    return fblob(b, F, (lx, ly, g - 0.03), radii, M["snowcap"], subdiv=2, rough=0.35, seed=rng.randint(0, 999), turn=turn,
                 shape=settle)


def ground_patch(b, F, lx, ly, r, mat, seed, lift=0.012, rings=4, segs=18, rough=0.25):
    """A round patch lying on the ground round a local point of F, its edge wandering (rough of r): rings of points
    seated on the terrain lift metres over it, the outermost dipping under the snow."""
    off = random.Random(seed).uniform(0, 99)
    c = F(lx, ly)
    mid = b.bm.verts.new((c.x, c.y, terrain_ground(c.x, c.y) + lift))
    rings_v = []
    for k in range(1, rings + 1):
        ring = []
        for i in range(segs):
            a = 2 * math.pi * i / segs
            rr = r * k / rings * (1.0 + rough * noise.noise(Vector((math.cos(a) * 1.3 + off, math.sin(a) * 1.3, 0.37))))
            p = c + Vector((math.cos(a) * rr, math.sin(a) * rr, 0.0))
            ring.append(b.bm.verts.new((p.x, p.y, terrain_ground(p.x, p.y) + (lift if k < rings else -0.03))))
        rings_v.append(ring)
    faces = [b.bm.faces.new((mid, rings_v[0][i], rings_v[0][(i + 1) % segs])) for i in range(segs)]
    for k in range(rings - 1):
        for i in range(segs):
            j = (i + 1) % segs
            faces.append(b.bm.faces.new((rings_v[k][i], rings_v[k + 1][i], rings_v[k + 1][j], rings_v[k][j])))
    mi = b.mi(mat)
    uo = b.part_off()
    for f in faces:
        f.material_index = mi
        for loop in f.loops:
            loop[b.uv].uv = (loop.vert.co.x / 1.6 + uo[0], loop.vert.co.y / 1.6 + uo[1])


def feature_box(name, F, c, size, turn=0.0, tilt=(0.0, 0.0)):
    """A box collider for Unity standing in for part of a feature: c its middle in the frame F, size along the
    frame's axes, turned by turn about z and tilted by tilt about x and y. It is an object of the Blockers collection
    on the unit box mesh (ColliderBox, build_blockers), which export_unity.py sends as a BoxCollider."""
    ob = bpy.data.objects.new(name, bpy.data.meshes["ColliderBox"])
    ob.location = F(*c)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (F.rot.to_3x3() @ Euler((tilt[0], tilt[1], turn)).to_matrix()).to_quaternion()
    ob.scale = size
    ob.hide_render = True
    ob["unity_layer"] = 0
    coll("Blockers").objects.link(ob)
    return ob


def feature_finish(b, name, spots, whole=True):
    """Ends a feature's object: in the Village collection, standing on the spots it is built for."""
    ob = b.finish(name, "Village")
    FEATURE_SPOTS[name] = tuple(spots)
    if whole:
        FEATURE_WHOLE.append(name)
    return ob


def slope_matrix(F, e0, e1, r0):
    """The matrix that lays a part modelled flat at the origin onto a roof slope of the frame F: e0 and e1 the two
    ends of its eave and r0 the ridge above e0 (local points). The part's x runs along the eave, its y up the slope
    and its z out of the roof. Returns the matrix, the eave's length and the slope's."""
    e0, e1, r0 = Vector(e0), Vector(e1), Vector(r0)
    x = (e1 - e0).normalized()
    up = r0 - e0
    y = (up - x * up.dot(x)).normalized()
    z = x.cross(y)
    if z.z < 0:
        x, z = -x, -z           # z out of the roof, y still up the slope
    rise = up.dot(y)
    mid = (e0 + e1) / 2 + y * rise / 2
    return F.m @ Matrix.Translation(mid) @ Matrix((x, y, z)).transposed().to_4x4(), (e1 - e0).length, rise


def roof_slope(b, F, e0, e1, r0, rng, under="planks", th=0.07, snow=0.16, eave_over=0.06, roll=True, lumps=2,
               boards=True, rafters=0, rafter=(0.1, 0.13), crest=False):
    """One slope of a small roof in the frame F, from its eave (e0 to e1) up to its ridge (r0 above e0): rafters
    (as many as rafters) under boards laid down the slope (or under one hide), and over them one even layer of the
    roof snow, rounded over at the eave, where it hangs a little over the edge, with a few low swells in it; crest
    rounds it over at the top edge too, for a roof of one slope. Returns the slope's matrix (slope_matrix)."""
    m, length, rise = slope_matrix(F, e0, e1, r0)
    quarter = Matrix.Rotation(math.pi / 2, 4, "Z")
    if boards:
        n = max(2, round(length / 0.24))
        w = length / n
        for k in range(n):
            x = -length / 2 + (k + 0.5) * w
            # built lying along x, so that the planks picture's grain runs down the slope once it is turned
            vs = b.box((rng.uniform(-0.02, 0.02), -x, -th / 2 - rng.uniform(0.0, 0.012)), (rise + 0.04, w - 0.008, th),
                       M[under], uv_off=b.part_off())
            bmesh.ops.transform(b.bm, matrix=m @ quarter, verts=vs)
    else:
        vs = b.box((0, 0, -th / 2), (length, rise, th), M[under], tile=1.6, uv_off=b.part_off())
        bmesh.ops.transform(b.bm, matrix=m, verts=vs)
    for k in range(rafters):
        x = -length / 2 + 0.12 + k * (length - 0.24) / max(1, rafters - 1)
        vs = b.box((0.0, -x, -th - rafter[1] / 2), (rise + 0.1, rafter[0], rafter[1]), M["darkwood"],
                   uv_off=b.part_off())
        bmesh.ops.transform(b.bm, matrix=m @ quarter, verts=vs)
    # the snow: tiles laid square on the slope
    off = b.part_off()
    vs = b.box((0, -eave_over / 2, snow / 2), (length + 0.05, rise + eave_over, snow), M["roof"], tile=ROOF_SNOW_TILE,
               uv_off=off)
    bmesh.ops.transform(b.bm, matrix=m, verts=vs)
    edges = ([(-rise / 2 - eave_over, 0.62)] if roll else []) + ([(rise / 2, 0.5)] if crest else [])
    for y0, size in edges:
        ring = b.cylinder(Vector((-length / 2 - 0.03, y0, snow * 0.45)), Vector((length / 2 + 0.03, y0, snow * 0.45)),
                          snow * size, segs=8, side=M["roof"], cap=M["roof"], tile=0.6, jitter=0.25,
                          seed=rng.randint(0, 999), rings=max(2, round(length / 0.5)))
        bmesh.ops.transform(b.bm, matrix=m, verts=[v for r in ring for v in r])
    for k in range(lumps):
        ry = rise * rng.uniform(0.12, 0.2)
        vs = b.blob((rng.uniform(-0.3, 0.3) * length, rng.uniform(-0.3, 0.15) * rise, snow - 0.02),
                    (ry * rng.uniform(1.4, 2.2), ry, rng.uniform(0.04, 0.07)), M["roof"], subdiv=2, rough=0.3,
                    seed=rng.randint(0, 999), flat_bottom=True, uv_off=off)
        bmesh.ops.transform(b.bm, matrix=m, verts=vs)
    return m


def wall_log(b, F, p0, p1, r, rng):
    """A course of a tarred log wall, as the houses have them."""
    b.cylinder(F(*p0), F(*p1), r, segs=10, side=M["logwall"], cap=M["logend"], tile=1.2, jitter=0.05,
               seed=rng.randint(0, 9999), face=LOG_PICTURE)


def pole(b, F, p0, p1, r0, r1=None, mat="oldlog", rng=None, segs=8):
    """A round pole of barked or weathered wood with sawn ends."""
    return b.cylinder(F(*p0), F(*p1), r0, r1, segs=segs, side=M[mat], cap=M["logend"], tile=0.7, jitter=0.08,
                      seed=rng.randint(0, 9999) if rng else 0)


def ring_points(F, c, r, z, n=14, close=True):
    """Points round a circle of the frame F (its middle c, radius r, height z)."""
    return [F(c[0] + r * math.cos(2 * math.pi * i / n), c[1] + r * math.sin(2 * math.pi * i / n), z)
            for i in range(n + 1 if close else n)]


def build_fire(at, size, seed):
    """Hands a fire to FeatureFire: a bed of embers and tongues of flame at the point at (world), size the bed's
    radius. Returns where its lamp burns: inside the flames, low over the embers."""
    FIRES.append((Vector(at), size, seed))
    return Vector(at) + Vector((0, 0, size * 0.6))


def build_feature_fires():
    """All the features' fires in one object, FeatureFire, which casts no shadow (in Unity neither), so that the lamp
    inside each fire lights what is round it: a glowing bed of embers, tongues of flame over it, the tallest in the
    middle, each drawn to a wavering point, and a hot core low among them."""
    if not FIRES:
        return None
    b = Builder()
    for at, size, seed in FIRES:
        rng = random.Random(seed)
        b.blob(at + Vector((0, 0, 0.01)), (size * 0.85, size * 0.8, size * 0.28), M["embers"], subdiv=2, rough=0.35,
               seed=seed, flat_bottom=True, uv_off=b.part_off())
        n = rng.choice((4, 5))
        for k in range(n):
            a = 2 * math.pi * k / n + rng.uniform(-0.4, 0.4)
            d = size * (0.0 if k == 0 else rng.uniform(0.25, 0.55))
            h = size * (2.1 if k == 0 else rng.uniform(1.0, 1.6))
            w = size * rng.uniform(0.28, 0.38)
            lean = rng.uniform(-0.3, 0.3)
            vs = b.blob((0, 0, 0), (w, w * 0.8, h / 2), M["fireflame"], subdiv=2, rough=0.25, seed=rng.randint(0, 999),
                        uv_off=b.part_off())
            for v in vs:
                t = max(0.0, (v.co.z + h / 2) / h)        # 0 at its foot, 1 at its tip
                s = 1.0 - 0.85 * t ** 1.3
                v.co.x = v.co.x * s + lean * size * t * t
                v.co.y *= s
            c = at + Vector((d * math.cos(a), d * math.sin(a), h / 2 + size * 0.05))
            bmesh.ops.transform(b.bm, matrix=Matrix.Translation(c) @ Matrix.Rotation(a, 4, "Z"), verts=vs)
        b.blob(at + Vector((0, 0, size * 0.25)), (size * 0.45, size * 0.45, size * 0.3), M["firecore"], subdiv=2,
               rough=0.2, seed=seed + 1, uv_off=b.part_off())
    ob = b.finish("FeatureFire", "Village")
    ob.visible_shadow = False
    ob["cast_shadows"] = False
    FEATURE_HANGING.append(ob.name)
    FEATURE_SPOTS[ob.name] = tuple(SPOT)
    return ob


def fire_lamp(name, at, watts, reach, shadows=False):
    """The lamp of a fire, burning inside its flames (build_fire), and reaching reach metres."""
    ob = point_light(name, Vector(at), watts, FIRE_COLOR, 0.15, mirrored=False)
    limit_range(ob, reach * 0.55, reach)
    if shadows:
        ob["shadows"] = True
    return ob


# ---- goods and gear
def barrel(b, F, lx, ly, g, r, h, rng, lid=True, snow=False):
    """A barrel standing on the ground (g, in the frame's z) at a local point: bulging staves of planks bound by
    four iron hoops, and a lid of boards (snow on it, out in the open)."""
    rings = b.cylinder(F(lx, ly, g - 0.02), F(lx, ly, g + h), r * 0.86, r * 0.86, segs=14, side=M["planks"],
                       cap=M["planks"] if lid else None, tile=0.6, rings=4, seed=rng.randint(0, 999))
    for k, ring in enumerate(rings):
        t = k / 4
        bulge = 1.0 + 0.16 * math.sin(math.pi * t)
        c = F(lx, ly, (g - 0.02) + (h + 0.02) * t)
        for v in ring:
            d = v.co - c
            d.z = 0.0
            v.co = c + d * bulge + Vector((0, 0, v.co.z - c.z))
    for t in (0.1, 0.3, 0.7, 0.9):
        rr = r * 0.86 * (1.0 + 0.16 * math.sin(math.pi * t)) + 0.006
        z = g - 0.02 + (h + 0.02) * t
        b.cylinder(F(lx, ly, z - 0.018), F(lx, ly, z + 0.018), rr, segs=14, side=M["forgediron"], tile=0.4)
    if snow:
        fblob(b, F, (lx, ly, g + h - 0.005), (r * 0.8, r * 0.78, 0.05), M["snowcap"], subdiv=2, rough=0.3,
              seed=rng.randint(0, 999))


def basket(b, F, c, r, h, rng, fill, snow=False):
    """A wicker basket standing at the local point c (its foot): sides of woven withies widening to a rim bound round
    its mouth, and what it holds heaped in it (fill: a material); snow on that, out in the open."""
    p0 = F(c[0], c[1], c[2])
    b.cylinder(p0, F(c[0], c[1], c[2] + h), r * 0.8, r, segs=14, side=M["wicker"], tile=0.45)
    b.cylinder(p0, p0 + Vector((0, 0, 0.02)), r * 0.8, segs=14, side=M["wicker"], cap=M["wicker"], tile=0.45)
    wire(b, ring_points(F, c, r * 1.02, c[2] + h), 0.016, segs=5, mat=M["wicker"])
    fblob(b, F, (c[0], c[1], c[2] + h * 0.72), (r * 0.92, r * 0.92, h * 0.34), fill, subdiv=2, rough=0.45,
          seed=rng.randint(0, 999), nscale=4.0)
    if snow:
        fblob(b, F, (c[0], c[1], c[2] + h * 0.98), (r * 0.7, r * 0.68, 0.04), M["snowcap"], subdiv=2, rough=0.3,
              seed=rng.randint(0, 999))


def rope_coil(b, F, c, R, turns, r, rng):
    """A coil of rope lying on the ground or a counter at the local point c: turns laid one on another."""
    n = 10
    a0 = rng.uniform(0, 2 * math.pi)
    pts = []
    for i in range(int(turns * n) + 1):
        a = a0 + 2 * math.pi * i / n
        rr = R * (1.0 + 0.05 * math.sin(3.0 * a))
        pts.append(F(c[0] + rr * math.cos(a), c[1] + rr * math.sin(a), c[2] + r + (i / n) * 1.7 * r))
    wire(b, pts, r, segs=5, mat=M["rope"])


def sack(b, F, c, rng, size=1.0, lean=0.0):
    """A full sack standing at the local point c: a body heavy at its foot, narrowing to a neck tied with cord."""
    h = 0.55 * size
    fblob(b, F, (c[0], c[1], c[2] + h * 0.42), (0.21 * size, 0.17 * size, h * 0.48), M["sack"], subdiv=2, rough=0.2,
          seed=rng.randint(0, 999), tilt=lean)
    top = F(c[0], c[1] - math.sin(lean) * h * 0.85, c[2] + h * 0.85)
    b.cylinder(top, top + Vector((0, 0, 0.1 * size)), 0.06 * size, 0.08 * size, segs=8, side=M["sack"], cap=M["sack"])
    b.cylinder(top + Vector((0, 0, 0.02)), top + Vector((0, 0, 0.045)), 0.066 * size, segs=8, side=M["rope"])


# a stretched hide's outline: (t, half breadth over the pelt's half breadth), t from the top of its head (0) down
# its back to the rump (1) and on down the tail; the forelegs and the hind legs splay out to the sides as flaps
PELT_OUTLINE = ((0.0, 0.1), (0.05, 0.24), (0.1, 0.2), (0.14, 0.16), (0.19, 0.5), (0.24, 0.92), (0.29, 0.98),
                (0.33, 0.55), (0.42, 0.5), (0.6, 0.54), (0.7, 0.62), (0.77, 0.96), (0.83, 1.0), (0.88, 0.56),
                (0.95, 0.3), (1.0, 0.09))


def pelt(b, F, top, w, h, mat, rng, turn=0.0, tail=0.28):
    """A pelt hung by its head from a pole at the local point top: a stretched hide, its fur out both ways, the head
    and neck at the top, the forelegs and hind legs splayed out from the body (PELT_OUTLINE) and the tail hanging
    below (tail: its length over h); the hide sags a little away from what it hangs on. w is its breadth across the
    legs, h its length from the head to the rump."""
    seed = rng.randint(0, 999)
    off = Vector((seed * 0.37, seed * 0.11, 0.0))
    outline = list(PELT_OUTLINE) + [(1.0 + tail * 0.8, 0.07), (1.0 + tail, 0.0)]

    def half(t):
        for (t0, a0), (t1, a1) in zip(outline[:-1], outline[1:]):
            if t <= t1:
                return a0 + (a1 - a0) * (t - t0) / max(1e-6, t1 - t0)
        return 0.0

    ts = sorted({round(k * 0.08, 4) for k in range(int((1.0 + tail) / 0.08) + 1)} | {t for t, _ in outline})
    across = 4
    R = Matrix.Rotation(turn, 4, "Z")
    mi = b.mi(mat)
    uo = b.part_off()
    sheets = []
    for side in (1, -1):
        rows = []
        for t in ts:
            hw = max(0.004, half(t) * w / 2)
            row = []
            for k in range(across + 1):
                u = -1.0 + 2.0 * k / across
                x = u * hw
                z = -t * h
                sag = 0.025 * math.sin(math.pi * min(1.0, t)) * (1.0 - 0.5 * u * u)
                y = sag + 0.012 * noise.noise(Vector((x * 6.0, z * 6.0, 0.5)) + off) + (0.006 if side > 0 else -0.006)
                p = Vector(top) + (R @ Vector((x, y, z)))
                row.append(b.bm.verts.new(F(p.x, p.y, p.z)))
            rows.append(row)
        for r0, r1 in zip(rows[:-1], rows[1:]):
            for k in range(across):
                quad = (r0[k], r0[k + 1], r1[k + 1], r1[k]) if side > 0 else (r0[k], r1[k], r1[k + 1], r0[k + 1])
                f = b.bm.faces.new(quad)
                f.material_index = mi
                for loop in f.loops:
                    lp = F.local(loop.vert.co) - Vector(top)
                    loop[b.uv].uv = ((lp.x + lp.y) / 0.45 + uo[0], lp.z / 0.45 + uo[1])
        sheets.append(rows)
    # the edges joined, so that the hide has a thickness seen edge on
    front, back_ = sheets
    for r in range(len(ts) - 1):
        for k in (0, across):
            quad = (front[r][k], front[r + 1][k], back_[r + 1][k], back_[r][k]) if k == 0 else \
                (front[r][k], back_[r][k], back_[r + 1][k], front[r + 1][k])
            f = b.bm.faces.new(quad)
            f.material_index = mi


def stockfish(b, F, top, rng, turn=0.0):
    """A dried cod hung by its tail at the local point top: flat, broadening from the tail to the open head."""
    L = rng.uniform(0.26, 0.34)

    def shape(co):
        t = (L / 2 - co.z) / L                  # 0 at the tail, 1 at the head
        co.x *= 0.3 + 0.7 * max(0.0, t) ** 0.6

    fblob(b, F, (top[0], top[1], top[2] - L / 2), (0.055, 0.012, L / 2), M["fish"], subdiv=1, rough=0.1,
          seed=rng.randint(0, 999), flat=False, turn=turn + rng.uniform(-0.3, 0.3), shape=shape)


# ---- the smithy
def build_smithy():
    """The smithy on the green's east side (zone.json Smithy): an open-fronted shed of tarred logs whose gable stands
    open to the green, its roof heavy with snow. At the back the stone forge, its coals aglow under an iron hood and a
    stone chimney that smokes; the bellows beside it, the quench trough, the smith's tools on a rack on the south
    wall and his wares on a shelf on the north one; the anvil on its stump just inside the open front (zone.json
    Anvil) and a bin of charcoal in the corner. The floor is trodden earth, black with soot. The forge's lamp is the
    one of the features that casts shadows in Unity: inside the shed its light stays between the walls and falls out
    through the open front onto the snow. Returns where its smoke rises."""
    s = SPOT["Smithy"]
    F0 = Frame(s["pos"][0], s["pos"][1], s["facing"])
    rng = random.Random(9101)
    hw, back, front = 2.4, -2.2, 2.42        # the walls' half breadth, the back wall's line and the open front's
    r = 0.15
    step = 2 * r * 0.9
    over = 0.3
    # the walls stand on a footing of stones, level a little over the highest ground along them
    lines = [(sx * hw, y) for sx in (-1, 1) for y in (back, 0.0, front)] + [(x, back) for x in (-1.2, 0.0, 1.2)]
    z0 = max(terrain_ground(*F0(x, y).xy) for x, y in lines) + 0.06
    F = Frame(s["pos"][0], s["pos"][1], s["facing"], z0)
    b = Builder()
    n = 8
    top = r + n * step                          # the top of the side walls (the eaves' walls)
    pitch = math.radians(40)
    tanp = math.tan(pitch)
    eave = 0.5
    ridge = top + hw * tanp
    lift = 0.3                                  # the roof's boards over the line from the plates to the ridge (rafters)

    def footing(x0, y0, x1, y1):
        """Squared stones under a wall from (x0, y0) to (x1, y1): their tops level just over z0, their feet in the
        ground under them."""
        d = Vector((x1 - x0, y1 - y0, 0.0))
        total = d.length
        d.normalize()
        t = 0.0
        while t < total - 0.05:
            L = min(rng.uniform(0.55, 0.85), total - t)
            mx, my = x0 + d.x * (t + L / 2), y0 + d.y * (t + L / 2)
            g = F.lowest(mx, my, max(abs(d.x) * L / 2, 0.15), max(abs(d.y) * L / 2, 0.15))
            h = 0.02 - (g - 0.15)
            size = (L - 0.03, 0.36, h) if abs(d.x) > 0.5 else (0.36, L - 0.03, h)
            worn(fbox(b, F, (mx, my, 0.02 - h / 2), size, M["wallstone"], tile=0.8), rng, 0.018)
            t += L

    for sx in (-1, 1):
        footing(sx * hw, back - 0.1, sx * hw, front + 0.1)
    footing(-hw - 0.1, back, hw + 0.1, back)
    # the side walls run from the back corner to the open front, where their log ends are held between squared
    # posts; the back wall's courses sit half a log higher, so the logs cross at the back corners
    for k in range(n):
        z = r + k * step
        for sx in (-1, 1):
            wall_log(b, F, (sx * hw, back - over, z), (sx * hw, front + 0.12, z), r * rng.uniform(0.92, 1.05), rng)
        wall_log(b, F, (-hw - over, back, z + step / 2), (hw + over, back, z + step / 2), r * rng.uniform(0.92, 1.05), rng)
    wall_log(b, F, (-hw - over, back, r - step / 2), (hw + over, back, r - step / 2), r, rng)
    # the back gable: shortening logs up under the roof's boards
    z = top + step / 2
    while z < ridge + lift - 0.4:
        half = (ridge + lift - 0.1 - z - r) / tanp
        wall_log(b, F, (-half, back, z), (half, back, z), r * 0.95, rng)
        z += step
    for sx in (-1, 1):
        for side in (-1, 1):
            worn(fbox(b, F, (sx * hw + side * (r + 0.07), front + 0.02, (top + 0.02) / 2), (0.13, 0.17, top - 0.02),
                      M["darkwood"], bevel=0.015, upright=True, tile=0.9), rng, 0.006)
    # the front: a heavy tie beam across the open gable on the wall plates' ends, and over it the gable boarded with
    # upright planks, their tops cut along the roof, a king post down its middle from the beam to the ridge beam
    beam_top = top + 0.1
    worn(fbox(b, F, (0, front + 0.02, beam_top - 0.12), (2 * hw + 0.2, 0.26, 0.24), M["darkwood"], bevel=0.02), rng, 0.01)
    nb = 19
    span = 2 * (hw + 0.1)
    board_top = ridge + lift - 0.13             # the gable boards' tops at the ridge, under the roof's boards

    def cut(co):
        co.z = max(beam_top + 0.05, board_top - abs(co.x) * tanp) if co.z > beam_top + 0.5 else beam_top

    for i in range(nb):
        xa = -hw - 0.1 + i * span / nb
        xb = xa + span / nb
        if board_top - max(abs(xa), abs(xb)) * tanp < beam_top + 0.1:
            continue
        fbox(b, F, ((xa + xb) / 2, front + 0.06 + rng.uniform(0.0, 0.012), beam_top + 1.1), (xb - xa - 0.012, 0.05, 2.2),
             M["darkwood"], upright=True, tile=0.9, shape=cut)
    ridge_beam = ridge - 0.08                   # its middle: its top carries the rafters' heads
    fbox(b, F, (0, front + 0.14, (beam_top + ridge_beam - 0.1) / 2), (0.2, 0.18, ridge_beam - 0.1 - beam_top),
         M["darkwood"], bevel=0.02)
    # the roof: a ridge beam and wall plates, rafters on them under the boards, and the snow over it all
    fbox(b, F, (0, (back + front) / 2, ridge_beam), (0.2, front - back + 0.9, 0.2), M["darkwood"], bevel=0.02)
    for sx in (-1, 1):
        fbox(b, F, (sx * (hw - 0.02), (back + front) / 2, top - 0.05), (0.2, front - back + 0.5, 0.14), M["darkwood"],
             bevel=0.015)
    ye0, ye1 = back - 0.42, front + 0.45
    zr = ridge + lift
    ez = top - eave * tanp + lift
    for sx in (-1, 1):
        roof_slope(b, F, (sx * (hw + eave), ye0, ez), (sx * (hw + eave), ye1, ez), (0.0, ye0, zr), rng, th=0.08,
                   snow=0.17, lumps=2, rafters=6)

    def hug(co):
        co.z -= 0.9 * tanp * abs(co.x)

    fblob(b, F, (0, (ye0 + ye1) / 2, zr + 0.17), (0.22, (ye1 - ye0) / 2 + 0.02, 0.1), M["roof"], subdiv=3, rough=0.3,
          seed=rng.randint(0, 999), flat=False, nscale=3.0, shape=hug)
    # the forge: a hearth of squared stones against the back wall, its top at a smith's waist, the fire in a pot in
    # its middle and the stone chimney rising from its back half through the roof
    fx, fy, fw, fd = 0.45, back + 0.82, 1.55, 1.2
    gh = F.lowest(fx, fy, fw / 2, fd / 2)
    htop = F.ground(fx, fy + fd / 2 + 0.4) + 0.78
    courses = 3
    zc = gh - 0.06
    ch = (htop - 0.1 - zc) / courses
    for k in range(courses):
        zb = zc + k * ch
        # the front face, then the two sides, joints staggered from course to course
        x = fx - fw / 2 + (0.0 if k % 2 == 0 else -0.18)
        while x < fx + fw / 2 - 0.05:
            L = min(rng.uniform(0.34, 0.5), fx + fw / 2 - x)
            a = max(x, fx - fw / 2)
            worn(fbox(b, F, ((a + x + L) / 2, fy + fd / 2 - 0.16, zb + ch / 2), (x + L - a - 0.02, 0.32, ch - 0.015),
                      M["wallstone"], tile=0.8, bevel=0.025, bevel_segs=1), rng, 0.01)
            x += L
        for sx in (-1, 1):
            yy = fy - fd / 2 + (0.0 if k % 2 else 0.15)
            while yy < fy + fd / 2 - 0.33:
                L = min(rng.uniform(0.3, 0.45), fy + fd / 2 - 0.32 - yy)
                a = max(yy, fy - fd / 2)
                worn(fbox(b, F, (fx + sx * (fw / 2 - 0.14), (a + yy + L) / 2, zb + ch / 2),
                          (0.28, yy + L - a - 0.02, ch - 0.015), M["wallstone"], tile=0.8, bevel=0.025, bevel_segs=1),
                     rng, 0.01)
                yy += L
    fbox(b, F, (fx, fy, (zc + htop - 0.1) / 2), (fw - 0.3, fd - 0.3, htop - 0.1 - zc), M["wallstone"], tile=0.8)
    for sx in (-1, 1):          # the top: two slabs that stand out a little over the courses
        worn(fbox(b, F, (fx + sx * fw / 4, fy, htop - 0.05), (fw / 2 + 0.02, fd + 0.06, 0.1), M["sootstone"], tile=0.8,
                  bevel=0.03), rng, 0.01)
    # the fire pot: a ring of dark stones round the coals, in the front half of the hearth, where the smith stands
    # to it, and the fire's light falls over the hearth's edge onto the floor and out of the open front
    pot = Vector((fx, fy + 0.3, htop))
    for k in range(7):
        a = 2 * math.pi * k / 7 + 0.3
        fblob(b, F, (pot.x + 0.3 * math.cos(a), pot.y + 0.24 * math.sin(a), htop + 0.02), (0.1, 0.08, 0.07),
              M["charcoal"], subdiv=1, rough=0.3, seed=rng.randint(0, 999))
    fblob(b, F, (pot.x, pot.y - 0.05, htop + 0.01), (0.42, 0.3, 0.07), M["charcoal"], subdiv=2, rough=0.35,
          seed=rng.randint(0, 999))
    fire_at = build_fire(F(pot.x, pot.y, htop + 0.05), 0.2, 9201)
    # the chimney, from the hearth's back half up through the roof beside the ridge
    cw, cd = 0.95, 0.72
    cy = back + 0.15 + cd / 2
    zt = ridge + lift + 0.75
    zs = ridge - 0.6                            # where it passes out through the roof: black with soot under it
    worn(fbox(b, F, (fx, cy, (htop + zs) / 2), (cw, cd, zs - htop), M["sootstone"], tile=0.8, bevel=0.04), rng, 0.015)
    worn(fbox(b, F, (fx, cy, (zs + zt) / 2), (cw, cd, zt - zs), M["stone"], tile=0.8, bevel=0.04), rng, 0.015)
    fbox(b, F, (fx, cy, zt + 0.05), (cw + 0.18, cd + 0.18, 0.1), M["stone"], tile=0.8, bevel=0.02)
    fblob(b, F, (fx, cy, zt + 0.1), (0.5, 0.42, 0.06), M["snowcap"], subdiv=2, rough=0.2, seed=rng.randint(0, 99))
    smoke = F(fx, cy, zt + 0.2)
    # the hood: iron plates from over the hearth's front up to the chimney's face, black with soot, open below and
    # seen from inside as well; rivets along its lower edge
    hz0, hz1 = htop + 1.1, htop + 1.6
    hood_front, hood_back = fy + fd / 2 - 0.05, cy + cd / 2

    def taper(co):
        if co.z > (hz0 + hz1) / 2:
            co.x = fx + (co.x - fx) * (cw * 0.92) / (fw - 0.05)
            co.y = hood_back + 0.01

    vs = fbox(b, F, (fx, (hood_front + hood_back) / 2, (hz0 + hz1) / 2), (fw - 0.05, hood_front - hood_back, hz1 - hz0),
              M["forgediron"], tile=0.8, shape=taper)
    faces = list({f for v in vs for f in v.link_faces})
    for f in faces:
        f.normal_update()
    drop = [f for f in faces if f.calc_area() < 1e-5 or abs(f.normal.z) > 0.9 or f.normal.dot(F.fwd) < -0.9]
    bmesh.ops.delete(b.bm, geom=drop, context="FACES")
    shell = [f for f in faces if f not in drop]
    inner = [g for g in bmesh.ops.duplicate(b.bm, geom=shell)["geom"] if isinstance(g, bmesh.types.BMFace)]
    bmesh.ops.reverse_faces(b.bm, faces=inner)
    mid = F(fx, (hood_front + hood_back) / 2, hz0)
    for v in {v for f in inner for v in f.verts}:
        v.co += (mid - v.co).normalized() * 0.015
    for k in range(5):
        fblob(b, F, (fx - (fw - 0.2) / 2 + k * (fw - 0.2) / 4, hood_front - 0.025, hz0 + 0.03), (0.018, 0.012, 0.018),
              M["forgediron"], subdiv=1, rough=0.0, flat=False)
    # the bellows on the forge's north side: two boards hinged at the nozzle, pleated leather between them on a low
    # frame; a rope from the top board up to a lever on a post, its handle within the smith's reach
    bx0, bx1 = 2.04, fx + fw / 2 + 0.08            # the back end by the wall and the nozzle end by the hearth
    by = fy + 0.15
    gb = F.lowest((bx0 + bx1) / 2, by, 0.45, 0.32)
    bz = gb + 0.55
    for sx in (-1, 1):
        for sy in (-1, 1):
            px, py = (bx0 + bx1) / 2 + sx * 0.3, by + sy * 0.22
            pole(b, F, (px, py, F.ground(px, py) - 0.2), (px, py, bz - 0.13), 0.035, mat="darkwood", rng=rng)
    fbox(b, F, ((bx0 + bx1) / 2, by, bz - 0.115), (bx0 - bx1 + 0.1, 0.56, 0.04), M["darkwood"])
    rings = b.cylinder(Vector((bx0, by, 0.0)), Vector((bx1, by, 0.0)), 1.0, segs=12, side=M["leather"],
                       cap=M["leather"], rings=6)
    for k, ring in enumerate(rings):
        t = k / 6
        swell = 1.0 + (0.08 if k % 2 else -0.03) * (1.0 - t)
        w, h = (0.3 - 0.2 * t) * swell, (0.27 - 0.19 * t) * swell
        xk = bx0 + (bx1 - bx0) * t
        for v in ring:
            d = v.co - Vector((xk, by, 0.0))
            v.co = Vector((xk, by + d.y * w, bz - 0.075 + h / 2 + d.z * h / 2))
    bmesh.ops.transform(b.bm, matrix=F.m, verts=[v for ring in rings for v in ring])

    def board(z_at):
        def shape(co):
            t = max(0.0, min(1.0, (bx0 + 0.03 - co.x) / (bx0 - bx1)))
            co.y = by + (co.y - by) * (1.0 - 0.6 * t)
            co.z += z_at(t)
        return shape

    for z_at in (lambda t: bz - 0.0925, lambda t: bz + 0.2125 - 0.19 * t):
        fbox(b, F, ((bx0 + bx1) / 2 + 0.03, by, 0.0), (bx0 - bx1 + 0.06, 0.66, 0.035), M["planks"], shape=board(z_at))
    fcyl(b, F, (bx1 + 0.02, by, bz + 0.02), (fx + fw / 2 - 0.1, by, htop - 0.35), 0.045, 0.03, segs=8,
         side=M["forgediron"], cap=M["forgediron"])
    lx, ly = 1.85, by + 0.6
    pole(b, F, (lx, ly, F.ground(lx, ly) - 0.3), (lx, ly, 1.8), 0.06, mat="darkwood", rng=rng)
    pole(b, F, (lx, by - 0.22, 1.8), (lx, by + 1.35, 1.7), 0.035, mat="oldlog", rng=rng)
    pole(b, F, (lx, by - 0.15, 1.78), (lx, by - 0.08, bz + 0.2), 0.011, mat="rope", rng=rng, segs=5)
    pole(b, F, (lx, by + 1.3, 1.68), (lx, by + 1.3, 1.15), 0.011, mat="rope", rng=rng, segs=5)
    pole(b, F, (lx - 0.13, by + 1.3, 1.13), (lx + 0.13, by + 1.3, 1.13), 0.022, mat="darkwood", rng=rng, segs=6)
    # the quench trough on the forge's south side: planks bound with iron, black water in it
    tx, ty = fx - fw / 2 - 0.45, fy + 0.05
    gt = F.lowest(tx, ty, 0.3, 0.55)
    tz = F.highest(tx, ty, 0.3, 0.55) + 0.58
    for sx in (-1, 1):
        fbox(b, F, (tx + sx * 0.25, ty, (gt + tz) / 2), (0.05, 1.1, tz - gt), M["darkwood"])
        fbox(b, F, (tx, ty + sx * 0.53, (gt + tz) / 2), (0.45, 0.05, tz - gt), M["darkwood"])
    for zb in (gt + 0.15, tz - 0.1):
        for sx in (-1, 1):
            fbox(b, F, (tx + sx * 0.28, ty, zb), (0.012, 1.14, 0.045), M["forgediron"])
            fbox(b, F, (tx, ty + sx * 0.56, zb), (0.58, 0.012, 0.045), M["forgediron"])
    fbox(b, F, (tx, ty, tz - 0.07), (0.45, 1.02, 0.02), M["quench"])
    # the tools on a rack on the south wall: a board on the logs, and tongs, hammers and fullers on pegs in it
    wx = -hw + r + 0.04
    fbox(b, F, (wx + 0.03, -0.1, 1.55), (0.05, 1.7, 0.16), M["darkwood"], bevel=0.01)
    for k in range(7):
        ty_ = -0.85 + k * 0.25
        fcyl(b, F, (wx + 0.04, ty_, 1.52), (wx + 0.18, ty_, 1.54), 0.012, segs=5, side=M["darkwood"])
        kind = k % 3
        if kind == 0:         # tongs: two long reins and the jaws
            for d in (-0.012, 0.012):
                fcyl(b, F, (wx + 0.15, ty_ + d, 1.5), (wx + 0.13, ty_ + d * 3, 0.95), 0.008, segs=5, side=M["forgediron"])
            fcyl(b, F, (wx + 0.13, ty_, 1.53), (wx + 0.13, ty_, 1.45), 0.02, segs=6, side=M["forgediron"])
        elif kind == 1:       # a hammer hung by its head
            fcyl(b, F, (wx + 0.14, ty_, 1.48), (wx + 0.12, ty_, 1.12), 0.016, segs=6, side=M["oldlog"])
            fbox(b, F, (wx + 0.14, ty_, 1.5), (0.05, 0.13, 0.05), M["forgediron"], bevel=0.008)
        else:                 # a fuller
            fcyl(b, F, (wx + 0.14, ty_, 1.5), (wx + 0.13, ty_, 1.2), 0.011, segs=5, side=M["forgediron"])
            fbox(b, F, (wx + 0.13, ty_, 1.19), (0.04, 0.04, 0.06), M["forgediron"], bevel=0.006)
    # the wares on a shelf on the north wall: axe heads and hinges, and horseshoes on nails over it
    wx = hw - r - 0.04
    sy0, sy1 = -0.3, 1.2
    fbox(b, F, (wx - 0.12, (sy0 + sy1) / 2, 1.3), (0.26, sy1 - sy0, 0.04), M["planks"], bevel=0.008)
    for yb in (sy0 + 0.15, sy1 - 0.15):
        fbox(b, F, (wx - 0.05, yb, 1.19), (0.1, 0.04, 0.18), M["darkwood"])
    for k in range(4):
        yy = sy0 + 0.25 + k * 0.33

        def axe(co, yy=yy):
            if co.y > yy + 0.03:
                co.z = 1.36 + (co.z - 1.36) * 1.8

        fbox(b, F, (wx - 0.12, yy, 1.36), (0.07, 0.17, 0.08), M["forgediron"], bevel=0.008, shape=axe)
    for k in range(4):
        yy = sy0 + 0.2 + k * 0.36
        shoe = [F(wx - 0.02, yy + 0.065 * math.cos(a), 1.72 + 0.065 * math.sin(a))
                for a in (math.radians(-60 + 300 * i / 9) for i in range(10))]
        wire(b, shoe, 0.011, segs=5, mat=M["forgediron"])
    # the bin of charcoal in the back south corner, heaped over its low plank walls, lumps of it trodden about
    cx_, cy_ = -hw + r + 0.5, back + r + 0.45
    g = F.lowest(cx_, cy_, 0.4, 0.35)
    for sx in (-1, 1):
        fbox(b, F, (cx_ + sx * 0.4, cy_, g + 0.2), (0.04, 0.72, 0.42), M["planks"])
    fbox(b, F, (cx_, cy_ + 0.35, g + 0.2), (0.84, 0.04, 0.42), M["planks"])
    fblob(b, F, (cx_, cy_, g + 0.3), (0.42, 0.36, 0.28), M["charcoal"], subdiv=3, rough=0.35, seed=rng.randint(0, 999))
    for k in range(6):
        a = rng.uniform(0, 2 * math.pi)
        px, py = cx_ + 0.6 * math.cos(a) * rng.uniform(0.7, 1.1), cy_ + 0.5 * math.sin(a) * rng.uniform(0.7, 1.1)
        fblob(b, F, (px, py, F.ground(px, py) + 0.01), (0.04, 0.035, 0.03), M["charcoal"], subdiv=1, rough=0.4,
              seed=rng.randint(0, 999))
    # the floor: earth trodden hard and black, over the ground inside and a little way out of the open front,
    # where it dips under the snow
    step_ = 0.3
    xs = [-hw + r + i * step_ for i in range(int((2 * hw - 2 * r) / step_) + 1)]
    ys = [back + r + j * step_ for j in range(int((front + 0.75 - back - r) / step_) + 1)]
    fm = b.mi(M["smithyfloor"])
    grid = []
    for y in ys:
        row = []
        for x in xs:
            lift = 0.028 - 0.07 * min(1.0, max(0.0, (y - front) / 0.7)) ** 1.5
            p = F(x, y)
            row.append(b.bm.verts.new((p.x, p.y, terrain_ground(p.x, p.y) + lift)))
        grid.append(row)
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            f = b.bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            f.material_index = fm
            for loop in f.loops:
                loop[b.uv].uv = (loop.vert.co.x / 1.6, loop.vert.co.y / 1.6)
    # snow drifted against the walls outside, and lying along the eaves' drip lines
    for sx in (-1, 1):
        for k in range(3):
            y = back + 0.4 + (k + 0.5) * (front - back - 0.6) / 3
            drift(b, F, sx * (hw + 0.42), y, (0.34, 0.85, rng.uniform(0.24, 0.34)), rng)
            drift(b, F, sx * (hw + eave + 0.12), y + 0.4, (0.4, 0.9, rng.uniform(0.18, 0.26)), rng)
    for k in range(3):
        drift(b, F, -hw + 0.6 + k * (2 * hw - 1.2) / 2, back - 0.5, (0.95, 0.38, rng.uniform(0.25, 0.36)), rng)
    for sx in (-1, 1):
        drift(b, F, sx * (hw + 0.25), front + 0.35, (0.3, 0.35, 0.16), rng)
    smithy = feature_finish(b, "Smithy", ("Smithy", "Anvil"))
    # what stands loose in it: the anvil on its stump, a barrel of iron bars, a cart wheel's tyre on the wall
    gear = Builder()
    rel = F.local(Vector((*SPOT["Anvil"]["pos"], z0)))
    ax, ay = rel.x, rel.y
    g = F.lowest(ax, ay, 0.28)
    st = g + 0.52
    gear.cylinder(F(ax, ay, g - 0.12), F(ax, ay, st), 0.3, 0.27, segs=12, side=M["bark"], cap=M["woodend"], tile=0.7,
                  jitter=0.06, seed=91)
    # the anvil: a waisted body on spread feet, its face long across the shed, the horn to the south, the heel to
    # the north
    for c, size in (((0, 0, 0.03), (0.42, 0.24, 0.06)), ((0, 0, 0.12), (0.24, 0.13, 0.13)), ((0, 0, 0.23), (0.44, 0.15, 0.1))):
        fbox(gear, F, (ax + c[0], ay + c[1], st + c[2]), size, M["forgediron"], tile=0.4, bevel=0.012)
    fcyl(gear, F, (ax - 0.21, ay, st + 0.25), (ax - 0.44, ay, st + 0.27), 0.06, 0.008, segs=10, side=M["forgediron"],
         cap=M["forgediron"])
    fbox(gear, F, (ax + 0.25, ay, st + 0.22), (0.08, 0.12, 0.07), M["forgediron"], tile=0.4, bevel=0.01)
    # a hammer and tongs lying on the anvil's face
    fcyl(gear, F, (ax + 0.05, ay + 0.02, st + 0.295), (ax + 0.14, ay + 0.33, st + 0.3), 0.014, segs=6, side=M["oldlog"])
    fbox(gear, F, (ax + 0.04, ay - 0.01, st + 0.302), (0.12, 0.045, 0.045), M["forgediron"], tilt=(0, 0, 0.3), tile=0.4,
         bevel=0.006)
    for d in (-0.01, 0.01):
        fcyl(gear, F, (ax - 0.12, ay + d, st + 0.288), (ax - 0.05, ay + 0.28 + d * 4, st + 0.29), 0.007, segs=5,
             side=M["forgediron"])
    bx_, by_ = hw - 0.6, front - 0.6
    g = F.lowest(bx_, by_, 0.26)
    barrel(gear, F, bx_, by_, g, 0.24, 0.62, rng)
    for k in range(5):
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0.02, 0.12)
        lean = Vector((rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), 0))
        gear.cylinder(F(bx_ + d * math.cos(a), by_ + d * math.sin(a), g + 0.08),
                      F(bx_ + d * math.cos(a), by_ + d * math.sin(a), g + rng.uniform(1.0, 1.3)) + lean, 0.012, segs=4,
                      side=M["forgediron"], cap=M["forgediron"])
    wx, ty_ = hw - r - 0.08, front - 1.45
    g = F.lowest(wx - 0.1, ty_, 0.1, 0.4)
    rim = [F(wx - 0.08 - 0.05 * (1 + math.sin(a)), ty_ + 0.42 * math.cos(a), g + 0.43 + 0.42 * math.sin(a))
           for a in (2 * math.pi * i / 18 for i in range(19))]
    wire(gear, rim, 0.02, segs=5, mat=M["forgediron"])
    feature_finish(gear, "SmithyGear", ("Smithy", "Anvil"))
    # the forge's lamp, in the flames over the coals: the one lamp of the features that casts shadows in Unity
    fire_lamp("ForgeFire", fire_at, 5000.0, 12.0, shadows=True)
    # colliders: the three walls, the roof, the forge and its chimney, the trough and the bellows, the anvil
    L = front - back + 0.5
    for sx in (-1, 1):
        side = "N" if sx > 0 else "S"
        feature_box("Smithy_Wall_" + side, F, (sx * hw, (back + front) / 2, (top - 0.6) / 2), (0.36, L, top + 0.6))
        feature_box("Smithy_Roof_" + side, F, (sx * (hw + eave) / 2, (ye0 + ye1) / 2, (ez + zr) / 2 + 0.05),
                    ((hw + eave) / math.cos(pitch), ye1 - ye0, 0.3), tilt=(0.0, sx * pitch))
    feature_box("Smithy_Wall_Back", F, (0, back, (ridge - 0.6) / 2), (2 * hw + 0.6, 0.36, ridge + 0.6))
    feature_box("Smithy_Forge", F, (fx, fy, (htop - 0.6) / 2), (fw, fd, htop + 0.6))
    feature_box("Smithy_Chimney", F, (fx, cy, (htop + zt) / 2), (cw, cd, zt - htop))
    feature_box("Smithy_Trough", F, (tx, ty, (tz - 0.6) / 2), (0.6, 1.15, tz + 0.6))
    feature_box("Smithy_Bellows", F, ((bx0 + bx1) / 2, by, (bz + 0.25 - 0.6) / 2), (bx0 - bx1 + 0.1, 0.7, bz + 0.85))
    feature_box("Smithy_Anvil", F, (ax, ay, (st + 0.3 - 0.6) / 2), (0.6, 0.6, st + 0.9))
    return smithy, smoke


# ---- the market stalls
STALLS = (("Stall_1", "furs", "planks", 9401), ("Stall_2", "fish", "hide", 9411), ("Stall_3", "cooper", "planks", 9421))


def build_stall(name, kind, roof, seed):
    """A market stall on the green's edge (zone.json Stall_n), open to the green: four squared posts, a roof of one
    slope down to the back (boards, or hide laced to the frame) under a thick layer of snow, a counter of planks
    along the front on a boarded front, a windbreak of boards on one side and a rail at the back. Its goods are part
    of it: furs on the furrier's (kind "furs"), stockfish hung from poles and salted fish in barrels on the
    fishmonger's, whose lantern is the stalls' one lamp ("fish"), barrels, coils of rope, baskets and sacks on the
    cooper's ("cooper")."""
    F = spot_frame(name)
    rng = random.Random(seed)
    b = Builder()
    xs = (-1.08, 1.08)
    yf, yb = 0.72, -0.78
    hf, hb = 2.3, 1.95                   # the beams' tops at the front and the back, over z0
    k_ = (hf - hb) / (yf - yb)

    def under(y):
        """The height of the rafters' feet (the beams' tops) along the stall."""
        return hb + (y - yb) * k_

    for x in xs:
        for y in (yf, yb):
            g = F.ground(x, y)
            h = under(y) - 0.14
            worn(fbox(b, F, (x, y, (g - 0.35 + h) / 2), (0.12, 0.12, h - g + 0.35), M["darkwood"], bevel=0.01,
                      upright=True, tile=0.9), rng, 0.005)
    # beams: across the front and the back on the posts, and along the sides on them
    for y in (yf, yb):
        fbox(b, F, (0, y, under(y) - 0.07), (2 * 1.08 + 0.4, 0.13, 0.14), M["darkwood"], bevel=0.01)
    for x in xs:
        fbox(b, F, (x, (yf + yb) / 2, under((yf + yb) / 2) - 0.07), (0.1, yf - yb + 0.5, 0.12), M["darkwood"],
             tilt=(math.atan(k_), 0, 0))
    # the roof
    th, snow = 0.05, 0.21
    ye_b, ye_f = yb - 0.4, yf + 0.42
    z_b, z_f = under(ye_b) + 0.12 + th, under(ye_f) + 0.12 + th
    roof_slope(b, F, (-1.34, ye_b, z_b), (1.34, ye_b, z_b), (-1.34, ye_f, z_f), rng, under=("planks" if roof == "planks"
                   else "hide"), th=th, snow=snow, lumps=2, boards=roof == "planks", rafters=4, rafter=(0.09, 0.12),
                   crest=True, eave_over=0.08)
    if roof == "hide":
        # the hide laced to the front and back beams with rope
        for y in (yf, yb):
            for k in range(9):
                x = -1.2 + k * 0.3
                fcyl(b, F, (x, y + 0.03, under(y) - 0.02), (x + 0.05, y + 0.02, under(y) + 0.12), 0.008, segs=4,
                     side=M["rope"])
    # the counter: planks on the front beam's posts and two trestles, the front boarded below it down to the snow
    zc = F.highest(0.0, yf + 0.05, 1.1, 0.25) + 0.95
    worn(fbox(b, F, (0, yf + 0.05, zc - 0.025), (2.36, 0.52, 0.05), M["planks"], bevel=0.008), rng, 0.004)
    fbox(b, F, (0, yf + 0.27, zc - 0.11), (2.24, 0.06, 0.1), M["darkwood"])
    for x in (-0.6, 0.6):
        g = F.ground(x, yf - 0.12)
        fbox(b, F, (x, yf - 0.12, (g - 0.1 + zc - 0.05) / 2), (0.08, 0.08, zc - 0.05 - g + 0.1), M["darkwood"])
    for i in range(9):
        x = -1.12 + (i + 0.5) * 2.24 / 9
        g = F.ground(x, yf + 0.3) - 0.06
        fbox(b, F, (x, yf + 0.3 + rng.uniform(-0.006, 0.006), (g + zc - 0.06) / 2), (2.24 / 9 - 0.01, 0.035, zc - 0.06 - g),
             M["planks"], upright=True, tile=0.9)
    # the windbreak: boards between the posts of the left side, and the rail across the back
    side_x = xs[0] - 0.08
    for k in range(5):
        z = 0.12 + k * 0.25
        g = F.ground(side_x, (yf + yb) / 2)
        if z - 0.12 < g - 0.1:
            continue
        fbox(b, F, (side_x, (yf + yb) / 2, z), (0.035, yf - yb + 0.06, 0.235), M["planks"], tile=0.9)
    rail_z = 1.62
    pole(b, F, (xs[0] - 0.05, yb + 0.08, rail_z), (xs[1] + 0.05, yb + 0.08, rail_z), 0.035, mat="oldlog", rng=rng)
    # snow banked against the back and the windbreak, and along the roof's drip line behind
    for k in range(3):
        drift(b, F, -0.8 + k * 0.8, ye_b - 0.15, (0.55, 0.32, rng.uniform(0.16, 0.24)), rng)
    drift(b, F, side_x - 0.3, (yf + yb) / 2, (0.25, 0.8, 0.22), rng)
    # the goods
    if kind == "furs":
        for x, w, h, mat in ((-0.62, 0.42, 0.72, M["peltred"]), (0.02, 0.48, 0.8, M["fur"]), (0.64, 0.42, 0.7, M["peltred"])):
            pelt(b, F, (x, yb + 0.12, rail_z - 0.02), w, h, mat, rng)
        z = zc
        for k in range(3):          # a stack of folded furs
            fblob(b, F, (-0.55, yf, z + 0.03), (0.3 - 0.02 * k, 0.2, 0.035), [M["fur"], M["peltdark"], M["peltred"]][k],
                  subdiv=2, rough=0.12, seed=rng.randint(0, 999), turn=rng.uniform(-0.15, 0.15))
            z += 0.055
        fcyl(b, F, (0.05, yf - 0.05, zc + 0.09), (0.55, yf - 0.02, zc + 0.09), 0.09, segs=10, side=M["peltdark"],
             cap=M["peltdark"])

        def over_edge(co, e=-0.06, rb=0.05):
            # laid on the counter, rolled over its front edge (e, from the pelt's middle) and hanging down the boards
            d = co.y - e
            if d > 0.0:
                a = min(math.pi / 2, d / rb)
                t = co.z
                co.y = e + (rb + t) * math.sin(a)
                co.z = -rb + (rb + t) * math.cos(a) - max(0.0, d - rb * math.pi / 2)

        fblob(b, F, (0.78, yf + 0.37, zc + 0.024), (0.2, 0.55, 0.022), M["peltred"], subdiv=2, rough=0.1,
              seed=rng.randint(0, 999), flat=False, shape=over_edge)
        # a bear's skin over the windbreak's top board, outside
        pelt(b, F, (side_x - 0.04, (yf + yb) / 2, 1.3), 0.8, 1.0, M["peltdark"], rng, turn=math.pi / 2, tail=0.08)
    elif kind == "fish":
        for y in (-0.05, -0.45):        # two poles across on the side beams, stockfish hung over them in pairs
            pz = under(y) + 0.01
            pole(b, F, (xs[0] - 0.05, y, pz), (xs[1] + 0.05, y, pz), 0.03, mat="oldlog", rng=rng)
            for k in range(7):
                x = -0.85 + k * 0.28 + rng.uniform(-0.03, 0.03)
                for s in (-1, 1):
                    stockfish(b, F, (x, y + s * 0.035, pz - 0.02), rng)
        for x in (-0.45, 0.3):
            basket(b, F, (x, yf + 0.02, zc), 0.17, 0.2, rng, M["fish"])
        for k in range(3):
            fblob(b, F, (0.75 + k * 0.08, yf + 0.08, zc + 0.012), (0.05, 0.16, 0.012), M["fish"], subdiv=1, rough=0.1,
                  seed=rng.randint(0, 999), turn=rng.uniform(-0.3, 0.3))
        for x, y in ((1.55, 0.35), (1.5, -0.25)):
            g = F.lowest(x, y, 0.25)
            barrel(b, F, x, y, g, 0.25, 0.7, rng, snow=True)
        lamp_at = F(-0.6, yf + 0.06, hf - 0.62)
        ring = lantern_head(b, lamp_at, F.turn, seed)
        b.cylinder(ring, F(-0.6, yf + 0.06, hf - 0.14), 0.01, segs=5, side=M["iron"])
        village_lamp("StallLamp", lamp_at, 450.0, HOUSE_LAMP_COLOR, 5.0)
    else:
        for x in (-0.5, 0.25):
            rope_coil(b, F, (x, yf + 0.02, zc), 0.15, 3.2, 0.02, rng)
        g = F.ground(-1.15, yf + 0.75)
        rope_coil(b, F, (-1.15, yf + 0.75, g - 0.01), 0.2, 2.5, 0.022, rng)
        fblob(b, F, (-1.15, yf + 0.75, g + 0.1), (0.2, 0.2, 0.035), M["snowcap"], subdiv=2, rough=0.35,
              seed=rng.randint(0, 999))
        fbox(b, F, (0.75, yf + 0.03, zc + 0.12), (0.28, 0.24, 0.24), M["planks"])
        for k, (x, y) in enumerate(((-1.6, 0.45), (-1.62, -0.15), (-2.1, 0.12))):
            g = F.lowest(x, y, 0.25)
            barrel(b, F, x, y, g, 0.24 + 0.02 * (k == 1), 0.66 + 0.06 * (k == 0), rng, snow=True)
        for k in range(3):
            x = 0.4 + k * 0.42
            g = F.lowest(x, yf + 0.68, 0.2)
            basket(b, F, (x, yf + 0.68, g - 0.01), 0.19, 0.24, rng, [M["wool"], M["fish"], M["bark"]][k], snow=True)
        for x in (-0.75, -0.35):
            g = F.ground(x, yf + 0.55)
            sack(b, F, (x, yf + 0.55, g - 0.02), rng, size=rng.uniform(0.9, 1.05), lean=0.12)
    ob = feature_finish(b, name, (name, "Green"))
    # what one would walk into: the counter and its posts, and the back of the stall
    feature_box(name + "_Counter", F, (0, yf + 0.05, (zc - 0.6) / 2), (2.4, 0.6, zc + 0.6))
    feature_box(name + "_Back", F, (0, yb, 0.5), (2.3, 0.2, 2.2))
    return ob


# ---- the watch tower
def build_watch_tower():
    """The watch tower over the ford (zone.json WatchTower): four corner posts of barked logs, splayed a little and
    braced on every side, carry a deck of planks five metres up behind a parapet of boards; four posts on it carry a
    small roof heavy with snow, and under its ridge hangs a lantern (the tower's lamp, whose light stays on the deck).
    The ladder leans against its west side, its foot on the landing's path (P3). Slim and no wider than the
    hero shot's edge allows: its north-west corner stays just out of that picture."""
    F = spot_frame("WatchTower")
    rng = random.Random(9301)
    b = Builder()
    hd = 5.0                    # the deck's top over z0
    foot, head = 1.14, 1.02     # the posts' half spread at their feet and under the deck
    pt = hd - 0.35              # the posts' tops, under the beams

    def at(sx, sy, z):
        t = z / pt
        h = foot + (head - foot) * t
        return (sx * h, sy * h, z)

    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    for sx, sy in corners:
        g = F.ground(sx * foot, sy * foot)
        pole(b, F, at(sx, sy, g - 0.45), at(sx, sy, pt), 0.15, 0.13, mat="bark", rng=rng, segs=10)
        # snow drifted against the post's foot, but for the corner at the hero shot's right edge, where it would show
        c = F(sx * (foot + 0.15), sy * (foot + 0.15), g + 0.2)
        if min(to_frame(c + Vector((0.5 * math.cos(a), 0.5 * math.sin(a), 0.0)))[0]
               for a in (k * math.pi / 4 for k in range(8))) > 1.0:
            drift(b, F, sx * (foot + 0.15), sy * (foot + 0.15), (0.35, 0.35, 0.22), rng)
    # girts round all four sides and an X of braces in each panel under them
    levels = (0.35, 2.15, 3.85)
    for i in range(4):
        (ax_, ay_), (bx_, by_) = corners[i], corners[(i + 1) % 4]
        for z in levels[1:]:
            p, q = Vector(at(ax_, ay_, z)), Vector(at(bx_, by_, z))
            d = (q - p).normalized()
            p0, p1 = p - d * 0.22, q + d * 0.22
            pole(b, F, p0, p1, 0.075, mat="oldlog", rng=rng)
            snow_on_log(b, F(*p0), F(*p1), 0.075, rng.randint(0, 999), subdiv=2)
        for z0_, z1_ in zip(levels[:-1], levels[1:]):
            lo = max(z0_, F.ground(ax_ * foot, ay_ * foot) + 0.3, F.ground(bx_ * foot, by_ * foot) + 0.3)
            pole(b, F, at(ax_, ay_, lo), at(bx_, by_, z1_ - 0.08), 0.055, mat="oldlog", rng=rng)
            pole(b, F, at(bx_, by_, lo), at(ax_, ay_, z1_ - 0.08), 0.055, mat="oldlog", rng=rng)
    # the deck: beams on the posts, joists on the beams, planks on the joists
    for sx in (-1, 1):
        fbox(b, F, (sx * head, 0, pt + 0.09), (0.18, 2.75, 0.18), M["darkwood"], bevel=0.015)
    for k in range(5):
        fbox(b, F, (0, -1.15 + k * 0.575, pt + 0.24), (2.7, 0.11, 0.12), M["darkwood"])
    for k in range(10):
        x = -1.3 + (k + 0.5) * 0.26
        worn(fbox(b, F, (x, rng.uniform(-0.02, 0.02), hd - 0.025), (0.25, 2.66, 0.05), M["planks"]), rng, 0.004)
    # the posts of the roof and the parapet's frame: at the corners, and halfway along each side
    roof_post = 1.18
    eave_h = hd + 2.05
    for sx, sy in corners:
        pole(b, F, (sx * roof_post, sy * roof_post, pt + 0.18), (sx * roof_post, sy * roof_post, eave_h + 0.1), 0.085,
             mat="bark", rng=rng)
    for x, y in ((0, 1.24), (0, -1.24), (1.24, 0), (-1.24, 0)):
        fbox(b, F, (x, y, hd + 0.5), (0.09, 0.09, 1.05), M["darkwood"], bevel=0.01)
    ladder_x = -0.5
    for sx, sy, along in ((0, 1, "x"), (0, -1, "x"), (1, 0, "y"), (-1, 0, "y")):
        for z in (hd + 0.5, hd + 1.0):
            if along == "x":
                spans = ((-1.27, ladder_x - 0.36), (ladder_x + 0.36, 1.27)) if sy > 0 else ((-1.27, 1.27),)
                for a, c in spans:
                    fbox(b, F, ((a + c) / 2, sy * 1.24, z), (c - a, 0.07, 0.09), M["darkwood"])
            else:
                fbox(b, F, (sx * 1.24, 0, z), (0.07, 2.54, 0.09), M["darkwood"])
        if sy < 0 or sx != 0:
            # the parapet: upright boards outside the rails on the north, south and east
            n = 10
            for k in range(n):
                t = -1.26 + (k + 0.5) * 2.52 / n
                c = (t, sy * 1.3, hd + 0.38) if along == "x" else (sx * 1.3, t, hd + 0.38)
                size = (2.52 / n - 0.012, 0.035, 1.05) if along == "x" else (0.035, 2.52 / n - 0.012, 1.05)
                fbox(b, F, c, size, M["planks"], upright=True, tile=0.9)
            c = (0, sy * 1.3, hd + 0.92) if along == "x" else (sx * 1.3, 0, hd + 0.92)
            fblob(b, F, c, (1.2, 0.05, 0.035) if along == "x" else (0.05, 1.2, 0.035), M["snowcap"], subdiv=2, rough=0.3,
                  seed=rng.randint(0, 999))
    # the roof: plates on the posts, a ridge beam on a king post at each gable, and two slopes of boards and snow
    for sy in (-1, 1):
        fbox(b, F, (0, sy * roof_post, eave_h + 0.12), (2.7, 0.14, 0.12), M["darkwood"])
    pitch = math.radians(38)
    over = 1.36
    ridge_h = eave_h + over * math.tan(pitch)
    for sx in (-1, 1):
        fbox(b, F, (sx * roof_post, 0, (eave_h + 0.18 + ridge_h - 0.2) / 2), (0.12, 0.12, ridge_h - 0.38 - eave_h),
             M["darkwood"])
        fbox(b, F, (sx * roof_post, 0, eave_h + 0.24), (0.12, 2.5, 0.12), M["darkwood"])
    fbox(b, F, (0, 0, ridge_h - 0.12), (2.8, 0.14, 0.14), M["darkwood"])
    for sy in (-1, 1):
        roof_slope(b, F, (-over, sy * over, eave_h + 0.1), (over, sy * over, eave_h + 0.1), (-over, 0.0, ridge_h + 0.1),
                   rng, th=0.05, snow=0.15, lumps=1, rafters=4, rafter=(0.08, 0.1), eave_over=0.04)

    def hug(co):
        co.z -= 0.85 * math.tan(pitch) * abs(co.y)

    fblob(b, F, (0, 0, ridge_h + 0.27), (over + 0.03, 0.18, 0.09), M["roof"], subdiv=3, rough=0.3, seed=rng.randint(0, 99),
          flat=False, nscale=3.0, shape=hug)
    # the lantern, hung from the ridge beam on a rod
    lamp_at = F(0.0, 0.0, hd + 1.75)
    ring = lantern_head(b, lamp_at, F.turn, 9311)
    b.cylinder(ring, F(0.0, 0.0, ridge_h - 0.17), 0.01, segs=5, side=M["iron"])
    village_lamp("TowerLamp", lamp_at, 500.0, POST_LAMP_COLOR, 4.5)
    # a little snow blown in on the deck, in its corners
    for sx, sy in corners:
        fblob(b, F, (sx * 0.95, sy * 0.95, hd - 0.01), (0.22, 0.2, 0.04), M["snowcap"], subdiv=2, rough=0.35,
              seed=rng.randint(0, 999))
    # the ladder: two rails of split poles and rungs, from the path up past the deck's edge
    top_y, foot_y = 1.33, 2.42
    gl = F.lowest(ladder_x, foot_y, 0.3, 0.1)
    for s in (-1, 1):
        pole(b, F, (ladder_x + s * 0.24, foot_y, gl - 0.15), (ladder_x + s * 0.24, top_y, hd + 1.0), 0.045,
             mat="oldlog", rng=rng)
    z = gl + 0.3
    while z < hd + 0.05:
        t = (z - gl + 0.15) / (hd + 1.15 - gl)
        y = foot_y + (top_y - foot_y) * t
        pole(b, F, (ladder_x - 0.27, y, z), (ladder_x + 0.27, y, z), 0.028, mat="oldlog", rng=rng, segs=6)
        z += 0.3
    ob = feature_finish(b, "WatchTower", ("WatchTower",))
    for k, (sx, sy) in enumerate(corners):
        c = at(sx, sy, pt / 2)
        feature_box("Tower_Post_%d" % k, F, (c[0], c[1], pt / 2 - 0.3), (0.4, 0.4, pt + 0.6))
    for i in range(4):
        (ax_, ay_), (bx_, by_) = corners[i], corners[(i + 1) % 4]
        p, q = Vector(at(ax_, ay_, 2.0)), Vector(at(bx_, by_, 2.0))
        mid = (p + q) / 2
        feature_box("Tower_Side_%d" % i, F, (mid.x, mid.y, 1.6), (abs(q.x - p.x) + 0.2, abs(q.y - p.y) + 0.2, 4.4))
    feature_box("Tower_Ladder", F, (ladder_x, (top_y + foot_y) / 2, (gl + hd) / 2), (0.65, 0.2, hd - gl + 0.6),
                tilt=(math.atan2(foot_y - top_y, hd - gl), 0.0))
    return ob


# ---- the braziers and the outer post
def build_brazier(name, x, y, seed, spots, wood=True):
    """A brazier standing on the snow at (x, y): an iron basket of bent straps on three splayed legs, an iron bowl of
    coals in it and the fire burning over them (FeatureFire), the snow round it melted back to wet earth, and a few
    split logs to feed it lying by it. Returns its object and its lamp's place."""
    g = terrain_ground(x, y)
    rng = random.Random(seed)
    F = Frame(x, y, rng.uniform(0.0, 360.0), g)
    b = Builder()
    ground_patch(b, F, 0.0, 0.0, 0.85, M["earth"], seed, lift=0.008)
    zb, zr, rb, rr = 0.6, 0.94, 0.17, 0.36
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.3
        fx_, fy_ = 0.44 * math.cos(a), 0.44 * math.sin(a)
        wire(b, [F(fx_, fy_, F.ground(fx_, fy_) - 0.04), F(0.33 * math.cos(a), 0.33 * math.sin(a), 0.3),
                 F(rb * math.cos(a), rb * math.sin(a), zb)], 0.022, mat=M["forgediron"])
        fbox(b, F, (fx_ * 1.03, fy_ * 1.03, F.ground(fx_, fy_) + 0.005), (0.09, 0.09, 0.02), M["forgediron"],
             tilt=(0, 0, a))
    for z, rad, th in ((zb, rb, 0.02), (zb + 0.17, 0.3, 0.016), (zr, rr, 0.022)):
        wire(b, ring_points(F, (0, 0), rad, z, 16), th, segs=5, mat=M["forgediron"])
    for k in range(10):
        a = 2 * math.pi * (k + 0.5) / 10
        pts = [F(r_ * math.cos(a), r_ * math.sin(a), z) for r_, z in ((rb, zb), (0.3, zb + 0.17), (rr, zr),
                                                                     (rr + 0.05, zr + 0.07))]
        wire(b, pts, 0.013, segs=5, mat=M["forgediron"])
    fcyl(b, F, (0, 0, zb - 0.01), (0, 0, zb + 0.2), rb + 0.005, 0.31, segs=14, side=M["forgediron"], cap=M["forgediron"])
    fblob(b, F, (0, 0, zb + 0.19), (0.3, 0.3, 0.09), M["charcoal"], subdiv=2, rough=0.35, seed=rng.randint(0, 999))
    if wood:
        a = rng.uniform(0, 2 * math.pi)
        c = Vector((0.85 * math.cos(a), 0.85 * math.sin(a), 0.0))
        d = Vector((-math.sin(a), math.cos(a), 0.0))
        along = Vector((math.cos(a), math.sin(a), 0.0)) * 0.24
        gz = max(F.ground(*(c + d * s + along * t).xy) for s in (-0.15, 0.15) for t in (-1, 1))
        for off, lift in ((-0.075, 0.0), (0.075, 0.0), (0.0, 0.115)):
            p = c + d * off
            r_ = rng.uniform(0.064, 0.072)
            z = gz + r_ + lift - 0.02
            fcyl(b, F, tuple(p - along + Vector((0, 0, z))), tuple(p + along + Vector((0, 0, z))), r_, segs=8,
                 side=M["firewood"], cap=M["woodend"], seed=rng.randint(0, 99), jitter=0.06)
    lamp = build_fire(F(0, 0, zb + 0.24), 0.22, seed + 1)
    ob = feature_finish(b, name, spots)
    feature_box(name + "_Box", F, (0, 0, 0.3), (0.95, 0.95, 1.4))
    return ob, lamp


def build_outer_post():
    """The outer post at the forest mouth (zone.json OuterPost): its brazier on the road's shoulder, and behind it,
    beside the road, the guards' lean-to: two posts in front and two behind under a roof of boards and snow that
    falls to the back, walls of split logs on three sides, and a bench in it; a spear stands against it."""
    sx_, sy_ = SPOT["OuterPost"]["pos"]
    # the road beside it, and the side of the road the post stands on
    best = None
    pts = [tuple(p) for p in ZONE["road"]]
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        dx, dy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((sx_ - ax) * dx + (sy_ - ay) * dy) / (dx * dx + dy * dy)))
        q = Vector((ax + dx * t, ay + dy * t))
        if best is None or (q - Vector((sx_, sy_))).length < best[0]:
            best = ((q - Vector((sx_, sy_))).length, q, Vector((dx, dy)).normalized())
    _, q, along = best
    out = Vector((sx_, sy_)) - q
    side = Vector((-along.y, along.x)) if out.dot(Vector((-along.y, along.x))) >= 0 else Vector((along.y, -along.x))
    brazier_at = q + side * (ROAD_WIDTH / 2 + 0.5)
    brazier, lamp = build_brazier("Brazier_Outer", brazier_at.x, brazier_at.y, 9701, ("OuterPost",))
    fire_lamp("BrazierFire_Outer", lamp, 700.0, 7.0)
    ROAD_PATCHES.append(((round(brazier_at.x, 2), round(brazier_at.y, 2)), 2.3))
    ROAD_EARTH.append(((brazier_at.x - side.x * 0.4, brazier_at.y - side.y * 0.4), 1.2, 3))
    # the lean-to: set back from the brazier, its open front to the road
    c = brazier_at + side * 2.4 + along * 0.6
    facing = math.degrees(math.atan2(-side.x, -side.y)) % 360.0
    F = Frame(c.x, c.y, facing, terrain_ground(c.x, c.y))
    rng = random.Random(9711)
    b = Builder()
    hw, yf, yb = 1.15, 0.65, -0.65
    hf, hbk = 2.05, 1.5

    def under(y):
        return hbk + (y - yb) * (hf - hbk) / (yf - yb)

    for x in (-hw, hw):
        for y in (yf, yb):
            g = F.ground(x, y)
            pole(b, F, (x, y, g - 0.35), (x, y, under(y) - 0.05), 0.075, mat="bark", rng=rng)
        pole(b, F, (x, yb - 0.15, under(yb - 0.15) + 0.02), (x, yf + 0.15, under(yf + 0.15) + 0.02), 0.06, mat="oldlog",
             rng=rng)
    for y in (yf, yb):
        pole(b, F, (-hw - 0.2, y, under(y) - 0.02), (hw + 0.2, y, under(y) - 0.02), 0.065, mat="oldlog", rng=rng)
    # the walls: split logs laid one on another, the back from the snow to the roof, the sides to half its height
    k = 0
    z = F.highest(0.0, yb, hw, 0.05) + 0.07
    while z < under(yb) - 0.1:
        wall_log(b, F, (-hw - 0.12, yb - 0.02, z), (hw + 0.12, yb - 0.02, z), 0.075, rng)
        z += 0.14
        k += 1
    for x in (-hw, hw):
        z = F.highest(x, 0.0, 0.05, yf) + 0.07
        while z < 1.0:
            wall_log(b, F, (x + 0.02 * (1 if x > 0 else -1), yb - 0.1, z), (x + 0.02 * (1 if x > 0 else -1), yf + 0.05, z),
                     0.07, rng)
            z += 0.14
    th, snow = 0.05, 0.19
    roof_slope(b, F, (-hw - 0.3, yb - 0.35, under(yb - 0.35) + 0.05 + th), (hw + 0.3, yb - 0.35, under(yb - 0.35) + 0.05 + th),
               (-hw - 0.3, yf + 0.35, under(yf + 0.35) + 0.05 + th), rng, th=th, snow=snow, lumps=1, crest=True)
    # the bench, on two stumps
    for x in (-0.65, 0.65):
        g = F.ground(x, yb + 0.35)
        pole(b, F, (x, yb + 0.35, g - 0.1), (x, yb + 0.35, g + 0.4), 0.13, mat="bark", rng=rng, segs=10)
    gb = max(F.ground(x, yb + 0.35) for x in (-0.65, 0.65))
    fbox(b, F, (0, yb + 0.35, gb + 0.42), (1.7, 0.32, 0.05), M["planks"], bevel=0.008)
    # a spear leaning on the front post, and snow banked round the walls
    g = F.ground(hw + 0.18, yf + 0.1)
    fcyl(b, F, (hw + 0.2, yf + 0.12, g - 0.05), (hw + 0.05, yf + 0.02, g + 2.05), 0.018, segs=6, side=M["oldlog"])
    fcyl(b, F, (hw + 0.05, yf + 0.02, g + 2.05), (hw + 0.035, yf + 0.012, g + 2.3), 0.025, 0.002, segs=6,
         side=M["forgediron"], cap=M["forgediron"])
    for x in (-hw - 0.35, hw + 0.35):
        drift(b, F, x, 0.0, (0.3, 0.75, 0.25), rng)
    for k in range(2):
        drift(b, F, -0.6 + k * 1.2, yb - 0.55, (0.6, 0.35, 0.22), rng)
    shelter = feature_finish(b, "OuterShelter", ("OuterPost",))
    feature_box("Shelter_Back", F, (0, yb - 0.02, 0.5), (2 * hw + 0.4, 0.25, 2.2))
    for x in (-hw, hw):
        feature_box("Shelter_Side_%s" % ("E" if x > 0 else "W"), F, (x, 0, 0.4), (0.25, yf - yb + 0.3, 2.0))
    feature_box("Shelter_Roof", F, (0, 0, (under(yb) + under(yf)) / 2 + 0.12), (2 * hw + 0.6, yf - yb + 0.7, 0.25),
                tilt=(math.atan((hf - hbk) / (yf - yb)), 0.0))
    return brazier, shelter


# ---- the well on the green
# The well stands off the green's middle, where the lanes from the forecourt (P4) and to the smithy (P6) meet and the
# routes cross: in the quarter between those two lanes, toward the stalls. There it is clear of the lanes, and not
# behind the spawn (zone.json spawn, on the green's west edge facing west), where it would stand between the
# player and the follow camera. Bearing (degrees from north) and distance from the green's middle; the way the well
# faces, its crank toward the spawn and the lane from the landing, its bucket toward the forecourt.
WELL_AT = (57.0, 2.8)
WELL_FACING = 135.0


def build_well():
    """The well on the green (WELL_AT): a round curb of squared stones with a rim of flat ones, its shaft dark
    below; two posts carry a windlass of a barked log with an iron crank, the rope wound on it and down to a bucket
    standing on the rim, and a small roof of boards under snow."""
    cx, cy = SPOT["Green"]["pos"]
    x = cx + WELL_AT[1] * math.sin(math.radians(WELL_AT[0]))
    y = cy + WELL_AT[1] * math.cos(math.radians(WELL_AT[0]))
    rng = random.Random(9501)
    g = max(terrain_ground(x + 0.85 * math.cos(a), y + 0.85 * math.sin(a)) for a in (2 * math.pi * k / 8 for k in range(8)))
    F = Frame(x, y, WELL_FACING, g)
    b = Builder()
    R0, R1, Rm = 0.5, 0.82, 0.66
    hc = 0.72

    def bend(co):
        a = co.x / Rm
        rr = co.y
        co.x, co.y = rr * math.cos(a), rr * math.sin(a)

    courses = 3
    ch = (hc + 0.12) / courses
    for k in range(courses):
        z0_ = -0.12 + k * ch
        n = 9
        start = rng.uniform(0, 2 * math.pi * Rm)
        for i in range(n):
            s0 = start + i * 2 * math.pi * Rm / n
            L = 2 * math.pi * Rm / n
            vs = fbox(b, F, (s0 + L / 2, (R0 + R1) / 2, z0_ + ch / 2), (L - 0.025, R1 - R0, ch - 0.012), M["wallstone"],
                      tile=0.8, bevel=0.022, shape=bend, bevel_segs=1)
            worn(vs, rng, 0.008)
    for i in range(8):
        L = 2 * math.pi * Rm / 8
        vs = fbox(b, F, (i * L + L / 2, (R0 - 0.04 + R1 + 0.06) / 2, hc + 0.04), (L - 0.02, R1 - R0 + 0.1, 0.08),
                  M["stone"], tile=0.8, bevel=0.02, shape=bend, bevel_segs=1)
        worn(vs, rng, 0.006)
    shaft = fcyl(b, F, (0, 0, -1.3), (0, 0, hc - 0.05), R0 - 0.005, segs=18, side=M["wallstone"], tile=0.8)
    bmesh.ops.reverse_faces(b.bm, faces=list({f for ring in shaft for v in ring for f in v.link_faces}))
    fcyl(b, F, (0, 0, -1.22), (0, 0, -1.2), R0, segs=18, side=M["quench"], cap=M["quench"])
    # snow on the rim, in a few lumps
    for k in range(5):
        a = rng.uniform(0, 2 * math.pi)
        fblob(b, F, (0.66 * math.cos(a), 0.66 * math.sin(a), hc + 0.075), (0.18, 0.12, 0.04), M["snowcap"], subdiv=2,
              rough=0.3, seed=rng.randint(0, 999), turn=a + math.pi / 2)
    # the posts and the windlass
    post_x = 0.98
    ridge = 2.45
    for sx in (-1, 1):
        gp = F.ground(sx * post_x, 0.0)
        worn(fbox(b, F, (sx * post_x, 0, (gp - 0.4 + ridge - 0.12) / 2), (0.14, 0.16, ridge - 0.12 - gp + 0.4),
                  M["darkwood"], bevel=0.012, upright=True, tile=0.9), rng, 0.006)
        fcyl(b, F, (sx * (post_x - 0.08), 0.0, 0.85), (sx * (R1 - 0.02), 0.0, hc - 0.02), 0.035, segs=6, side=M["darkwood"])
    axle_z = 1.18
    pole(b, F, (-post_x - 0.1, 0, axle_z), (post_x + 0.1, 0, axle_z), 0.085, mat="bark", rng=rng, segs=10)
    fcyl(b, F, (-0.38, 0, axle_z), (0.38, 0, axle_z), 0.105, segs=12, side=M["rope"], tile=0.3)
    crank = [F(post_x + 0.1, 0, axle_z), F(post_x + 0.2, 0, axle_z), F(post_x + 0.2, 0.0, axle_z - 0.32),
             F(post_x + 0.36, 0.0, axle_z - 0.32)]
    wire(b, crank, 0.016, segs=6, mat=M["forgediron"])
    # the bucket on the rim, the rope from its bail up to the windlass
    bx_, by_ = 0.0, -Rm
    bz = hc + 0.08
    barrel(b, F, bx_, by_, bz, 0.15, 0.28, rng, lid=False)
    fcyl(b, F, (bx_, by_, bz + 0.18), (bx_, by_, bz + 0.2), 0.12, segs=14, side=M["quench"], cap=M["quench"])
    bail = [F(bx_ + 0.15 * math.cos(a), by_, bz + 0.27 + 0.15 * math.sin(a)) for a in (math.pi * i / 8 for i in range(9))]
    wire(b, bail, 0.008, segs=5, mat=M["forgediron"])
    wire(b, [F(bx_, by_, bz + 0.42), F(0.0, -0.1, axle_z - 0.08)], 0.011, segs=5, mat=M["rope"])
    # the roof
    fbox(b, F, (0, 0, ridge - 0.06), (2 * post_x + 0.5, 0.14, 0.12), M["darkwood"])
    pitch = math.radians(30)
    over = 0.82
    eave_z = ridge + 0.02 - over * math.tan(pitch)
    for sy in (-1, 1):
        roof_slope(b, F, (-1.25, sy * over, eave_z), (1.25, sy * over, eave_z), (-1.25, 0.0, ridge + 0.04), rng, th=0.045,
                   snow=0.13, lumps=1, rafters=3, rafter=(0.07, 0.09))

    def hug(co):
        co.z -= 0.85 * math.tan(pitch) * abs(co.y)

    fblob(b, F, (0, 0, ridge + 0.18), (1.28, 0.15, 0.08), M["roof"], subdiv=3, rough=0.3, seed=rng.randint(0, 99),
          flat=False, nscale=3.0, shape=hug)
    for k in range(4):
        a = 2 * math.pi * k / 4 + 0.4
        drift(b, F, 1.0 * math.cos(a), 1.0 * math.sin(a), (0.32, 0.25, 0.14), rng, turn=a)
    ob = feature_finish(b, "Well", ("Green",))
    feature_box("Well_Curb", F, (0, 0, (hc + 0.1 - 0.5) / 2), (2 * R1 + 0.1, 2 * R1 + 0.1, hc + 0.6))
    return ob


# ---- the barracks yard
def build_barracks_yard():
    """The barracks yard at the end of the back lane (zone.json BarracksYard): a palisade of sharpened stakes round
    a trodden yard, its gate open to the lane, a lintel over it and its two leaves swung back against the stakes
    outside; in the yard a training post hacked by many blades, a rack of spears and shields, and the guards'
    lean-to against the stakes at the back."""
    sp = SPOT["BarracksYard"]
    cx, cy = sp["pos"]
    F = Frame(cx, cy, 0.0, terrain_ground(cx, cy))
    rng = random.Random(9601)
    b = Builder()
    R = sp["r"] - 0.55
    lane = next(pts for pts in ZONE["paths"].values() if math.dist(pts[-1], (cx, cy)) < 0.5)
    gate_a = math.atan2(lane[-2][1] - cy, lane[-2][0] - cx)
    half = LANE_WIDTH / 2 + 0.5                 # the gate's half width between its posts' middles: the lane passes it
    gap = math.asin(half / R)

    def on_ring(a, rr=R):
        return (rr * math.cos(a), rr * math.sin(a))

    # the stakes
    arc = 2 * math.pi - 2 * gap
    n = int(arc * R / 0.19)
    for i in range(n + 1):
        a = gate_a + gap + 0.12 / R + (arc - 0.24 / R) * i / n
        x, y = on_ring(a, R + rng.uniform(-0.03, 0.03))
        g = F.ground(x, y)
        r_ = rng.uniform(0.075, 0.095)
        h = g + rng.uniform(1.75, 2.0)
        lean = Vector((rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.0))
        # the stake, its foot in the ground and its sharpened point (no ends to cap: both are hidden)
        fcyl(b, F, (x, y, g - 0.4), tuple(Vector((x, y, h - 0.22)) + lean), r_, segs=7, side=M["bark"], tile=0.7,
             jitter=0.08, seed=rng.randint(0, 9999))
        fcyl(b, F, tuple(Vector((x, y, h - 0.22)) + lean), tuple(Vector((x, y, h)) + lean * 1.2), r_, 0.012, segs=7,
             side=M["oldlog"])
    # two rails round the inside, from stake to stake, and the snow banked along the outside
    for z_rail in (0.55, 1.35):
        m = 14
        for k in range(m):
            a0 = gate_a + gap + 0.15 / R + (arc - 0.3 / R) * k / m
            a1 = gate_a + gap + 0.15 / R + (arc - 0.3 / R) * (k + 1) / m
            p, q = on_ring(a0, R - 0.13), on_ring(a1, R - 0.13)
            z0_ = max(F.ground(*p), F.ground(*q)) + z_rail
            pole(b, F, (p[0], p[1], z0_), (q[0], q[1], z0_), 0.045, mat="oldlog", rng=rng)
    for k in range(10):
        a = gate_a + gap + 0.4 + (arc - 0.8) * (k + 0.5) / 10
        x, y = on_ring(a, R + 0.45)
        drift(b, F, x, y, (0.42, 0.9, rng.uniform(0.2, 0.3)), rng, turn=a)
    # the gate: two heavy posts, a lintel over them, and the two leaves swung open back against the stakes
    posts = []
    for s in (-1, 1):
        a = gate_a + s * gap
        x, y = on_ring(a)
        g = F.ground(x, y)
        pole(b, F, (x, y, g - 0.5), (x, y, g + 2.85), 0.13, mat="bark", rng=rng, segs=10)
        posts.append((a, x, y, g))
    (a0, x0, y0, g0), (a1, x1, y1, g1) = posts
    zl = max(g0, g1, F.ground((x0 + x1) / 2, (y0 + y1) / 2)) + 2.68
    pole(b, F, (x0 + 0.25 * math.sin(gate_a), y0 - 0.25 * math.cos(gate_a), zl),
         (x1 - 0.25 * math.sin(gate_a), y1 + 0.25 * math.cos(gate_a), zl), 0.12, mat="oldlog", rng=rng)
    snow_on_log(b, F(x0, y0, zl), F(x1, y1, zl), 0.12, rng.randint(0, 999))
    for s, (a, x, y, g) in zip((-1, 1), posts):
        out = Vector((math.cos(a), math.sin(a), 0.0))
        t = Vector((-math.sin(a), math.cos(a), 0.0)) * s          # along the ring, away from the gate
        hinge = Vector((x, y, 0.0)) + out * 0.2
        leaf = 1.65
        for k in range(6):
            u = (k + 0.5) * leaf / 6
            p = hinge + t * u
            gp = F.ground(p.x, p.y)
            c = p + Vector((0, 0, gp + 0.12 + 0.95))
            fbox(b, F, tuple(c), (leaf / 6 - 0.012, 0.045, 1.9), M["planks"], tilt=(0, 0, math.atan2(t.y, t.x)),
                 upright=True, tile=0.9)
        for zz in (0.45, 1.65):
            p = hinge + t * (leaf / 2) + out * 0.04
            fbox(b, F, (p.x, p.y, max(F.ground(hinge.x, hinge.y), F.ground((hinge + t * leaf).x, (hinge + t * leaf).y)) + zz),
                 (leaf, 0.04, 0.12), M["darkwood"], tilt=(0, 0, math.atan2(t.y, t.x)))
    # the training post: a thick post deep in the ground, its arm and head of a stuffed sack, hacked all over
    pa = gate_a + math.pi
    px, py = on_ring(pa, 0.6)
    g = F.ground(px, py)
    pole(b, F, (px, py, g - 0.5), (px, py, g + 1.55), 0.14, 0.12, mat="oldlog", rng=rng, segs=10)
    tdir = Vector((-math.sin(pa), math.cos(pa), 0.0))
    p0 = Vector((px, py, g + 1.22)) - tdir * 0.45
    p1 = Vector((px, py, g + 1.22)) + tdir * 0.45
    pole(b, F, tuple(p0), tuple(p1), 0.05, mat="oldlog", rng=rng)
    fblob(b, F, (px, py, g + 1.72), (0.15, 0.13, 0.2), M["sack"], subdiv=2, rough=0.2, seed=rng.randint(0, 999))
    fcyl(b, F, (px, py, g + 1.52), (px, py, g + 1.56), 0.13, segs=10, side=M["rope"])
    fblob(b, F, (px, py, g + 1.92), (0.12, 0.1, 0.035), M["snowcap"], subdiv=2, rough=0.3, seed=rng.randint(0, 999))
    for k in range(5):
        a = rng.uniform(0, 2 * math.pi)
        z = g + rng.uniform(0.6, 1.4)
        fblob(b, F, (px + 0.13 * math.cos(a), py + 0.13 * math.sin(a), z), (0.04, 0.006, 0.012), M["woodend"], subdiv=1,
              rough=0.1, seed=rng.randint(0, 99), turn=a + math.pi / 2, flat=False)
    # the rack: a frame of two posts and a notched rail against the stakes, spears in it, shields at its foot
    ra = gate_a + math.radians(95)
    rc = Vector(on_ring(ra, R - 0.45) + (0.0,))
    rt = Vector((-math.sin(ra), math.cos(ra), 0.0))
    rin = -Vector((math.cos(ra), math.sin(ra), 0.0))
    for s in (-1, 1):
        p = rc + rt * s * 0.8
        gp = F.ground(p.x, p.y)
        pole(b, F, (p.x, p.y, gp - 0.3), (p.x, p.y, gp + 1.5), 0.05, mat="darkwood", rng=rng)
    gr = F.ground(rc.x, rc.y)
    for zz, r_ in ((1.45, 0.045), (0.35, 0.04)):
        pole(b, F, tuple(rc - rt * 0.95 + Vector((0, 0, gr + zz))), tuple(rc + rt * 0.95 + Vector((0, 0, gr + zz))), r_,
             mat="darkwood", rng=rng)
    for k in range(6):
        p = rc + rt * (-0.7 + k * 0.28)
        foot_ = p + rin * 0.22
        gp = F.ground(foot_.x, foot_.y)
        top_ = p + Vector((0, 0, gr + 1.45)) - rin * 0.03
        tip = foot_ + (top_ - foot_ - Vector((0, 0, gp))).normalized() * 2.35 + Vector((0, 0, gp))
        fcyl(b, F, (foot_.x, foot_.y, gp - 0.02), tuple(tip), 0.017, segs=6, side=M["oldlog"])
        d = (tip - Vector((foot_.x, foot_.y, gp))).normalized()
        fcyl(b, F, tuple(tip), tuple(tip + d * 0.26), 0.028, 0.002, segs=6, side=M["forgediron"], cap=M["forgediron"])
    for k in range(3):
        p = rc + rt * (-0.55 + k * 0.55) + rin * 0.42
        gp = F.ground(p.x, p.y)
        rad = 0.38
        lean = 0.32
        c = p + Vector((0, 0, gp + rad * math.cos(lean) - 0.02)) - rin * (rad * math.sin(lean))
        tilt_m = Matrix.Rotation(lean, 4, Vector(rt))
        ring = b.cylinder(Vector((0, 0, -0.016)), Vector((0, 0, 0.016)), rad, segs=16, side=M["darkwood"],
                          cap=M["shield"], tile=0.5)
        boss = b.cylinder(Vector((0, 0, 0.016)), Vector((0, 0, 0.07)), 0.09, 0.05, segs=10, side=M["forgediron"],
                          cap=M["forgediron"])
        R_ = Matrix((-rt, Vector((0, 0, 1)), rin)).transposed().to_4x4()      # its face to the yard
        bmesh.ops.transform(b.bm, matrix=F.m @ Matrix.Translation(c) @ tilt_m @ R_,
                            verts=[v for r_ in ring + boss for v in r_])
    # the lean-to at the back, its roof's back edge just inside the stakes, a bench in it
    sa = gate_a + math.radians(215)
    sc = Vector(on_ring(sa, R - 1.3) + (0.0,))
    facing = math.degrees(math.atan2(-math.cos(sa), -math.sin(sa))) % 360.0
    S = Frame(*F(sc.x, sc.y).xy, facing, F.o.z)
    hw, yf, yb = 1.0, 0.45, -0.55
    hf, hbk = 2.1, 1.75
    for x in (-hw, hw):
        for y, h in ((yf, hf), (yb, hbk)):
            gp = S.ground(x, y)
            pole(b, S, (x, y, gp - 0.35), (x, y, h - 0.04), 0.07, mat="bark", rng=rng)
    for y, h in ((yf, hf), (yb, hbk)):
        pole(b, S, (-hw - 0.15, y, h), (hw + 0.15, y, h), 0.06, mat="oldlog", rng=rng)
    k_ = (hf - hbk) / (yf - yb)
    roof_slope(b, S, (-hw - 0.25, yb - 0.3, hbk - 0.3 * k_ + 0.11), (hw + 0.25, yb - 0.3, hbk - 0.3 * k_ + 0.11),
               (-hw - 0.25, yf + 0.3, hf + 0.3 * k_ + 0.11), rng, th=0.045, snow=0.17, lumps=1, crest=True)
    for x in (-0.55, 0.55):
        gp = S.ground(x, yb + 0.25)
        pole(b, S, (x, yb + 0.25, gp - 0.1), (x, yb + 0.25, gp + 0.4), 0.12, mat="bark", rng=rng, segs=10)
    gb = max(S.ground(x, yb + 0.25) for x in (-0.55, 0.55))
    fbox(b, S, (0, yb + 0.25, gb + 0.42), (1.5, 0.3, 0.05), M["planks"], bevel=0.008)
    gw = S.ground(-hw + 0.35, yf - 0.15)
    barrel(b, S, -hw + 0.35, yf - 0.15, gw, 0.22, 0.6, rng)
    ob = feature_finish(b, "BarracksYard", ("BarracksYard",))
    # colliders: the palisade in straight lengths, the gate's posts and leaves, the post, the rack and the lean-to
    m = 12
    for k in range(m):
        a0 = gate_a + gap + arc * k / m
        a1 = gate_a + gap + arc * (k + 1) / m
        p, q = Vector(on_ring(a0) + (0.0,)), Vector(on_ring(a1) + (0.0,))
        mid = (p + q) / 2
        feature_box("Yard_Palisade_%d" % k, F, (mid.x, mid.y, 0.6), ((q - p).length + 0.1, 0.3, 2.6),
                    turn=math.atan2(q.y - p.y, q.x - p.x))
    for s, (a, x, y, g) in zip((-1, 1), posts):
        out = Vector((math.cos(a), math.sin(a), 0.0))
        t = Vector((-math.sin(a), math.cos(a), 0.0)) * s
        mid = Vector((x, y, 0.0)) + out * 0.2 + t * 0.85
        feature_box("Yard_Gate_%d" % (s > 0), F, (mid.x, mid.y, 0.6), (1.75, 0.2, 2.6), turn=math.atan2(t.y, t.x))
    feature_box("Yard_Post", F, (px, py, 0.5), (0.4, 0.4, 2.4))
    feature_box("Yard_Rack", F, (rc.x + rin.x * 0.15, rc.y + rin.y * 0.15, 0.6), (2.0, 0.7, 2.4), turn=ra + math.pi / 2)
    feature_box("Yard_Shelter", S, (0, (yf + yb) / 2, 0.8), (2 * hw + 0.3, yf - yb + 0.3, 2.6))
    return ob


# ---- the croft
def build_croft():
    """The ford-warden's croft on the near bank (zone.json Croft; the woodpile by the rune stone is its firewood): a
    small log house of the village's kind, its door in the gable towards the ford, a lantern beside it, a window on
    its north side and a chimney that smokes; a chopping block with an axe in it by the door. A path of trodden snow
    runs from its door to the road. Returns where its smoke rises."""
    sp = SPOT["Croft"]
    x, y = sp["pos"]
    W, D = 3.0, 4.0
    rz = math.pi - math.radians(sp["facing"])          # build_house's front gable faces its local -Y
    mw0 = Matrix.Rotation(rz, 4, "Z")
    ground = [terrain_ground(x + q.x, y + q.y) for q in (mw0 @ Vector((sx * (W / 2 + 0.25), sy * (D / 2 + 0.25), 0))
                                                          for sx in (-1, 0, 1) for sy in (-1, 0, 1))]
    z = (min(ground) + max(ground)) / 2 + 0.04
    ob, glows, lamps, top, door = build_house("Croft", W, D, 1.9, 48, chimney=(0.0, 1.0), windows=(),
                                                door=("front", 0.0), seed=7 * 17, side_windows=((1, 0.5, 1.05),),
                                                lanterns=((0.95, -D / 2 - 0.3, 1.6),), barge="darkwood")
    ob.location = (x, y, z)
    ob.rotation_euler = (0, 0, rz)
    mw = Matrix.Translation((x, y, z)) @ Matrix.Rotation(rz, 4, "Z")
    LAYOUT["instances"].append(dict(proto=ob.name, pos=[x, y, z], rot_z=rz, scale=1.0, unique=True))
    FEATURE_SPOTS[ob.name] = ("Croft",)
    FEATURE_WHOLE.append(ob.name)
    # its lit window throws its light out on the snow as every house's does (window_light), and its lantern burns
    # in its glass
    for j, (lp, way) in enumerate(glows):
        window_light("CroftLight_%d" % j, mw @ lp, mw.to_3x3() @ way)
    for j, lp in enumerate(lamps):
        lamp_glass(mw @ lp, (0.17, 0.17, 0.24), rz)
        village_lamp("CroftLamp_%d" % j, mw @ lp, 1500.0, HOUSE_LAMP_COLOR, HOUSE_LAMP_REACH)
    at, out = mw @ door[0], (mw.to_3x3() @ door[1]).normalized()
    door_marker("Croft", at, out, DOOR_WIDTH, paths=False)
    # its path: straight out of the door for a metre, then to the nearest point of the road
    apron = at + out * 1.0
    best, near = float("inf"), None
    pts = [tuple(p) for p in ZONE["road"]]
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        dx, dy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((apron.x - ax) * dx + (apron.y - ay) * dy) / (dx * dx + dy * dy)))
        q = Vector((ax + dx * t, ay + dy * t))
        if (q - apron.xy).length < best:
            best, near = (q - apron.xy).length, q
    ROAD_SPURS.append(([tuple(at.xy), tuple(apron.xy), tuple(near)], SPUR_WIDTH, False))
    ROAD_EARTH.append(((at + out * 0.75).xy[:], 0.7, 3))
    # a flat stone before the door, and the chopping block with its axe and chips by the front corner
    F = Frame(at.x, at.y, math.degrees(math.atan2(out.x, out.y)), 0.0)
    rng = random.Random(9801)
    b = Builder()
    gs = F.lowest(0.0, 0.45, 0.5, 0.3)
    worn(fbox(b, F, (0.0, 0.42, (gs - 0.12 + z + 0.02 - F.o.z) / 2), (1.15, 0.62, z + 0.02 - F.o.z - gs + 0.12),
              M["stone"], tile=0.8, bevel=0.035), rng, 0.012)
    bx_, by_ = 1.7, 1.4
    g = F.ground(bx_, by_)
    pole(b, F, (bx_, by_, g - 0.1), (bx_, by_, g + 0.5), 0.24, 0.22, mat="bark", rng=rng, segs=12)
    fcyl(b, F, (bx_ - 0.05, by_ + 0.03, g + 0.47), (bx_ + 0.12, by_ + 0.22, g + 0.95), 0.018, segs=6, side=M["oldlog"])
    fbox(b, F, (bx_ - 0.03, by_ + 0.0, g + 0.5), (0.03, 0.15, 0.08), M["forgediron"], tilt=(0.0, 0.0, 0.7), bevel=0.006)
    for k in range(6):
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0.35, 0.7)
        px, py = bx_ + d * math.cos(a), by_ + d * math.sin(a)
        fblob(b, F, (px, py, F.ground(px, py) + 0.005), (0.05, 0.025, 0.008), M["woodend"], subdiv=1, rough=0.2,
              seed=rng.randint(0, 99), turn=a)
    fblob(b, F, (bx_, by_, g + 0.5), (0.18, 0.17, 0.035), M["snowcap"], subdiv=2, rough=0.3, seed=rng.randint(0, 99))
    feature_finish(b, "CroftYard", ("Croft",))
    return top is not None and (mw @ top, "Croft")


def build_zone_features():
    """Everything on the zone's reserved spots but the houses (see the note above). Returns the smoke of the smithy
    and the croft, as (place, name)."""
    feature_materials()
    smoke = []
    smithy, smithy_smoke = build_smithy()
    smoke.append((smithy_smoke, "Smithy"))
    for name, kind, roof, seed in STALLS:
        build_stall(name, kind, roof, seed)
    build_well()
    build_watch_tower()
    sp = SPOT["Brazier_Landing"]
    _, lamp = build_brazier("Brazier_Landing", sp["pos"][0], sp["pos"][1], 9651, ("Brazier_Landing",))
    fire_lamp("BrazierFire_Landing", lamp, 700.0, 7.0)
    build_outer_post()
    build_barracks_yard()
    croft = build_croft()
    if croft:
        smoke.append(croft)
    build_feature_fires()
    return smoke


# ============================================================== trodden paths
# The snow of the lanes is trodden: packed and sunk a little, darker and bluer than the fresh snow, with boot prints
# and the runners of sledges along it, and churned up along its edges into a low berm (texgen.trodsnow). The road
# south of the ford is trodden the same way, and a path runs from every door to its lane. The green, the hall's
# forecourt and the landing are trodden every way (texgen.trodpatch), and frozen earth shows where most feet go: at
# the doorsteps, on the landing, on the green and in front of the smithy. All of it is a skin (the Paths
# collection) lying a few centimetres over the ground, its edges dipping under the snow round it; it has no collider
# in Unity, where one walks on the ground under it.
PATH_GRID = 0.3             # metres between the points of the paths' mesh in the village
ROAD_GRID = 0.45            # and on the road, which is mostly seen from afar
PATH_CUT = 1.2              # the mesh stops where q (see PATH_LIFT) passes this, under the snow
ROAD_WIDTH = 3.6
SPUR_WIDTH = 1.6
PATH_TILE = 3.0             # metres of lane along one tile of its texture (the tile's breadth is the lane's)
PATCH_TILE = 3.0
# the patches trodden every way: centre and radius
TROD_PATCHES = [((28.0, 17.0), 5.2), ((20.6, 30.2), 3.4), ((12.8, 10.9), 2.4)]
TROD_PATCHES.append((tuple(SPOT["BarracksYard"]["pos"]), SPOT["BarracksYard"]["r"] - 0.7))    # the barracks yard
# frozen earth: round each centre, within the radius, this many patches (and at every doorstep, see build_paths)
EARTH_AT = [((12.9, 10.9), 1.6, 5), ((28.0, 17.0), 2.4, 7), ((34.0, 11.0), 1.3, 4)]
# the paths' height over the ground across a lane (q: 0 in its middle, 1 at the outer edge of its texture): packed
# a little over the ground, a churned berm along each edge, and dipping under the snow beyond it
PATH_LIFT = ((0.0, 0.022), (0.5, 0.024), (0.74, 0.062), (0.92, 0.03), (1.05, 0.0), (1.3, -0.05))


def terrain_bvh():
    """The terrain's surface as one BVH tree, in world space."""
    import numpy as np
    dg = bpy.context.evaluated_depsgraph_get()
    cos, tris, base = [], [], 0
    for ob in terrain_objects():
        me = ob.evaluated_get(dg).to_mesh()
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get("co", co)
        mw = np.array(ob.matrix_world)
        co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        t = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", t)
        cos.append(co)
        tris.append(t.reshape(-1, 3) + base)
        base += len(co)
        ob.evaluated_get(dg).to_mesh_clear()
    return BVHTree.FromPolygons(np.concatenate(cos).tolist(), np.concatenate(tris).tolist())


def path_strips():
    """The lanes, the road and the paths from the doors, as (points, width, open), and the patches as (centre,
    radius). A door's path leaves it straight out for a metre and then runs to the nearest point of a lane. The
    road is open at its ends (it runs on into the prints of the near bank and out through the gate), so it stops
    square across there instead of rounding off."""
    strips = [(pts, LANE_WIDTH, False) for pts in LANES] + [([tuple(p) for p in ZONE["road"]], ROAD_WIDTH, True)]
    for house, at, out, width in DOORS:
        apron = at + out * 1.0
        best, near = float("inf"), None
        for pts in LANES:
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                dx, dy = bx - ax, by - ay
                t = max(0.0, min(1.0, ((apron.x - ax) * dx + (apron.y - ay) * dy) / max(dx * dx + dy * dy, 1e-12)))
                q = Vector((ax + dx * t, ay + dy * t, 0.0))
                if (q - apron.xy.to_3d()).length < best:
                    best, near = (q - apron.xy.to_3d()).length, q
        pts = [tuple(at.xy)] + ([tuple(apron.xy)] if best > 0.6 else []) + [tuple(near.xy)]
        strips.append((pts, SPUR_WIDTH, False))
    return strips, TROD_PATCHES


def strip_fields(P, pts):
    """For the points P (n by 2) and a polyline: the distance to it, the length along it to the nearest point of
    it, and the side of it each point lies on (+1 to the left)."""
    import numpy as np
    d = np.full(len(P), np.inf)
    s = np.zeros(len(P))
    side = np.ones(len(P))
    run = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.array(a, float), np.array(b, float)
        ab = b - a
        L = float(np.hypot(*ab))
        if L < 1e-9:
            continue
        t = np.clip(((P - a) @ ab) / (L * L), 0.0, 1.0)
        dist = np.hypot(*(P - (a + t[:, None] * ab)).T)
        better = dist < d
        d[better] = dist[better]
        s[better] = run + t[better] * L
        side[better] = np.where(ab[0] * (P[better, 1] - a[1]) - ab[1] * (P[better, 0] - a[0]) >= 0, 1.0, -1.0)
        run += L
    return d, s, side


def path_noise(P, scale, salt):
    import numpy as np
    return np.array([noise.noise(Vector((x * scale, y * scale, salt))) for x, y in P.tolist()])


def path_lift(q, P):
    """The height of the paths' surface over the ground where the nearest lane gives q (see PATH_LIFT), with
    the berm lumpy along its length."""
    import numpy as np
    qs, zs = zip(*PATH_LIFT)
    lift = np.interp(q, qs, zs)
    berm = np.clip(1.0 - np.abs(q - 0.74) / 0.22, 0.0, 1.0)
    return lift + berm * 0.03 * path_noise(P, 2.3, 5.5) + 0.004 * path_noise(P, 7.0, 6.5)


def path_q(P, strips, patches):
    """For the points P: for every strip and patch, q (0 in its middle, 1 at its edge; the edges wander) and, for
    the strips, the texture's u and v there. Past an open end of a strip q climbs steeply, so that the strip stops
    there square across; its texture is laid as if it ran on."""
    import numpy as np
    qs, uvs = [], []
    for k, (pts, width, open_ends) in enumerate(strips):
        d, s, side = strip_fields(P, pts)
        q = d / (width / 2) + 0.07 * path_noise(P, 0.6, 11.0 + k)
        uvs.append(np.stack([0.5 + side * np.maximum(q, 0.0) / 2, s / PATH_TILE], -1))
        if open_ends:
            for a, b in ((pts[0], pts[1]), (pts[-1], pts[-2])):
                a, b = np.array(a, float), np.array(b, float)
                past = (a - P) @ ((b - a) / np.hypot(*(b - a)))       # how far past this end
                q = np.maximum(q, 1.0 + past / 0.3)
        qs.append(q)
    for k, ((cx, cy), r) in enumerate(patches):
        q = np.hypot(P[:, 0] - cx, P[:, 1] - cy) / r + 0.12 * path_noise(P, 0.35, 31.0 + k)
        qs.append(q)
        uvs.append(P / PATCH_TILE)
    return np.array(qs), np.array(uvs)


def path_skin(b, strips, patches, grid, bvh, mats):
    """Lays the trodden snow of the strips and patches into the Builder b: a mesh over the ground, its points grid
    metres apart, standing PATH_LIFT over the ground and stopping at PATH_CUT. Each face belongs to the strip or
    patch whose middle it is nearest, as q measures it, and takes its texture (mats: the strips', the patches')
    from that one at each of its corners. Returns the number of faces."""
    import numpy as np
    down = Vector((0, 0, -1))
    # the grid over everything the paths reach
    xs = [p[0] for pts, _, _ in strips for p in pts] + [c[0] + f * r for c, r in patches for f in (-1, 1)]
    ys = [p[1] for pts, _, _ in strips for p in pts] + [c[1] + f * r for c, r in patches for f in (-1, 1)]
    x0, y0 = math.floor(min(xs) - 3.0), math.floor(min(ys) - 3.0)
    nx, ny = int((max(xs) + 3.0 - x0) / grid) + 1, int((max(ys) + 3.0 - y0) / grid) + 1
    gx, gy = np.meshgrid(x0 + np.arange(nx) * grid, y0 + np.arange(ny) * grid)
    P = np.stack([gx.ravel(), gy.ravel()], -1)
    # first by distance alone, to leave out the points far from every path before the noise is drawn
    near = np.zeros(len(P), bool)
    for pts, width, _ in strips:
        near |= strip_fields(P, pts)[0] < width / 2 * 1.45 + grid * 2
    for (cx, cy), r in patches:
        near |= np.hypot(P[:, 0] - cx, P[:, 1] - cy) < r * 1.5 + grid * 2
    idx = np.nonzero(near)[0]
    qs, uvs = path_q(P[idx], strips, patches)
    qmin = qs.min(0)
    ground = np.empty(len(idx))
    for k, (x, y) in enumerate(P[idx].tolist()):
        hit = bvh.ray_cast(Vector((x, y, 500.0)), down)[0]
        ground[k] = hit.z if hit is not None else ground_height(x, y)
    z = ground + path_lift(qmin, P[idx])
    slot = -np.ones(len(P), np.int64)
    slot[idx] = np.arange(len(idx))
    verts = {}

    def vert(k):
        if k not in verts:
            x, y = P[idx[k]]
            verts[k] = b.bm.verts.new((x, y, z[k]))
        return verts[k]

    faces = 0
    for j in range(ny - 1):
        for i in range(nx - 1):
            corners = [j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i]
            ks = slot[corners]
            if (ks < 0).any() or qmin[ks].min() > PATH_CUT or (ground[ks] < WATER_LEVEL + 0.03).all():
                continue
            owner = int(np.argmin(qs[:, ks].mean(1)))
            f = b.bm.faces.new([vert(k) for k in ks])
            f.material_index = mats[0] if owner < len(strips) else mats[1]
            for loop, k in zip(f.loops, ks):
                loop[b.uv].uv = tuple(uvs[owner, k])
            faces += 1
    return faces


def lay_earth(b, spots, strips, patches, bvh, rng):
    """Frozen earth showing through the trodden snow: round each centre of spots, within its radius, as many thin
    patches as it says, draped over the paths' surface (the strips and patches, see path_q)."""
    import numpy as np
    down = Vector((0, 0, -1))
    for (cx, cy), r, count in spots:
        for n in range(count):
            a, d = rng.uniform(0, 2 * math.pi), r * math.sqrt(rng.random())
            px, py = cx + d * math.cos(a), cy + d * math.sin(a)
            size = rng.uniform(0.22, 0.5)
            vs = b.blob((0, 0, 0), (size, size * rng.uniform(0.5, 0.85), 0.012), M["earth"], subdiv=2, rough=0.55,
                        seed=rng.randint(0, 999), flat_bottom=True, nscale=3.0, uv_off=b.part_off())
            turn = rng.uniform(0, math.pi)
            Q = np.array([(px + v.co.x * math.cos(turn) - v.co.y * math.sin(turn),
                           py + v.co.x * math.sin(turn) + v.co.y * math.cos(turn)) for v in vs])
            q, _ = path_q(Q, strips, patches)
            qm = q.min(0)
            own = list({f for v in vs for f in v.link_faces})
            for v, (x, y), lift in zip(vs, Q.tolist(), path_lift(qm, Q).tolist()):
                hit = bvh.ray_cast(Vector((x, y, 500.0)), down)[0]
                g = hit.z if hit is not None else ground_height(x, y)
                v.co = Vector((x, y, g + lift + 0.004 + v.co.z))
            # its underside lies on the trodden snow, where nothing sees it
            for f in own:
                f.normal_update()
            bmesh.ops.delete(b.bm, geom=[f for f in own if f.normal.z < 0.0], context="FACES")


def build_paths():
    """The trodden snow (see PATH_LIFT and the note above) of the lanes, the doors' paths and the patches, with
    the frozen earth showing through it, as the object Paths, and that of the road south of the ford, coarser, as
    the object Road; both in the Paths collection. Apart, a view of the village need not draw the road, nor a view
    of the road the village's paths."""
    strips, patches = path_strips()
    lanes = [s for s in strips if not s[2]]
    bvh = terrain_tree()
    b = Builder()
    faces = path_skin(b, lanes, patches, PATH_GRID, bvh, [b.mi(M["trod"]), b.mi(M["trodpatch"])])
    # frozen earth: thin patches lying on the trodden snow, draped over it
    lay_earth(b, list(EARTH_AT) + [((at + out * 0.75).xy, 0.7, 3) for _, at, out, _ in DOORS], lanes, patches, bvh,
              random.Random(77))
    ob = b.finish("Paths", "Paths")
    # the road, with the paths and the ground trodden beside it at the zone's features (ROAD_SPURS, ROAD_PATCHES)
    road = Builder()
    trod = road.mi(M["trod"])
    road_strips = [s for s in strips if s[2]] + ROAD_SPURS
    road_faces = path_skin(road, road_strips, ROAD_PATCHES, ROAD_GRID, bvh,
                           [trod, road.mi(M["trodpatch"]) if ROAD_PATCHES else trod])
    if ROAD_EARTH:
        with uv_detour(8):
            lay_earth(road, ROAD_EARTH, road_strips, ROAD_PATCHES, bvh, random.Random(78))
    rob = road.finish("Road", "Paths")
    for o in (ob, rob):
        o.visible_shadow = False        # a skin on the snow: it casts no shadow (in Unity neither)
        o["cast_shadows"] = False
    print("paths: %d faces over %d strips and %d patches; the road %d faces" % (faces, len(lanes), len(patches),
                                                                             road_faces))
    return ob


# ============================================================== village checks
# The houses stand far enough apart to walk round them: their log walls (with the log ends at their corners) at
# least SPACING_WALL metres apart, their eaves SPACING_EAVE, and no house's mesh runs into another's (the hall and
# its wing are one building). The zone's reserved spots keep clear of the lanes, the houses, the water and each
# other, and the lanes of what stands beside them (zone.json "clearance"). Both checks print what they find and
# return their faults; with --strict a fault fails the build.
SPACING_WALL = 3.0
SPACING_EAVE = 2.0
WALL_OUT = 0.47             # how far the log ends at the corners stand out past a house's W and D
EAVE_OUT = (0.95, 0.7)      # how far its roof (with the snow on its edge) reaches past W/2 at the eaves, past D/2 at the gables
LANE_TALL = (0.3, 2.3)      # what stands between these heights over the ground is in the way of someone walking a lane


def house_outline(h, out_x, out_y):
    """A house's footprint grown by out_x across its ridge and out_y along it, as its four corners in world xy."""
    c, s = math.cos(h["rot"]), math.sin(h["rot"])
    hw, hd = h["W"] / 2 + out_x, h["D"] / 2 + out_y
    return [(h["x"] + c * lx - s * ly, h["y"] + s * lx + c * ly) for lx, ly in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd))]


def point_segment(p, a, b):
    """The distance from the point p to the segment from a to b (all in xy)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / max(dx * dx + dy * dy, 1e-12)))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def segments_cross(a, b, c, d):
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def inside_polygon(p, poly):
    """Whether p lies inside the convex polygon poly (its corners in either order)."""
    sides = [(b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) for a, b in zip(poly, poly[1:] + poly[:1])]
    return all(s >= 0 for s in sides) or all(s <= 0 for s in sides)


def outline_gap(A, B, closed_a=True, closed_b=True):
    """The gap between two outlines in xy (convex polygons when closed, polylines when not); 0 where they touch,
    cross or one holds the other."""
    ea = list(zip(A, A[1:] + A[:1])) if closed_a else list(zip(A[:-1], A[1:]))
    eb = list(zip(B, B[1:] + B[:1])) if closed_b else list(zip(B[:-1], B[1:]))
    if (closed_b and any(inside_polygon(p, B) for p in A)) or (closed_a and any(inside_polygon(p, A) for p in B)):
        return 0.0
    if any(segments_cross(a, b, c, d) for a, b in ea for c, d in eb):
        return 0.0
    gap = float("inf")
    if eb:
        gap = min(gap, min(point_segment(p, c, d) for p in A for c, d in eb))
    if ea:
        gap = min(gap, min(point_segment(p, a, b) for p in B for a, b in ea))
    return gap


def village_spacing():
    """Checks how far apart the houses stand (see SPACING_WALL) and counts the faces where one house's mesh runs
    into another's. Returns the faults."""
    faults = []
    joined = {frozenset((h["name"], h["join"])) for h in HOUSES if h.get("join")}
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    trees = {}
    for h in HOUSES:
        ob = bpy.data.objects[h["name"]]
        me = ob.evaluated_get(dg).to_mesh()
        mw = ob.matrix_world
        trees[h["name"]] = BVHTree.FromPolygons([mw @ v.co for v in me.vertices], [tuple(p.vertices) for p in me.polygons])
        ob.evaluated_get(dg).to_mesh_clear()
    closest = (float("inf"), None)
    pairs = 0
    for i, h in enumerate(HOUSES):
        for g in HOUSES[i + 1:]:
            if frozenset((h["name"], g["name"])) in joined:
                continue
            walls = outline_gap(house_outline(h, WALL_OUT, WALL_OUT), house_outline(g, WALL_OUT, WALL_OUT))
            eaves = outline_gap(house_outline(h, *EAVE_OUT), house_outline(g, *EAVE_OUT))
            touching = len(trees[h["name"]].overlap(trees[g["name"]]))
            pairs += touching
            closest = min(closest, (walls, "%s and %s" % (h["name"], g["name"])))
            if walls < SPACING_WALL or eaves < SPACING_EAVE or touching:
                faults.append("%s and %s: walls %.2f m apart, eaves %.2f m, %d face pairs run into each other"
                              % (h["name"], g["name"], walls, eaves, touching))
    print("village spacing: %d faults; nearest walls %.2f m apart (%s); walls at least %.1f m apart, eaves %.1f m; "
          "%d pairs of faces of different houses run into each other" % (len(faults), closest[0], closest[1],
                                                                         SPACING_WALL, SPACING_EAVE, pairs))
    CHECKS["spacing"] = dict(nearest_walls=round(closest[0], 2), between=closest[1], intersecting_face_pairs=pairs)
    for f in faults:
        print("  spacing:", f)
    return faults


def reserved_outline(spot):
    """A reserved spot's footprint as a convex polygon in xy."""
    from draw2d import box_corners
    if spot["kind"] == "box":
        return box_corners(spot["pos"], spot["size"], spot.get("facing", 0.0))[0]
    r = spot.get("r", 0.0) if spot["kind"] == "circle" else ZONE["clearance"]["point_r"]
    x, y = spot["pos"]
    return [(x + r * math.cos(2 * math.pi * k / 24), y + r * math.sin(2 * math.pi * k / 24)) for k in range(24)]


def lane_obstacles():
    """What stands in the way of someone walking the lanes or using the reserved spots: points (x, y) of the meshes
    of the Props and Village collections within 4 m of a lane or near a reserved spot that stand between the heights
    LANE_TALL over the ground. Their edges are followed every quarter metre, so that a post shows between its foot
    and its top. Of a house only what stands out past its walls' outline counts (a balcony's posts, a porch, a
    lantern), not its snow, as the outline stands for the rest; the trodden snow, the lamps' glass, and the crossing
    of the ford, which one walks over onto the landing's lane, are left out."""
    import numpy as np
    dg = bpy.context.evaluated_depsgraph_get()
    walls = {h["name"]: house_outline(h, WALL_OUT, WALL_OUT) for h in HOUSES}
    flat = ("Paths", "VillageLampGlass", "BrokenBridge", "SteppingStones")
    points = []
    for name in ("Props", "Village"):
        if name not in bpy.data.collections:
            continue
        for ob in bpy.data.collections[name].all_objects:
            if ob.type != "MESH" or ob.name in flat:
                continue
            me = ob.evaluated_get(dg).to_mesh()
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            ev = np.empty(len(me.edges) * 2, np.int64)
            me.edges.foreach_get("vertices", ev)
            ev = ev.reshape(-1, 2)
            if ob.name in walls:
                # only the edges of what is not snow
                mi = np.empty(len(me.polygons), np.int64)
                me.polygons.foreach_get("material_index", mi)
                snowy = np.array([bool(s.material) and "Snow" in s.material.name for s in ob.material_slots] + [False])
                lv = np.empty(len(me.loops), np.int64)
                me.loops.foreach_get("vertex_index", lv)
                ls, lt = np.empty(len(me.polygons), np.int64), np.empty(len(me.polygons), np.int64)
                me.polygons.foreach_get("loop_start", ls)
                me.polygons.foreach_get("loop_total", lt)
                order = np.argsort(ls)
                of_loop = np.repeat(order, lt[order])          # the face of each loop
                bare = np.zeros(len(me.vertices), bool)
                bare[lv[~snowy[np.minimum(mi, len(snowy) - 1)][of_loop]]] = True
                ev = ev[bare[ev[:, 0]] & bare[ev[:, 1]]]
            ob.evaluated_get(dg).to_mesh_clear()
            mw = np.array(ob.matrix_world)
            co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
            a, c = co[ev[:, 0]], co[ev[:, 1]]
            steps = np.floor(np.linalg.norm(c - a, axis=1) / 0.25).astype(np.int64)
            k = np.repeat(np.arange(len(ev)), steps + 1)
            f = (np.arange(len(k)) - np.repeat(np.cumsum(steps + 1) - (steps + 1), steps + 1)) / np.repeat(steps + 1, steps + 1)
            co = np.concatenate([co[np.unique(ev)], a[k] + (c[k] - a[k]) * f[:, None]])
            near = np.zeros(len(co), bool)
            for pts in LANES:
                near |= strip_fields(co[:, :2], pts)[0] < LANE_WIDTH / 2 + 2.5
            for spot in ZONE["reserved"]:
                o = np.array(reserved_outline(spot))
                mid = o.mean(0)
                near |= np.hypot(co[:, 0] - mid[0], co[:, 1] - mid[1]) < np.hypot(*(o - mid).T).max() + 0.5
            for x, y, z in co[near][::3].tolist():
                if not LANE_TALL[0] < z - ground_height(x, y) < LANE_TALL[1]:
                    continue
                if ob.name in walls and any(inside_polygon((x, y), o) for o in walls.values()):
                    continue
                points.append((x, y, ob.name))
    return points


def zone_clearance():
    """Checks the zone's layout against its "clearance" settings (see the note there) and measures how wide the
    lanes are kept clear between what stands either side of them. Returns the faults."""
    import numpy as np
    cl = ZONE["clearance"]
    half = cl["lane_width"] / 2 + cl["margin"]
    faults = []
    spots = {s["name"]: s for s in ZONE["reserved"]}
    outlines = {n: reserved_outline(s) for n, s in spots.items()}
    walls = {h["name"]: house_outline(h, WALL_OUT, WALL_OUT) for h in HOUSES}
    eaves = {h["name"]: house_outline(h, *EAVE_OUT) for h in HOUSES}

    def home(n):
        return spots[n].get("inside", n)

    for pname, pts in ZONE["paths"].items():
        ends = [pts[0], pts[-1]]
        for n, o in outlines.items():
            # a path may run into the feature it ends at (and what stands inside that feature)
            if any(outline_gap([e], outlines[home(n)], False) < half for e in ends):
                continue
            gap = outline_gap(pts, o, False)
            if gap < half:
                faults.append("%s comes within %.2f m of the path %s (at least %.2f)" % (n, gap, pname, half))
        # the lane runs on land and clear of the houses' walls, but for its last metres to a door at its end
        for hname, o in walls.items():
            gap = outline_gap(pts, o, False)
            if gap < cl["lane_width"] / 2:
                d_end = min(outline_gap([e], o, False) for e in ends)
                if d_end > cl["lane_width"] / 2 + 0.6:
                    faults.append("the path %s runs within %.2f m of %s's walls" % (pname, gap, hname))
        wet = []
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            n = max(2, int(math.hypot(bx - ax, by - ay) / 0.5))
            for t in np.linspace(0, 1, n).tolist():
                x, y = ax + (bx - ax) * t, ay + (by - ay) * t
                if ground_height(x, y) < WATER_LEVEL:
                    wet.append((round(x, 1), round(y, 1)))
        if wet:
            faults.append("the path %s runs into the water at %d places, first %s" % (pname, len(wet), wet[0]))
    for n, o in outlines.items():
        for hname, e in eaves.items():
            if outline_gap(o, e) <= 0.0:
                faults.append("%s runs into %s" % (n, hname))
        xs, ys = [p[0] for p in o], [p[1] for p in o]
        wet = 0
        for x in np.arange(min(xs), max(xs) + 0.01, 0.5).tolist():
            for y in np.arange(min(ys), max(ys) + 0.01, 0.5).tolist():
                if inside_polygon((x, y), o) and ground_height(x, y) < WATER_LEVEL:
                    wet += 1
        if wet:
            faults.append("%s stands in the water (%d of its points)" % (n, wet))
    names = sorted(outlines)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if home(a) == home(b) or home(a) == b or home(b) == a:
                continue
            if {a, b} & {"Green"} and (a.startswith("Stall") or b.startswith("Stall")):
                continue        # the green holds its stalls
            gap = outline_gap(outlines[a], outlines[b])
            if gap < cl["spacing"]:
                faults.append("%s and %s stand %.2f m apart (at least %.1f)" % (a, b, gap, cl["spacing"]))
    # what stands in the lanes or on the reserved spots, and how wide each lane is kept clear: at each point along
    # its middle, the free width between the nearest thing on its left and on its right (house walls and the
    # pieces of lane_obstacles), leaving out its last 2 m where it may run up to a door or a feature
    obstacles = lane_obstacles()
    obst = np.array([(x, y) for x, y, _ in obstacles]) if obstacles else np.zeros((0, 2))
    wall_pts = []
    for o in walls.values():
        for a, b in zip(o, o[1:] + o[:1]):
            n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.25))
            wall_pts += [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n).tolist()]
    allp = np.concatenate([obst, np.array(wall_pts)]) if len(obst) else np.array(wall_pts)
    widths = {}
    for pname, pts in ZONE["paths"].items():
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))
        narrow, where = 10.0, None
        samples = []
        run = 0.0
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            seg = math.hypot(bx - ax, by - ay)
            for t in np.arange(0.0, seg, 0.25).tolist():
                samples.append((ax + (bx - ax) * t / seg, ay + (by - ay) * t / seg, run + t))
            run += seg
        if not samples:
            continue
        along = np.array(samples)
        tx = np.gradient(along[:, 0])
        ty = np.gradient(along[:, 1])
        tl = np.hypot(tx, ty) + 1e-9
        tx, ty = tx / tl, ty / tl
        for k, (x, y, sk) in enumerate(samples):
            if sk < 2.0 or sk > length - 2.0:
                continue
            rel = allp - (x, y)
            dist = np.hypot(rel[:, 0], rel[:, 1])
            ahead = rel[:, 0] * tx[k] + rel[:, 1] * ty[k]
            across = rel[:, 0] * -ty[k] + rel[:, 1] * tx[k]
            close = np.abs(ahead) < 0.5
            left = across[close & (across > 0)]
            right = -across[close & (across <= 0)]
            w = min(left.min() if len(left) else 5.0, 5.0) + min(right.min() if len(right) else 5.0, 5.0)
            if w < narrow:
                narrow, where = w, (round(x, 2), round(y, 2))
        widths[pname] = (round(narrow, 2), where)
        if narrow < cl["lane_width"]:
            faults.append("the path %s is only %.2f m clear at %s (at least %.1f)" % (pname, narrow, where, cl["lane_width"]))
    # what stands in a lane (but for its last 2 m, where it may meet what it leads to) or on a reserved spot
    blocked = {}
    for pname, pts in ZONE["paths"].items():
        if not obstacles:
            break
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))
        d, s, _ = strip_fields(obst, pts)
        for k in np.nonzero((d < cl["lane_width"] / 2) & (s > 2.0) & (s < length - 2.0))[0].tolist():
            blocked.setdefault((obstacles[k][2], pname), (round(obstacles[k][0], 1), round(obstacles[k][1], 1)))
    for x, y, name in obstacles:
        for n, o in outlines.items():
            # a feature stands on the spots it is built for (FEATURE_SPOTS)
            if inside_polygon((x, y), o) and n not in FEATURE_SPOTS.get(name, ()):
                blocked.setdefault((name, n), (round(x, 1), round(y, 1)))
    for (name, where), at in sorted(blocked.items()):
        faults.append("%s stands in %s at %s" % (name, where, at))
    narrowest = min(widths.items(), key=lambda kv: kv[1][0]) if widths else None
    print("zone clearance: %d faults; lanes clear at their narrowest: %s" % (
        len(faults), ", ".join("%s %.2f m" % (k, v[0]) for k, v in sorted(widths.items()))))
    if narrowest:
        print("  narrowest lane: %s, %.2f m clear at %s" % (narrowest[0], narrowest[1][0], narrowest[1][1]))
    for f in faults:
        print("  clearance:", f)
    CHECKS["lane_widths"] = {k: dict(clear=v[0], at=v[1]) for k, v in widths.items()}
    return faults


CHECKS = {}     # what the checks measured, for the ground-fit report's file


# chimney smoke, fitted to the reference: for each house, how high its plume climbs before it has thinned away
# (metres above the chimney), how thick it is, and how far it leans to the left (radians). The pool house's
# plume is the short, faint one
SMOKE = {"Hall": (5.2, 0.5, -0.07), "LongHouse": (5.4, 0.85, -0.03), "PoolHouse": (3.8, 0.42, -0.14),
         "Smithy": (4.4, 0.75, -0.06), "Croft": (3.6, 0.45, -0.1)}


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
    away at its top. The meshes only bound the volumes; smoke_material() gives the plumes their shape. A point
    may come with its chimney's name, as (point, name): the smithy's and the croft's (build_zone_features)."""
    m = smoke_material()
    for i, p in enumerate(points):
        if isinstance(p, tuple):
            p, house = p
        else:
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


# the mist lies thick and low over the far half of the pool, densest along the water: seen from the hero camera it is
# brightest a little below the far shore and thins towards the camera; export_unity.py passes these on to Unity
MIST_CENTER = (-20, 31, 0.2)
MIST_SIZE = (58, 22, 0.8)
MIST_DENSITY = 0.8
# nearer by, over the middle of the pool below the village, a little more mist and a little higher; it stops short
# of the near water, which stays clear
POOL_MIST_CENTER = (-7, 22, 0.55)
POOL_MIST_SIZE = (26, 14, 1.5)
POOL_MIST_DENSITY = 0.6
# the mist scatters blue and green light far more than red: it looks blue against the dusk, while the lamps' red
# light passes through it to their reflections
MIST_COLOR = (0.25, 0.65, 1.0)
# the mist is not an even slab: it lies in billows a few metres across, with thinner mist between them (metres
# across, along and up), as broad one way as the other, so that it looks the same from every side
MIST_GRAIN = (5.0, 5.0, 0.8)
# nor has a bank of mist any sides: within this many metres of the sides of its box it thins out to nothing, along
# a line that wanders in and out by as much again, so that no straight edge shows from anywhere
MIST_EDGE = 6.0
# The haze: one volume over the whole valley, as wide as the terrain and as high as its highest ground and
# HAZE_HEIGHT more, so that it has no sides or top that show. It lies on the ground wherever that is: thickest
# down on it, thinning out evenly to nothing HAZE_HEIGHT above it, so it fills the valley floor and veils the far
# hills, and lies only thinly over their tops. It is thickest over the open water, which breeds it in the cold,
# and thins inland, to HAZE_LAND of that (the haze map, haze_map): the hero shot keeps its haze over the pool
# and the lake on the left, while the forest behind the village stands darker and clearer. Billows of thicker and
# thinner haze break it up. export_unity.py passes all of it on to Unity (Scripts/OrtheaHaze.cs).
HAZE_DENSITY = 0.0035       # how much it dims per metre over the water, down on it, where the billows are thickest
HAZE_COLOR = (0.48, 0.66, 0.82)     # blue, with a little green: the reference's haze has the least red
HAZE_HEIGHT = 36.0          # metres above the ground where it has thinned out to nothing
HAZE_LAND = 0.3             # the share of it left inland
HAZE_SPREAD = (10.0, 60.0)  # metres from the water over which it thins to that share
HAZE_WANDER = 15.0          # metres by which that line wanders in and out, in broad sweeps
HAZE_GRAIN = (130.0, 130.0, 20.0)   # metres across, along and up: the billows
HAZE_CELL = 4.0             # metres: the cells of the haze map


def haze_map(x0, x1, y0, y1):
    """The haze map over the square (x0..x1, y0..y1), in cells HAZE_CELL metres or a little less, each sampled at
    its middle: the height of what the haze lies on there (the ground, or the water over it), and the share of
    the haze that lies on it, 1 over the open water and thinning to HAZE_LAND over HAZE_SPREAD metres inland.
    How far a cell is from the water is counted from cell to cell, straight and slantwise, over the land, so it
    follows every bay and every bend of the river, wherever they are. Returns it as a float picture packed into
    the scene (red the height, green the share), which the haze's material reads and export_unity.py writes
    out for Unity, and the lowest and the highest height in it."""
    import numpy as np
    nx = int(math.ceil((x1 - x0) / HAZE_CELL))
    ny = int(math.ceil((y1 - y0) / HAZE_CELL))
    cx, cy = (x1 - x0) / nx, (y1 - y0) / ny
    xs = [x0 + (i + 0.5) * cx for i in range(nx)]
    ys = [y0 + (j + 0.5) * cy for j in range(ny)]
    ground = np.array([[ground_height(x, y) for x in xs] for y in ys])
    # metres from the nearest open water, by steps from cell to cell, out to where the share stops changing
    far = HAZE_SPREAD[1] + HAZE_WANDER
    dist = np.where(ground < WATER_LEVEL, 0.0, far)
    steps = [(0, 1, cx), (0, -1, cx), (1, 0, cy), (-1, 0, cy)] + \
        [(dj, di, math.hypot(cx, cy)) for dj in (-1, 1) for di in (-1, 1)]
    for _ in range(int(far / min(cx, cy)) + 1):
        grown = dist.copy()
        for dj, di, d in steps:
            shifted = np.full_like(dist, far)
            shifted[max(dj, 0):ny + min(dj, 0), max(di, 0):nx + min(di, 0)] = \
                dist[max(-dj, 0):ny + min(-dj, 0), max(-di, 0):nx + min(-di, 0)]
            np.minimum(grown, shifted + d, out=grown)
        dist = grown
    share = np.empty_like(dist)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            wander = HAZE_WANDER * noise.noise(Vector((x / 45.0, y / 45.0, 5.5)))
            share[j, i] = HAZE_LAND + (1.0 - HAZE_LAND) * (1.0 - smoothstep(*HAZE_SPREAD, dist[j, i] + wander))
    lies_on = np.maximum(ground, WATER_LEVEL)
    picture = bpy.data.images.new("HazeMap", nx, ny, alpha=False, float_buffer=True, is_data=True)
    px = np.zeros((ny, nx, 4), np.float32)
    px[..., 0] = lies_on
    px[..., 1] = share
    px[..., 3] = 1.0
    picture.pixels.foreach_set(px.ravel())
    picture.pack()          # as the print maps (print_maps): an unpacked picture comes back blank
    return picture, float(lies_on.min()), float(lies_on.max())


def volume_nodes(m, color):
    """The node tree of a volume material m that scatters light of colour color and swallows nothing it does not
    scatter, and a function that adds a Math node to it: (operation, first input, second input), each input a
    number or a node's output."""
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    vol = nt.nodes.new("ShaderNodeVolumeScatter")
    vol.inputs["Color"].default_value = (*color, 1)
    vol.inputs["Anisotropy"].default_value = 0.3
    nt.links.new(vol.outputs["Volume"], nt.nodes["Material Output"].inputs["Volume"])

    def op(kind, a, b=0.0):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = kind
        for k, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                nt.links.new(v, n.inputs[k])
        return n.outputs[0]
    return nt, vol, op


def volume_box(name, center, size):
    """A box of the Atmosphere collection that a volume fills: a cube of size one, scaled, so that its own
    coordinates run from -0.5 to 0.5 across it."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = center
    ob.scale = size
    coll("Atmosphere").objects.link(ob)
    return ob


def billows(nt, size, grain):
    """A noise for a box of this size, laid out in metres rather than in parts of the box: billows grain metres
    across, along and up (a Noise Texture node fed by the box's own coordinates through a Mapping node, which
    export_unity.haze_noise samples as it is)."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    metres = nt.nodes.new("ShaderNodeMapping")
    metres.inputs["Scale"].default_value = [s / g for s, g in zip(size, grain)]
    nt.links.new(tc.outputs["Object"], metres.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.0
    nt.links.new(metres.outputs["Vector"], nz.inputs["Vector"])
    return tc, nz


def mist_box(name, center, size, density):
    """A bank of mist low over the water: a box, thickest at its foot and thinning out evenly to its top, broken
    into billows MIST_GRAIN metres across, and thinning out to nothing towards its four sides (MIST_EDGE)."""
    ob = volume_box(name, center, size)
    m = bpy.data.materials.new(name + "Mat")
    nt, vol, op = volume_nodes(m, MIST_COLOR)
    tc, nz = billows(nt, size, MIST_GRAIN)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    # thinning out with height, from all of it at the foot of the box (-0.5) to none at its top (0.5)
    fade = op("SUBTRACT", 0.5, sep.outputs["Z"])
    # pulled apart into thick billows and thin gaps, keeping its mean
    split = nt.nodes.new("ShaderNodeMapRange")
    split.interpolation_type = "SMOOTHSTEP"
    split.inputs["From Min"].default_value = 0.37
    split.inputs["From Max"].default_value = 0.63
    nt.links.new(nz.outputs["Fac"], split.inputs["Value"])
    # metres in from the nearest side, moved in and out by a broad noise of its own
    inside = None
    for axis, length in (("X", size[0]), ("Y", size[1])):
        d = op("MULTIPLY", op("SUBTRACT", 0.5, op("ABSOLUTE", sep.outputs[axis])), length)
        inside = d if inside is None else op("MINIMUM", inside, d)
    wobble = nt.nodes.new("ShaderNodeTexNoise")
    wander = nt.nodes.new("ShaderNodeMapping")
    wander.inputs["Scale"].default_value = (size[0] / (3 * MIST_EDGE), size[1] / (3 * MIST_EDGE), 0.0)
    nt.links.new(tc.outputs["Object"], wander.inputs["Vector"])
    nt.links.new(wander.outputs["Vector"], wobble.inputs["Vector"])
    wobble.inputs["Scale"].default_value = 1.0
    edge = nt.nodes.new("ShaderNodeMapRange")
    edge.interpolation_type = "SMOOTHSTEP"
    edge.inputs["From Min"].default_value = 0.0
    edge.inputs["From Max"].default_value = MIST_EDGE
    nt.links.new(op("ADD", inside, op("MULTIPLY", op("SUBTRACT", wobble.outputs["Fac"], 0.5), 2 * MIST_EDGE)),
                 edge.inputs["Value"])
    dens = op("MULTIPLY", op("MULTIPLY", op("MULTIPLY", fade, split.outputs["Result"]), edge.outputs["Result"]), density)
    nt.links.new(dens, vol.inputs["Density"])
    ob.data.materials.append(m)
    return ob


def build_haze():
    """The haze (see HAZE_DENSITY): one box over the terrain's whole square, from below its lowest ground to
    HAZE_HEIGHT above its highest, and the haze map that lays it on the ground."""
    lo, hi = Vector((1e9, 1e9)), Vector((-1e9, -1e9))
    for ob in terrain_objects():
        for corner in ob.bound_box:
            p = ob.matrix_world @ Vector(corner)
            lo.x, lo.y = min(lo.x, p.x), min(lo.y, p.y)
            hi.x, hi.y = max(hi.x, p.x), max(hi.y, p.y)
    picture, low, high = haze_map(lo.x, hi.x, lo.y, hi.y)
    z0, z1 = low - 1.0, high + HAZE_HEIGHT + 1.0
    size = (hi.x - lo.x, hi.y - lo.y, z1 - z0)
    ob = volume_box("DistanceHaze", ((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (z0 + z1) / 2), size)
    m = bpy.data.materials.new("DistanceHazeMat")
    nt, vol, op = volume_nodes(m, HAZE_COLOR)
    tc, nz = billows(nt, size, HAZE_GRAIN)
    # the map lies over the box's floor: its own coordinates, from -0.5 to 0.5, are the map's from 0 to 1
    onto = nt.nodes.new("ShaderNodeMapping")
    onto.inputs["Location"].default_value = (0.5, 0.5, 0.0)
    nt.links.new(tc.outputs["Object"], onto.inputs["Vector"])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = picture
    tex.extension = "EXTEND"
    tex.interpolation = "Linear"
    nt.links.new(onto.outputs["Vector"], tex.inputs["Vector"])
    rgb = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex.outputs["Color"], rgb.inputs["Color"])
    # how high above what it lies on, and the share of the haze there
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])
    fade = nt.nodes.new("ShaderNodeMapRange")
    fade.inputs["From Min"].default_value = 0.0
    fade.inputs["From Max"].default_value = HAZE_HEIGHT
    fade.inputs["To Min"].default_value = 1.0
    fade.inputs["To Max"].default_value = 0.0
    nt.links.new(op("SUBTRACT", sep.outputs["Z"], rgb.outputs["Red"]), fade.inputs["Value"])
    dens = op("MULTIPLY", op("MULTIPLY", op("MULTIPLY", fade.outputs["Result"], rgb.outputs["Green"]),
                             nz.outputs["Fac"]), HAZE_DENSITY)
    nt.links.new(dens, vol.inputs["Density"])
    ob.data.materials.append(m)
    return ob


def build_mist():
    """Low mist over the water, and the haze over the whole valley."""
    mist_box("RiverMist", MIST_CENTER, MIST_SIZE, MIST_DENSITY)
    mist_box("PoolMist", POOL_MIST_CENTER, POOL_MIST_SIZE, POOL_MIST_DENSITY)
    build_haze()


# ============================================================== world, camera, render
STONE_AT = (-2.6, 3.95)
# The placement frame: the hero camera as it stood while the scene was matched to the reference shot (dream-loop
# rounds 1-50). Much of the scene is placed where that shot shows it: a place in its picture (fx across from the
# left edge, fy down from the top) and a height or a distance give a point in the world (frame_point,
# frame_point_at, frame_ray, to_frame, cam_place), and some things are turned towards its eye. It is frozen here,
# apart from the render camera, so the camera can stand anywhere (views.json, setup_camera) and the world stays
# where it is. Nothing but placement uses it; the render camera never does.
PLACE_XY = (0.7, -4.3)
PLACE_H = 2.5
PLACE_PITCH_DOWN = 9.6
PLACE_YAW_RIGHT = 6.0
PLACE_LENS = 24.0
PLACE_SENSOR = 36.0
_EYE = []


def cam_place(angle_right_deg, dist):
    """World XY of a point seen angle_right_deg to the right of the placement frame's axis at a horizontal
    distance from its eye."""
    a = math.radians(PLACE_YAW_RIGHT + angle_right_deg)
    return PLACE_XY[0] + math.sin(a) * dist, PLACE_XY[1] + math.cos(a) * dist


def frame_ray(fx, fy):
    """The placement frame's eye and the direction it looks in at a place in its picture. fx runs from 0
    at the left edge to 1 at the right, fy from 0 at the top to 1 at the bottom."""
    if not _EYE:
        _EYE.append(Vector((PLACE_XY[0], PLACE_XY[1], ground_height(*PLACE_XY) + PLACE_H)))
    yaw = math.radians(PLACE_YAW_RIGHT)
    pitch = math.radians(PLACE_PITCH_DOWN)
    fwd = Vector((math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)))
    right = Vector((math.cos(yaw), -math.sin(yaw), 0.0))
    up = right.cross(fwd)
    d = fwd + right * ((fx - 0.5) * PLACE_SENSOR / PLACE_LENS) + up * ((0.5 - fy) * PLACE_SENSOR * 9 / 16 / PLACE_LENS)
    return _EYE[0], d.normalized()


def to_frame(p):
    """Where a world point shows in the placement frame's picture: (fx, fy, metres along the view)."""
    eye, _ = frame_ray(0.5, 0.5)
    yaw = math.radians(PLACE_YAW_RIGHT)
    pitch = math.radians(PLACE_PITCH_DOWN)
    fwd = Vector((math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)))
    right = Vector((math.cos(yaw), -math.sin(yaw), 0.0))
    up = right.cross(fwd)
    d = Vector(p) - eye
    z = d.dot(fwd)
    if z <= 1e-6:
        return 0.5, 0.5, z
    return (0.5 + d.dot(right) / z * PLACE_LENS / PLACE_SENSOR, 0.5 - d.dot(up) / z * PLACE_LENS / (PLACE_SENSOR * 9 / 16), z)


def frame_point(fx, fy, z):
    """The world point at height z that the placement frame sees at (fx, fy) of its picture. This puts things
    where the reference shot shows them."""
    eye, d = frame_ray(fx, fy)
    return eye + d * ((z - eye.z) / d.z)


def frame_point_at(fx, fy, dist):
    """The world point seen at (fx, fy) of the placement frame's picture at a horizontal distance from its eye."""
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


LANTERN_COLOR = (1.0, 0.33, 0.05)    # a candle flame through old glass: warm, but white enough to show the snow
LANTERN_POWER = 2400.0      # watts: the pool round the stone's foot reaches the woodpile and the wanderer's cloak
LANTERN_RADIUS = 0.09       # the glass barrel lights up all round, so its shadows are soft
LANTERN_FADE = (6.0, 10.0)  # metres over which its light fades out, as a game light ends at its range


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
    # moonlight: cool and very soft, from the moon itself (MOON_AZ, MOON_EL), low in the sky ahead of the hero
    # camera. Most of the light is the sky's own (the ambient fill); this only gives the snow its relief. Coming
    # in so low it lights level snow at a slant, so it is stronger and softer than it was when it came from higher
    # up (38 degrees), which keeps the snow about as bright in the hero shot and the village approach
    sd = bpy.data.lights.new("Moonlight", "SUN")
    sd.energy = 1.2
    sd.color = (0.5, 0.6, 1.0)
    sd.angle = math.radians(30)
    so = bpy.data.objects.new("Moonlight", sd)
    # it rakes towards the camera, so the walls that face the ford are left to the lamps
    so.rotation_euler = (math.radians(MOON_EL - 90.0), 0, math.radians(-MOON_AZ))
    coll("Lights").objects.link(so)
    LAYOUT["lights"].append(dict(name="Moonlight", kind="sun", energy=sd.energy, color=list(sd.color),
                                 rot=list(so.rotation_euler)))
    so.visible_glossy = False  # no hard sun glints in the river
    # the lantern: one lamp, where the flame burns inside the glass, and nothing else stands in for it. It lights
    # whatever it reaches the same way from every side: the carved face of the stone close beside it, the pool of
    # trodden snow round the stone's foot, the woodpile and the fence, and the wanderer, who throws a long shadow
    # away from it. Its light fades out between 6 and 10 m (LANTERN_FADE), as the Unity light ends at its range
    lamp = point_light("LanternLight", lantern_light, LANTERN_POWER, LANTERN_COLOR, LANTERN_RADIUS)
    lamp.visible_camera = False     # the camera sees the flame and the glowing glass, not a ball of light
    limit_range(lamp, *LANTERN_FADE)
    # the lantern's own iron and glass are not lit by the lamp inside it: at a hand's breadth that light would
    # burn them out to a white ball. They show by the flame and the glow of the glass alone. They cast no shadow
    # in it either (build_lantern), and Unity leaves them out of the light's culling mask, which does the same
    unlit = bpy.data.collections.new("LanternUnlit")
    unlit.objects.link(bpy.data.objects["Lantern"])
    for item in unlit.collection_objects:
        item.light_linking.link_state = "EXCLUDE"
    lamp.light_linking.receiver_collection = unlit


# ============================================================== the render camera and its views
# The named views of views.json are set up by views_common.py, which the view tools share (render_views.py and
# tricount.py, on the saved scene), so a view shows the same whether this script renders it or they do: where the
# camera stands, where the wanderer stands, and the falling snow round the camera (views_common.Stage, and
# views_common.snowfall_mesh for the snow). A "gN" height is N metres above what one stands on there
# (views_common.stand_height), found in the scene as built.
_GROUND = []


def view_pose(name):
    """The pose of a named view of views.json (views_common.view_pose)."""
    if not _GROUND:
        _GROUND.append(views_common.Ground(SCENE))
    return views_common.view_pose(name, VIEWS["views"][name], _GROUND[0])


def setup_camera():
    """The render camera, standing where the regression view (views.json: the old hero shot) puts it. LAYOUT keeps
    that pose for the Unity builder whatever view is rendered, and export_unity.py, which renders no view, sends
    it to Unity as the scene camera. A views_common.Stage then moves the camera to the view to render."""
    cd = bpy.data.cameras.new("PlayerCam")
    co = bpy.data.objects.new("PlayerCam", cd)
    views_common.pose_camera(co, view_pose(VIEWS["regression"]))
    SCENE.collection.objects.link(co)
    SCENE.camera = co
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


# ============================================================== blockers
# What is there only for Unity's physics and never seen: the objects of the Blockers collection, hidden from
# rendering here, and exported as colliders with nothing to draw (export_unity.py).
# The deep water: walls along the line where the river bed falls to DEEP_WATER below the water's surface, round
# the river, the lake and the creek, so that the player wades in the shallows and is stopped where it deepens. The
# riffle under the ford band is shallow from bank to bank, so the walls leave it open: the river is crossed there
# and nowhere else. Unity puts them on a layer that the follow cameras' rays leave out ("unity_layer").
DEEP_WATER = 0.5                    # water deeper than this blocks (walkcheck.py's DEEP)
BLOCKER_CELL = 0.5                  # the grid the walls follow the bed on, in metres
BLOCKER_WALL = (-1.2, 2.2, 0.1)     # the height of the walls' feet and tops, and half their thickness
IGNORE_RAYCAST = 2                  # Unity's built-in layer that rays leave out by default


def douglas_peucker(points, tol):
    """The points of a line that keep its shape to within tol metres."""
    if len(points) < 3:
        return list(points)
    (ax, ay), (bx, by) = points[0], points[-1]
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    far, worst = 0, -1.0
    for k in range(1, len(points) - 1):
        px, py = points[k]
        d = abs(dy * (px - ax) - dx * (py - ay)) / length if length > 1e-9 else math.hypot(px - ax, py - ay)
        if d > worst:
            far, worst = k, d
    if worst <= tol:
        return [points[0], points[-1]]
    return douglas_peucker(points[:far + 1], tol)[:-1] + douglas_peucker(points[far:], tol)


def deep_water_lines():
    """The lines along which the river bed (ground_height) falls to DEEP_WATER below the water, traced over the
    stretch that build_water covers: [(points, closed)]. Traced on a coarse grid of WATER_CELL first, and on a grid
    of BLOCKER_CELL in the cells the line can pass through (marching squares)."""
    level = WATER_LEVEL - DEEP_WATER
    c, f = WATER_CELL, BLOCKER_CELL
    x_lo, x_hi, y_lo, y_hi = -96.0, SKIRT_X[-1] - 4.0, -140.0, 70.0
    nx, ny = int((x_hi - x_lo) / c), int((y_hi - y_lo) / c)
    k = int(round(c / f))
    coarse = [[ground_height(x_lo + i * c, y_lo + j * c) - level for i in range(nx + 1)] for j in range(ny + 1)]
    values = {}

    def value(i, j):
        if (i, j) not in values:
            values[(i, j)] = ground_height(x_lo + i * f, y_lo + j * f) - level
        return values[(i, j)]

    def where(edge):
        kind, i, j = edge
        i2, j2 = (i + 1, j) if kind == "h" else (i, j + 1)
        a, b = value(i, j), value(i2, j2)
        t = a / (a - b)
        return (x_lo + (i + (i2 - i) * t) * f, y_lo + (j + (j2 - j) * t) * f)

    links = {}
    # the bed's slope is under 1.2 m a metre everywhere the line runs, so a cell whose corners all lie more than
    # 1.7 m above or below it is wholly dry or wholly deep
    for cj in range(ny):
        for ci in range(nx):
            corners = (coarse[cj][ci], coarse[cj][ci + 1], coarse[cj + 1][ci], coarse[cj + 1][ci + 1])
            if min(corners) > 1.7 or max(corners) < -1.7:
                continue
            for j in range(cj * k, cj * k + k):
                for i in range(ci * k, ci * k + k):
                    v = (value(i, j), value(i + 1, j), value(i + 1, j + 1), value(i, j + 1))
                    inside = [q < 0.0 for q in v]
                    if all(inside) or not any(inside):
                        continue
                    # the cell's edges, counter-clockwise from its bottom: where the line crosses each
                    sides = (("h", i, j), ("v", i + 1, j), ("h", i, j + 1), ("v", i, j))
                    cut = [s for n, s in enumerate(sides) if inside[n] != inside[(n + 1) % 4]]
                    if len(cut) == 4:
                        # a saddle: the middle of the cell decides which corners the deep water joins
                        if (sum(v) < 0.0) == inside[0]:
                            pairs = ((cut[0], cut[1]), (cut[2], cut[3]))
                        else:
                            pairs = ((cut[0], cut[3]), (cut[1], cut[2]))
                    else:
                        pairs = ((cut[0], cut[1]),)
                    for a, b in pairs:
                        links.setdefault(a, []).append(b)
                        links.setdefault(b, []).append(a)
    lines = []
    seen = set()
    for start in sorted(links):
        if start in seen:
            continue
        # walk to one end of the line (or round it once), then along it to the other
        first, prev = start, None
        while True:
            nxt = [e for e in links[first] if e != prev]
            if len(links[first]) < 2 or not nxt or nxt[0] == start:
                break
            prev, first = first, nxt[0]
        chain, prev, here = [first], None, first
        seen.add(first)
        while True:
            nxt = [e for e in links[here] if e != prev and e not in seen]
            if not nxt:
                break
            prev, here = here, nxt[0]
            chain.append(here)
            seen.add(here)
        closed = len(chain) > 2 and first in links[chain[-1]]
        pts = [where(e) for e in chain]
        if closed:
            pts.append(pts[0])
        pts = douglas_peucker(pts, 0.06)
        if len(pts) >= (4 if closed else 2):          # a closed line of fewer than three corners holds no water
            lines.append((pts[:-1] if closed else pts, closed))
    return lines


def build_blockers():
    """The Blockers collection: the walls round the deep water (DeepWater), and a box standing in for each crest of
    splash ice along the near bank (IceCrest_n, the IceShards mesh itself has no collider). Hidden from rendering."""
    group = coll("Blockers")
    group.hide_render = True
    with uv_detour(5):
        b = Builder()
        foot, top, half = BLOCKER_WALL
        lines = deep_water_lines()
        for pts, closed in lines:
            n = len(pts)
            ring = []
            for i in range(n):
                # the wall's two faces stand half its thickness to either side of the line, mitred at its bends
                p = Vector((pts[i][0], pts[i][1], 0.0))
                ahead = Vector()
                if closed or i > 0:
                    ahead += (p - Vector((pts[i - 1][0], pts[i - 1][1], 0.0))).normalized()
                if closed or i < n - 1:
                    ahead += (Vector((pts[(i + 1) % n][0], pts[(i + 1) % n][1], 0.0)) - p).normalized()
                left = Vector((-ahead.y, ahead.x, 0.0))
                left = left.normalized() if left.length > 1e-6 else Vector((1.0, 0.0, 0.0))
                ring.append([b.bm.verts.new(p + left * half * s + Vector((0, 0, z))) for s in (1.0, -1.0) for z in (foot, top)])
            # each face looks out of the wall: the left one to the left of the line's direction, the right one right
            for i in range(n if closed else n - 1):
                (l0, l1, r0, r1), (m0, m1, s0, s1) = ring[i], ring[(i + 1) % n]
                b.bm.faces.new((l0, l1, m1, m0))
                b.bm.faces.new((r0, s0, s1, r1))
            if not closed:
                l0, l1, r0, r1 = ring[0]
                b.bm.faces.new((l0, r0, r1, l1))
                l0, l1, r0, r1 = ring[-1]
                b.bm.faces.new((l1, r1, r0, l0))
        wall = b.finish("DeepWater", "Blockers", smooth=False)
        wall.hide_render = True
        wall["unity_layer"] = IGNORE_RAYCAST
        wall["camera_ignores"] = True
        print("deep water walls: %d lines, %.0f m" % (len(lines), sum(
            math.dist(p, q) for pts, closed in lines for p, q in zip(pts, pts[1:] + (pts[:1] if closed else [])))))
        # the crests of splash ice: a box round each, its sides along the bank, out over the water, and upright
        b = Builder()
        b.box((0, 0, 0), (1.0, 1.0, 1.0), None)
        box = b.finish("ColliderBox", "Blockers", smooth=False)
        box.hide_render = True
        mesh = box.data
        bpy.data.objects.remove(box)
        up = Vector((0, 0, 1))
        for k, (points, along) in enumerate(ICE_CRESTS):
            out = up.cross(along)
            frame = Matrix((along, out, up)).transposed()
            local = [frame.transposed() @ p for p in points]
            lo = Vector(tuple(min(q[a] for q in local) for a in range(3)))
            hi = Vector(tuple(max(q[a] for q in local) for a in range(3)))
            ob = bpy.data.objects.new("IceCrest_%d" % (k + 1), mesh)
            ob.location = frame @ ((lo + hi) / 2)
            ob.rotation_mode = "QUATERNION"
            ob.rotation_quaternion = frame.to_quaternion()
            ob.scale = hi - lo
            ob.hide_render = True
            ob["unity_layer"] = 0
            group.objects.link(ob)


# ============================================================== ground fit
# The ground-fit report: whether the things in the Props and Village collections rest on what is under them, or
# float above it or sink into it. It only reports; nothing is moved.
#
# Most of those objects gather many loose pieces in one mesh (the wrecked bridge's logs, posts and crib, the
# stepping stones, the rocks, the ice, the shrubs, the village shore's posts, stacks and rails), so a piece is a
# connected part of the mesh, a mesh island. These objects are each built as one structure and are taken whole:
FIT_WHOLE = ("RuneStone", "Woodpile", "Fence_1", "LampPosts")        # and every house of HOUSES, and FEATURE_WHOLE
# and these hang in the air on purpose, and are listed as hanging
FIT_HANGING = ("Lantern", "VillageLampGlass")       # and FEATURE_HANGING (the features' fires)
# A piece is held up when one of its points lies within FIT_GAP metres above the ground or the river bed, or
# below them; when it is ice lying on the water; or when it touches, in its own lower part (its lowest FIT_LOW
# metres, or its lower half if that is more), another piece that is held up. Anything else floats, even when it
# touches others higher up (the crib's lowest logs touch only the logs laid across them) or when a few pieces
# lie on one another with none of them on the ground. Each such cluster is reported once, at its lowest pieces;
# what lies on them is listed as what they carry. Whether a piece would balance where it rests is not checked.
FIT_GAP = 0.08
FIT_LOW = 0.15
# A piece is sunk when more than FIT_SUNK of its height lies below the ground or the river bed, except for what
# is bedded in on purpose: rock, stone and earth, snow, ice and dry grass (by the names of their materials;
# the rocks are built half buried, the mound rises out of the snow, the clods show through it), wooden steps
# dug into a slope, and posts, stems and stakes, which stand in the ground (any piece more than twice as tall as
# it is wide).
FIT_SUNK = 0.4
FIT_BEDDED = ("Rock", "Stone", "Boulder", "Granite", "Earth", "Snow", "Ice", "Grass", "StepWood")
FIT_ROOTED = ("Shrubs",)        # objects whose stems grow out of the snow: bedded in it as well
# what floats when it lies in the water (by the names of their materials): ice, and the old bridge's logs that the
# river has carried off into the deep water below the ford
FIT_FLOATS = ("Ice", "BridgeLog")


def ground_fit_report():
    """Checks every piece of the Props and Village collections against the ground and the river bed under it (a
    ray cast against the Terrain mesh) and against the other pieces, prints what floats or sinks, and writes the
    report as JSON to --fit-report. Ice or a log that lies on the water is afloat (FIT_FLOATS), which is no fault,
    and a piece wholly under the water is listed as submerged. Returns the misfits."""
    import numpy as np
    from mathutils.bvhtree import BVHTree

    dg = bpy.context.evaluated_depsgraph_get()
    down = Vector((0.0, 0.0, -1.0))

    def world_mesh(ob):
        """The evaluated mesh of ob in world space: points, triangles, each triangle's material, edges."""
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        mw = np.array(ob.matrix_world, dtype=np.float64)
        co = co.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
        tris = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tris)
        tmat = np.empty(len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get("material_index", tmat)
        edges = np.empty(len(me.edges) * 2, np.int32)
        me.edges.foreach_get("vertices", edges)
        mats = [m.name if m else "" for m in me.materials] or [""]
        ev.to_mesh_clear()
        return co, tris.reshape(-1, 3), tmat, edges.reshape(-1, 2), mats

    def islands(n, edges):
        """A label for each point: the connected part of the mesh it belongs to."""
        parent = list(range(n))

        def root(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a, b in edges.tolist():
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[ra] = rb
        return np.unique(np.array([root(i) for i in range(n)], dtype=np.int64), return_inverse=True)[1].reshape(-1)

    tco, ttris = [], []
    for ob in terrain_objects():
        co, tris, *_ = world_mesh(ob)
        ttris.append(tris + sum(len(c) for c in tco))
        tco.append(co)
    tco, ttris = np.concatenate(tco), np.concatenate(ttris)
    terrain = BVHTree.FromPolygons(tco.tolist(), ttris.tolist())
    water = bpy.data.objects["RiverWater"]
    water_z = max((water.matrix_world @ v.co).z for v in water.data.vertices)

    def ground(x, y):
        """The height of the terrain, or of the river bed under the water, at (x, y)."""
        hit = terrain.ray_cast(Vector((x, y, 1000.0)), down)
        return hit[0].z if hit[0] is not None else ground_height(x, y)

    whole = set(FIT_WHOLE) | {h["name"] for h in HOUSES} | set(FEATURE_WHOLE)
    pieces, gco, gtris, owner = [], [], [], []
    base = 0
    for cname in ("Props", "Village"):
        for ob in coll(cname).objects:
            if ob.type != "MESH":
                continue
            co, tris, tmat, edges, mats = world_mesh(ob)
            how = ("hanging" if ob.name in FIT_HANGING or ob.name in FEATURE_HANGING
                   else ("whole" if ob.name in whole else "pieces"))
            lab = islands(len(co), edges) if how == "pieces" else np.zeros(len(co), np.int64)
            tlab = lab[tris[:, 0]] if len(tris) else np.zeros(0, np.int64)
            first = len(pieces)
            for k in range(int(lab.max()) + 1 if len(lab) else 0):
                pts = np.nonzero(lab == k)[0]
                mine = np.nonzero(tlab == k)[0]
                count = {}
                for m in tmat[mine].tolist():
                    name = mats[min(m, len(mats) - 1)]
                    count[name] = count.get(name, 0) + 1
                pieces.append(dict(ob=ob.name, coll=cname, how=how, piece=k, co=co[pts],
                                   tris=np.searchsorted(pts, tris[mine]),
                                   mat=max(count, key=count.get) if count else ""))
            gco.append(co)
            gtris.append(tris + base)
            owner.append(tlab + first)
            base += len(co)
    gco = np.concatenate(gco)
    gtris = np.concatenate(gtris)
    owner = np.concatenate(owner)
    tri_low = gco[gtris][:, :, 2].min(1)
    every = BVHTree.FromPolygons(gco.tolist(), gtris.tolist())
    span = [float(p["co"][:, 2].max() - p["co"][:, 2].min()) for p in pieces]

    def under(i, p):
        """What is under the point p of piece i: (distance down to another piece, that piece, whether p is inside
        it), passing through piece i itself; None if nothing is. p is inside the piece when the ray meets the
        piece's underside first and crosses its surface an odd number of times."""
        o = Vector(p)
        went = 0.0
        first = None
        for _ in range(500):
            loc, nrm, tri, dist = every.ray_cast(o, down, 12.0 - went)
            if loc is None:
                break
            j = int(owner[tri])
            if first is None and j != i:
                first = [went + dist, j, nrm.z < 0.0, 0]
            if first is not None:
                if went + dist > first[0] + span[first[1]] + 0.01:
                    break
                first[3] += j == first[1]
            went += dist + 1e-4
            o = loc + down * 1e-4
        if first is None:
            return None
        return first[0], first[1], first[2] and first[3] % 2 == 1

    def label(j):
        p = pieces[j]
        return p["ob"] if p["how"] != "pieces" else "%s piece %d" % (p["ob"], p["piece"])

    rows, lies_on, held_by = [], [], []
    for i, p in enumerate(pieces):
        co = p["co"]
        zmin, zmax = float(co[:, 2].min()), float(co[:, 2].max())
        height = zmax - zmin
        width = float(max(np.ptp(co[:, 0]), np.ptp(co[:, 1])))
        clear = co[:, 2] - np.array([ground(x, y) for x, y in co[:, :2].tolist()])
        low = int(np.argmin(co[:, 2]))
        band = zmin + max(FIT_LOW, 0.5 * height)
        below, above = set(), set()
        # the pieces it lies on or in: under its points, or crossing its faces (a plate on a post's top, rails
        # through a post); a crossing is as high as the higher of the two faces' lowest points
        for q in co.tolist():
            hit = under(i, q)
            if hit is not None and (hit[0] <= FIT_GAP or hit[2]):
                (below if q[2] <= band else above).add(hit[1])
        if len(p["tris"]):
            own = BVHTree.FromPolygons(co.tolist(), p["tris"].tolist())
            own_low = co[p["tris"]][:, :, 2].min(1)
            for a, b in own.overlap(every):
                j = int(owner[b])
                if j != i:
                    (below if max(own_low[a], tri_low[b]) <= band else above).add(j)
        row = dict(object=p["ob"], collection=p["coll"], taken=p["how"], piece=p["piece"] if p["how"] == "pieces" else None,
                   material=p["mat"], at=[round(float(co[:, 0].mean()), 2), round(float(co[:, 1].mean()), 2)],
                   z=[round(zmin, 3), round(zmax, 3)], lowest=[round(float(v), 3) for v in co[low]],
                   gap=round(float(clear[low]), 3), clearance=round(float(clear.min()), 3))
        if p["how"] == "hanging":
            row["status"] = "hanging"
        elif clear.min() <= FIT_GAP:
            row["status"] = "ground"
        elif any(word in p["mat"] for word in FIT_FLOATS) and zmin <= water_z + FIT_GAP and co[low][2] - clear[low] < water_z:
            row["status"] = "afloat"
        depth = max(0.0, -float(clear.min()))
        row["sunk"] = round(depth / max(height, 1e-6), 3)
        bedded = (any(word in p["mat"] for word in FIT_BEDDED) or p["ob"] in FIT_ROOTED
                  or height > 2.0 * width)
        row["sunk_fault"] = row["sunk"] > FIT_SUNK and not bedded and p["how"] != "hanging"
        if zmax < water_z and co[low][2] - clear[low] < water_z:
            row["submerged"] = True
        rows.append(row)
        lies_on.append(below)
        held_by.append(above)

    # what holds a piece up holds up what lies on it, and so on upwards
    carried = [[] for _ in rows]
    for i, below in enumerate(lies_on):
        for j in below:
            carried[j].append(i)
    todo = [i for i, r in enumerate(rows) if "status" in r]
    while todo:
        j = todo.pop()
        for i in carried[j]:
            if "status" not in rows[i]:
                rows[i]["status"] = "rests"
                rows[i]["on"] = sorted(label(k) for k in lies_on[i] if "status" in rows[k])[:4]
                todo.append(i)
    # the rest float, in clusters of pieces that lie on one another: each is reported at the pieces in it that
    # lie on nothing (or, where they all lie on one another, at its lowest piece), with what they carry
    loose = {i for i, r in enumerate(rows) if "status" not in r}
    while loose:
        cluster, todo = set(), [loose.pop()]
        while todo:
            i = todo.pop()
            cluster.add(i)
            for j in list(lies_on[i]) + carried[i]:
                if j in loose:
                    loose.discard(j)
                    todo.append(j)
        roots = [i for i in cluster if not lies_on[i]] or [min(cluster, key=lambda i: rows[i]["z"][0])]
        for i in cluster:
            r = rows[i]
            if i in roots:
                r["status"] = "floats"
                if held_by[i]:
                    r["held_from_above_by"] = sorted(label(j) for j in held_by[i])[:4]
                if len(cluster) > len(roots):
                    r["carries"] = sorted(label(j) for j in cluster if j not in roots)
            else:
                r["status"] = "on floating"
                r["on"] = sorted(label(k) for k in lies_on[i])[:4]
    for r in rows:
        r["misfit"] = r["status"] == "floats" or r["sunk_fault"]
    misfits = [r for r in rows if r["misfit"]]
    objects = []
    for cname in ("Props", "Village"):
        for ob in coll(cname).objects:
            mine = [r for r in rows if r["object"] == ob.name]
            if not mine:
                continue
            tally = {}
            for r in mine:
                tally[r["status"]] = tally.get(r["status"], 0) + 1
            objects.append(dict(object=ob.name, collection=cname, taken=mine[0]["taken"], pieces=len(mine),
                                statuses=tally, sunk=sum(r["sunk_fault"] for r in mine),
                                misfits=sum(r["misfit"] for r in mine)))
    print("ground fit: %d pieces of %d objects; %d misfits (float more than %.2f m above what is under them, or more than"
          " %d%% of their height sunk)" % (len(rows), len(objects), len(misfits), FIT_GAP, FIT_SUNK * 100))
    for o in objects:
        print("  %-14s %-6s %4d %s%s" % (o["object"], o["taken"], o["pieces"],
                                        ", ".join("%s %d" % kv for kv in sorted(o["statuses"].items())),
                                        ", sunk %d" % o["sunk"] if o["sunk"] else ""))
    for r in rows:
        if r["status"] == "hanging":
            print("  hanging: %s, its lowest point %.2f m above the ground" % (r["object"], r["gap"]))
    for r in misfits:
        what = []
        if r["status"] == "floats":
            what.append("floats %.2f m above the %s" % (r["gap"], "river bed" if r["lowest"][2] - r["gap"] < water_z else "ground"))
            if r.get("held_from_above_by"):
                what.append("held only from above by " + ", ".join(r["held_from_above_by"]))
            if r.get("carries"):
                what.append("with %d more pieces lying on it: %s" % (len(r["carries"]), ", ".join(r["carries"][:3])
                                                                    + (", ..." if len(r["carries"]) > 3 else "")))
        if r["sunk_fault"]:
            what.append("%d%% of its height below the ground" % round(r["sunk"] * 100))
        print("  MISFIT %s%s (%s) at (%.2f, %.2f), z %.2f..%.2f: %s" % (
            r["object"], "" if r["piece"] is None else " piece %d" % r["piece"], r["material"], r["at"][0], r["at"][1],
            r["z"][0], r["z"][1], "; ".join(what)))
    afloat = [r for r in rows if r["status"] == "afloat"]
    under_water = [r for r in rows if r.get("submerged")]
    if afloat:
        print("  afloat (ice or a log on the water, no fault): %d pieces" % len(afloat))
    if under_water:
        print("  submerged (wholly under the water): %d pieces, %s" % (
            len(under_water), ", ".join(sorted({"%s (%s)" % (r["object"], r["material"]) for r in under_water}))))
    if ARGS.fit_report:
        with open(ARGS.fit_report, "w") as fh:
            json.dump(dict(about="Ground fit of the Props and Village collections (build_scene.py ground_fit_report)",
                           float_gap=FIT_GAP, low_part=FIT_LOW, sunk_share=FIT_SUNK, bedded=list(FIT_BEDDED),
                           water_z=round(water_z, 3), objects=objects, misfits=misfits,
                           hanging=[r for r in rows if r["status"] == "hanging"], afloat=afloat, submerged=under_water,
                           pieces=rows), fh, indent=1)
    return misfits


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
    # its front faces the placement frame's eye, where the hero camera stood
    stone.rotation_euler = (0, 0, math.atan2(-(sx - PLACE_XY[0]), sy - PLACE_XY[1]))
    # the arm comes out of the top coil of the carving and reaches forward, so the lantern lights the carved face
    lantern, lpos = build_lantern((0.29, -0.215, 2.32), (0.71, -0.47, 2.32))
    lantern.parent = stone
    lantern_world = stone.matrix_world @ lpos
    bpy.context.view_layer.update()
    lantern_world = stone.matrix_world @ lpos
    # the woodpile fills the bottom left corner of the hero shot. Its cut ends face the camera, and the stack
    # runs from beyond the left edge of the picture away to the right, ending below the stone. It is a low
    # stack, five rows of pieces as thick as the reference's, so its cap tops out as low in the picture
    far_end = Vector((-1.828, 1.798))
    along = Vector((0.556, 0.831))
    cols, r = 14, 0.085
    near_end = far_end - along * (cols * 2 * r)
    wp = build_woodpile((0, 0, 0), rows=5, cols=cols, r=r)
    wp.location = (near_end.x, near_end.y, ground_height(-2.3, 1.0) - 0.03)
    wp.rotation_euler = (0, 0, math.atan2(along.y, along.x))
    # the rail fence behind it comes in from the left and ends behind the stone
    fence = [Vector((-4.67, 4.33)) + Vector((0.7226, 0.6912)) * s for s in (-3.5, -1.7, 0.1, 1.9)]
    # six rails of grey, weathered poles, askew, and a few patches of snow on the upper ones
    build_fence([(p.x, p.y, ground_height(p.x, p.y)) for p in fence], height=1.0, seed=1, rails=(0.1, 0.26, 0.42, 0.58, 0.74, 0.9),
                post=1.25, snow=(0.07, 0.03), thick=0.075, wood="oldlog")
    # the causeway of the ford, from the near bank to the crib of the wrecked bridge, and on from the far end of its
    # deck to the village spit
    build_stepping_stones(ford_stones(), far_stones())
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
    build_blockers()
    rocks = []
    # down the bank, behind the camera: round boulders bedded in the ground, their middles 0.3 of their size above it
    for x, y, sz in ((4.9, -2.3, 0.55), (6.3, -6.6, 0.7), (9.2, -12.3, 0.6)):
        rocks.append((x, y, ground_height(x, y) + 0.3 * sz, sz))
    # a dark boulder in the current below the stepping stones, standing on the river bed
    q = frame_point(0.607, 0.612, -0.05)
    rocks.append((q.x, q.y, ground_height(q.x, q.y) + 0.55 * 0.42, 0.42))
    # low rocks on the near bank, by the ice (bottom right of the shot), bedded as those down the bank, and small
    # stones by the stone, sunk a quarter of their size
    for x, y, sz in ((2.44, -0.08, 0.34), (2.03, 0.95, 0.25), (1.81, -0.14, 0.16), (1.93, -0.3, 0.09), (2.2, 0.55, 0.07),
                     (3.6, -0.56, 0.1), (-2.11, 3.17, 0.2), (-1.44, 3.23, 0.17), (-1.81, 2.91, 0.12)):
        rocks.append((x, y, ground_height(x, y) + sz * (0.3 if sz >= 0.25 else -0.25), sz))
    build_rocks(rocks)
    build_snow_mound()
    build_shrubs()
    build_clods()
    px, py = 0.03, 0.62                     # where the reference shot shows the wanderer's feet
    build_character((px, py, ground_height(px, py) - 0.02), math.radians(14))
    # its own place, where it stands in a view that names no player (views_common.place_wanderer)
    wanderer = bpy.data.objects["Wanderer"]
    wanderer["home"] = list(wanderer.location) + list(wanderer.rotation_euler)
    LAYOUT["player"] = dict(pos=[px, py, ground_height(px, py)], yaw=math.radians(14))
    build_village_shore()
    smoke = build_village()
    with uv_detour(7):
        smoke += build_zone_features()
    build_smoke(smoke)
    build_lamp_posts()
    build_lamp_glass()          # once every lantern of the village has handed in its glass
    build_paths()
    # Spruce_Tall is the slender spire of the woodland: a narrow crown, but full, its whorls set apart in layers
    # (a crown as thin as a mast left it a bare pole at forty metres); its boughs bend in three quads, not four, so
    # that it costs fewer triangles than the mast did
    protos = [build_spruce("Spruce_A", 18, seed=1), build_spruce("Spruce_B", 18, seed=2),
              build_spruce("Spruce_C", 18, seed=3, lod=0.8),
              build_spruce("Spruce_Tall", 18, seed=4, narrow=0.62, start=1.9, lod=1.4, tiers=1.5, segs=3),
              build_spruce("Spruce_Near", 18, seed=5, lod=1.3, narrow=0.8, start=1.5, skirt=2.6, needles="needlesnear",
                           trunk=0.6),
              # the tall spruce on the near left: a slim trunk, bare for its first few metres, and short snowy boughs
              # in tiers, its crown narrowing fast above the lowest ones
              build_edge_spruce("Spruce_Slim", 18, seed=6, taper=0.3),
              # the forest beyond the water, some trees laden with snow and some nearly bare of it, as in the reference
              build_far_spruce("Spruce_Far_A", 18, seed=11), build_far_spruce("Spruce_Far_B", 18, seed=12, snow=0.4),
              build_far_spruce("Spruce_Far_C", 18, seed=13, boughs=14, snow=0.9),
              # old giants of the far forest: full crowns, as broad as the reference's, with their tiers close
              # enough that no sky shows between them
              build_far_spruce("Spruce_Far_Broad", 18, seed=14, narrow=1.9, boughs=20, snow=0.5, spacing=0.55),
              # the stunted far trees of the fen and the high slopes: as broad, with fewer boughs, as those trees
              # show only a few pixels wide
              build_far_spruce("Spruce_Far_Low", 18, seed=15, narrow=1.9, boughs=12, snow=0.6, spacing=0.8)]
    # the young spruces at the forest's edges, built at their own height so their boughs stay bushy: built
    # apart from the UV offsets' sequence, so every object after them keeps its tile versions
    seq = _UV_SEQ[0]
    protos.append(build_spruce("Spruce_Young", PROTO_HEIGHT["Spruce_Young"], seed=7, lod=0.7, start=0.3,
                               needles="needlesnear"))
    _UV_SEQ[0] = seq
    for i, p in enumerate(protos):
        p.location = (0, -500 - i * 20, 0)  # prototypes parked out of view
    place_forest(protos)
    build_crags()           # after the forest, whose trunks the blocks keep clear of
    # The prototypes stand parked far to the south, where views other than the hero shot see them on the
    # horizon, so they are hidden from rendering. The forest's trees are objects of their own that share the
    # prototypes' meshes, so they still show, and export_unity.py skips this collection and exports those meshes
    # with the trees (it shows the prototypes again only for its ambient measurement, ambient_shares).
    coll("TreeProtos").hide_render = True
    for ob in coll("TreeProtos").objects:
        ob.hide_render = True
    build_mountains()
    build_far_hills()
    build_moon()
    build_mist()
    build_tree_lods()
    setup_lights(lantern_world)
    cam = setup_camera()
    follow_camera(cam)      # the moon keeps its place in the sky, whichever view renders
    # the first view to render (by default the regression view, the old hero shot): the camera, the wanderer and
    # the falling snow round the camera. --save keeps the scene as it is set up for this view
    stage = views_common.Stage(SCENE)
    stage.apply(view_pose(VIEW_NAMES[0]))
    setup_render()
    misfits = ground_fit_report()
    faults = village_spacing() + zone_clearance()
    if ARGS.fit_report:
        with open(ARGS.fit_report) as fh:
            report = json.load(fh)
        report.update(spacing_and_clearance=faults, checks=CHECKS)
        with open(ARGS.fit_report, "w") as fh:
            json.dump(report, fh, indent=1)
    if ARGS.layout:
        with open(ARGS.layout, "w") as fh:
            json.dump(dict(layout=LAYOUT, materials=MATSPEC), fh, indent=1)
    if ARGS.save:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(ARGS.save))
    for i, name in enumerate(VIEW_NAMES):
        if i:
            stage.apply(view_pose(name))
        if ARGS.plan:
            cam.data.type = "ORTHO"
            cam.data.ortho_scale = 70
            cam.location = (2, 25, 150)
            cam.rotation_euler = (0, 0, 0)
            for n in ("Atmosphere", "Forest"):
                coll(n).hide_render = True
            SCENE.cycles.samples = 8
        if ARGS.render:
            SCENE.render.filepath = os.path.abspath(ARGS.render.replace("{name}", name))
            bpy.ops.render.render(write_still=True)
    if ARGS.strict and (misfits or faults):
        print("--strict: the ground-fit report lists %d misfits, the spacing and clearance checks %d faults"
              % (len(misfits), len(faults)))
        sys.exit(1)


if __name__ == "__main__":     # summer/build_summer.py imports this file for the land and the views
    main()
