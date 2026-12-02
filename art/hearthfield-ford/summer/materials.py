"""Summer materials. They take the winter builder's material slots (build_scene.M), so the land it builds (ground,
water, lanes, mountains) comes out in summer, and add the summer's own (bark, leaves)."""
import os

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "textures")
MATS = {}


def _image(path, color=True):
    img = bpy.data.images.load(path, check_existing=True)
    if not color:
        img.colorspace_settings.name = "Non-Color"
    return img


class Nodes:
    """A small helper over a material's node tree."""

    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.nt = self.mat.node_tree
        self.bsdf = self.nt.nodes["Principled BSDF"]
        self._geo = None
        self._uv = None

    def new(self, kind, **inputs):
        n = self.nt.nodes.new(kind)
        for k, v in inputs.items():
            n.inputs[k].default_value = v
        return n

    def link(self, a, b):
        self.nt.links.new(a, b)

    def world(self, size):
        """World position scaled so that one texture repeat spans size metres."""
        if self._geo is None:
            self._geo = self.nt.nodes.new("ShaderNodeNewGeometry")
        mp = self.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1.0 / size,) * 3
        self.link(self._geo.outputs["Position"], mp.inputs["Vector"])
        return mp.outputs["Vector"]

    def uv(self):
        if self._uv is None:
            self._uv = self.nt.nodes.new("ShaderNodeUVMap")
        return self._uv.outputs["UV"]

    def tex(self, name, vector, color=True, alpha=False):
        t = self.nt.nodes.new("ShaderNodeTexImage")
        t.image = _image(name if os.path.isabs(name) else os.path.join(TEX, name), color)
        self.link(vector, t.inputs["Vector"])
        return t

    def mix(self, a, b, fac, blend="MIX"):
        m = self.nt.nodes.new("ShaderNodeMix")
        m.data_type = "RGBA"
        m.blend_type = blend
        for sock, v in ((m.inputs["Factor"], fac), (m.inputs[6], a), (m.inputs[7], b)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            elif isinstance(v, tuple):
                sock.default_value = v if len(v) == 4 else (*v, 1.0)
            else:
                self.link(v, sock)
        return m.outputs[2]

    def noise(self, scale, detail=3.0, vector=None):
        n = self.new("ShaderNodeTexNoise", Scale=scale, Detail=detail)
        if vector is None:
            if self._geo is None:
                self._geo = self.nt.nodes.new("ShaderNodeNewGeometry")
            vector = self._geo.outputs["Position"]
        self.link(vector, n.inputs["Vector"])
        return n.outputs["Fac"]

    def ramp(self, fac, stops):
        r = self.nt.nodes.new("ShaderNodeValToRGB")
        els = r.color_ramp.elements
        while len(els) < len(stops):
            els.new(0.5)
        for el, (pos, col) in zip(els, stops):
            el.position = pos
            el.color = (*col, 1.0)
        self.link(fac, r.inputs["Fac"])
        return r.outputs["Color"]

    def finish(self, base, rough=0.85, spec=0.3):
        self.link(base, self.bsdf.inputs["Base Color"])
        self.bsdf.inputs["Roughness"].default_value = rough
        self.bsdf.inputs["Specular IOR Level"].default_value = spec
        return self.mat


def srgb(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


def grass():
    """The meadow: the painted grass at two scales, broad patches lighter and yellower or darker over tens of
    metres, and the bare earth of the lanes where the terrain's "earth" attribute says so."""
    n = Nodes("SummerGrass")
    a = n.tex("grass_albedo.png", n.world(4.0)).outputs["Color"]
    b = n.tex("grass_albedo.png", n.world(13.0)).outputs["Color"]
    base = n.mix(a, b, 0.4)
    patches = n.ramp(n.noise(0.03, 4.0), [(0.3, (0.82, 0.84, 0.52)), (0.5, (1.1, 1.02, 0.6)), (0.72, (1.32, 1.12, 0.52))])
    base = n.mix(base, patches, 1.0, "MULTIPLY")
    earth = n.new("ShaderNodeAttribute")
    earth.attribute_name = "earth"
    dirt = n.mix(n.tex("path_albedo.png", n.world(3.0)).outputs["Color"], PATH_WARM[1], 1.0, "MULTIPLY")
    worn = n.new("ShaderNodeMath", Value=1.6)
    worn.operation = "MULTIPLY"
    n.link(earth.outputs["Fac"], worn.inputs[0])
    worn.use_clamp = True
    base = n.mix(base, dirt, worn.outputs[0])
    base = n.mix(base, fields(n), field_mask(n))
    return n.finish(base, rough=0.92, spec=0.25)


VILLAGE = (16.0, 42.0)          # the middle of the village; farmland starts FIELDS_FROM metres out
FIELDS_FROM = (75.0, 130.0)


def field_mask(n):
    """0 in the village and its meadows, rising to 1 where the farmland begins."""
    if n._geo is None:
        n._geo = n.nt.nodes.new("ShaderNodeNewGeometry")
    sub = n.new("ShaderNodeVectorMath")
    sub.operation = "DISTANCE"
    sub.inputs[1].default_value = (VILLAGE[0], VILLAGE[1], 0.0)
    flat = n.new("ShaderNodeVectorMath")
    flat.operation = "MULTIPLY"
    flat.inputs[1].default_value = (1.0, 1.0, 0.0)
    n.link(n._geo.outputs["Position"], flat.inputs[0])
    n.link(flat.outputs[0], sub.inputs[0])
    m = n.new("ShaderNodeMapRange")
    m.inputs["From Min"].default_value, m.inputs["From Max"].default_value = FIELDS_FROM
    m.interpolation_type = "SMOOTHSTEP"
    n.link(sub.outputs["Value"], m.inputs["Value"])
    return m.outputs["Result"]


def fields(n):
    """Farmland as the target shows it on the far slopes: a patchwork of wheat, hay and greens, each field a cell
    of about 45 m, with dark hedgerows along their edges."""
    if n._geo is None:
        n._geo = n.nt.nodes.new("ShaderNodeNewGeometry")
    vor = n.new("ShaderNodeTexVoronoi", Scale=1.0 / 45.0, Randomness=0.85)
    vor.voronoi_dimensions = "2D"
    n.link(n._geo.outputs["Position"], vor.inputs["Vector"])
    pick = n.new("ShaderNodeSeparateColor")
    n.link(vor.outputs["Color"], pick.inputs["Color"])
    crop = n.ramp(pick.outputs["Red"], [(0.0, srgb("#E2BE5E")), (0.28, srgb("#E2BE5E")), (0.29, srgb("#A9C25A")),
                                        (0.52, srgb("#A9C25A")), (0.53, srgb("#7FA548")), (0.78, srgb("#7FA548")),
                                        (0.79, srgb("#C9C26A")), (0.9, srgb("#C9C26A")), (0.91, srgb("#5E8A3A"))])
    # furrows and mown rows: faint bands 4 m apart
    rows = n.new("ShaderNodeTexWave", Scale=0.25, Distortion=0.0)
    rows.wave_type = "BANDS"
    n.link(n._geo.outputs["Position"], rows.inputs["Vector"])
    faint = n.new("ShaderNodeMath", Value=0.22)
    faint.operation = "MULTIPLY"
    n.link(rows.outputs["Fac"], faint.inputs[0])
    faint.inputs[1].default_value = 0.22
    stripe = n.mix(crop, (0.86, 0.84, 0.76), faint.outputs[0], "MULTIPLY")
    edge = n.new("ShaderNodeTexVoronoi", Scale=1.0 / 45.0, Randomness=0.85)
    edge.voronoi_dimensions = "2D"
    edge.feature = "DISTANCE_TO_EDGE"
    n.link(n._geo.outputs["Position"], edge.inputs["Vector"])
    hedge = n.new("ShaderNodeMapRange")
    hedge.inputs["From Min"].default_value = 0.012
    hedge.inputs["From Max"].default_value = 0.03
    hedge.inputs["To Min"].default_value = 1.0
    hedge.inputs["To Max"].default_value = 0.0
    n.link(edge.outputs["Distance"], hedge.inputs["Value"])
    return n.mix(stripe, srgb("#3B6127"), hedge.outputs["Result"])


PATH_WARM = ((1.12, 0.82, 0.52), (1.32, 0.96, 0.6))     # the earth's tint, in its darker and lighter patches


def path_earth():
    n = Nodes("SummerPath")
    a = n.tex("path_albedo.png", n.world(3.0)).outputs["Color"]
    var = n.ramp(n.noise(0.15, 3.0), [(0.35, PATH_WARM[0]), (0.65, PATH_WARM[1])])
    return n.finish(n.mix(a, var, 1.0, "MULTIPLY"), rough=0.95, spec=0.2)


def rock(name="SummerRock", tint="#B8AE9C"):
    n = Nodes(name)
    a = n.tex("/".join((os.path.dirname(HERE), "textures", "astra_granite_albedo.png")), n.world(3.0)).outputs["Color"]
    gray = n.new("ShaderNodeRGBToBW")
    n.link(a, gray.inputs["Color"])
    col = n.mix(srgb(tint), gray.outputs["Val"], 0.55, "OVERLAY")
    moss = n.ramp(n.noise(0.4, 4.0), [(0.55, (1, 1, 1)), (0.68, (0.55, 0.75, 0.38))])
    return n.finish(n.mix(col, moss, 1.0, "MULTIPLY"), rough=0.88, spec=0.3)


def water():
    """The lake: a clear dark blue that the sky lights up, with small ripples."""
    n = Nodes("SummerWater")
    n.bsdf.inputs["IOR"].default_value = 1.33
    nm = n.new("ShaderNodeNormalMap", Strength=0.4)
    t = n.tex(os.path.join(os.path.dirname(HERE), "textures", "water_normal.png"), n.world(6.0), color=False)
    n.link(t.outputs["Color"], nm.inputs["Color"])
    n.link(nm.outputs["Normal"], n.bsdf.inputs["Normal"])
    col = n.mix(srgb("#23596B"), srgb("#2F6E7A"), n.noise(0.05, 2.0))
    m = n.finish(col, rough=0.03, spec=0.7)
    n.link(col, n.bsdf.inputs["Emission Color"])
    n.bsdf.inputs["Emission Strength"].default_value = 0.35
    return m


def plain(name, hexcol, rough=0.9):
    n = Nodes(name)
    return n.finish(n.mix(srgb(hexcol), srgb(hexcol), 0.0), rough=rough)


def mountain():
    """The ring of mountains: green foothills, then blue-green forest, then blue-violet rock with lighter crests;
    the haze (world.haze) blues them further with distance."""
    n = Nodes("SummerMountain")
    if n._geo is None:
        n._geo = n.nt.nodes.new("ShaderNodeNewGeometry")
    z = n.new("ShaderNodeSeparateXYZ")
    n.link(n._geo.outputs["Position"], z.inputs["Vector"])
    zr = n.new("ShaderNodeMapRange")
    zr.inputs["From Min"].default_value, zr.inputs["From Max"].default_value = 0.0, 260.0
    n.link(z.outputs["Z"], zr.inputs["Value"])
    wob = n.new("ShaderNodeMath")
    wob.operation = "MULTIPLY_ADD"
    n.link(n.noise(0.02, 4.0), wob.inputs[0])
    wob.inputs[1].default_value = 0.25
    n.link(zr.outputs["Result"], wob.inputs[2])
    col = n.ramp(wob.outputs[0], [(0.06, srgb("#6E9A3C")), (0.14, srgb("#4F7D52")), (0.3, srgb("#4A6FA8")),
                                  (0.7, srgb("#5F86C0")), (0.97, srgb("#8FB0DE"))])
    return n.finish(col, rough=1.0, spec=0.0)


def bark():
    n = Nodes("SummerBark")
    a = n.tex(os.path.join(os.path.dirname(HERE), "textures", "astra_bark_albedo.png"), n.uv()).outputs["Color"]
    return n.finish(n.mix(a, srgb("#7A5232"), 0.5, "MULTIPLY"), rough=0.9, spec=0.2)


def crown_shade(n):
    """The trees' "shade" colour attribute as a tint: deep in a crown and under its puffs a dark blue-green, on the
    outer, upper puffs the painted leaves as they are, a little warmer."""
    at = n.new("ShaderNodeAttribute")
    at.attribute_name = "shade"
    return n.ramp(at.outputs["Fac"], [(0.15, (0.3, 0.4, 0.33)), (0.55, (0.72, 0.8, 0.62)), (0.95, (1.15, 1.12, 0.88))])


def soft_normal(n):
    """The trees' "cn" attribute (a normal stored as a colour) as a shading normal."""
    at = n.new("ShaderNodeAttribute")
    at.attribute_name = "cn"
    v = n.new("ShaderNodeVectorMath")
    v.operation = "MULTIPLY_ADD"
    n.link(at.outputs["Color"], v.inputs[0])
    v.inputs[1].default_value = (2.0, 2.0, 2.0)
    v.inputs[2].default_value = (-1.0, -1.0, -1.0)
    u = n.new("ShaderNodeVectorMath")
    u.operation = "NORMALIZE"
    n.link(v.outputs[0], u.inputs[0])
    return u.outputs[0]


def foliage():
    """The leaf masses of the crowns: the painted leaves, mapped in world space so neighbouring clumps differ, dark
    in the crown's hollows (crown_shade), bumped by the leaves' own light and dark."""
    n = Nodes("SummerFoliage")
    t = n.tex("foliage_albedo.png", n.world(2.2))
    a = t.outputs["Color"]
    var = n.ramp(n.noise(0.08, 2.0), [(0.3, (1.0, 1.08, 0.8)), (0.7, (1.4, 1.35, 0.85))])
    a = n.mix(a, var, 1.0, "MULTIPLY")
    m = n.finish(n.mix(a, crown_shade(n), 1.0, "MULTIPLY"), rough=0.75, spec=0.3)
    bw = n.new("ShaderNodeRGBToBW")
    n.link(t.outputs["Color"], bw.inputs["Color"])
    bump = n.new("ShaderNodeBump", Strength=0.45, Distance=0.06)
    n.link(bw.outputs["Val"], bump.inputs["Height"])
    n.link(soft_normal(n), bump.inputs["Normal"])
    n.link(bump.outputs["Normal"], n.bsdf.inputs["Normal"])
    n.bsdf.inputs["Subsurface Weight"].default_value = 0.0
    return m


def leafcard():
    """Clumps of leaves on cards round the crowns' edges (alpha cut-out)."""
    n = Nodes("SummerLeafCard")
    t = n.tex("leafcard.png", n.uv())
    m = n.finish(n.mix(t.outputs["Color"], crown_shade(n), 1.0, "MULTIPLY"), rough=0.75, spec=0.3)
    n.link(t.outputs["Alpha"], n.bsdf.inputs["Alpha"])
    n.link(soft_normal(n), n.bsdf.inputs["Normal"])
    m.blend_method = "HASHED" if hasattr(m, "blend_method") else None
    return m


def cutout(name, tex, rough=0.8):
    """A plant on cut-out cards: the painted plant, its alpha cut out, shaded as if its normal leaned up towards the
    sky (as game grass is), so that a card lights alike from every side."""
    if name in MATS:
        return MATS[name]
    n = Nodes(name)
    t = n.tex(tex, n.uv())
    m = n.finish(t.outputs["Color"], rough=rough, spec=0.25)
    n.link(t.outputs["Alpha"], n.bsdf.inputs["Alpha"])
    if n._geo is None:
        n._geo = n.nt.nodes.new("ShaderNodeNewGeometry")
    lean = n.new("ShaderNodeVectorMath")
    lean.operation = "MULTIPLY_ADD"
    n.link(n._geo.outputs["Normal"], lean.inputs[0])
    lean.inputs[1].default_value = (0.15, 0.15, 0.15)
    lean.inputs[2].default_value = (0.0, 0.0, 1.0)
    unit = n.new("ShaderNodeVectorMath")
    unit.operation = "NORMALIZE"
    n.link(lean.outputs[0], unit.inputs[0])
    n.link(unit.outputs[0], n.bsdf.inputs["Normal"])
    m.blend_method = "HASHED" if hasattr(m, "blend_method") else None
    MATS[name] = m
    return m


def summer(W):
    """Builds the summer materials and lays them into the winter builder's slots."""
    g = grass()
    p = path_earth()
    r = rock()
    w = water()
    for key in ("snow", "snowfar", "snowcap", "drygrass"):
        W.M[key] = g
    for key in ("trod", "trodpatch", "earth"):
        W.M[key] = p
    for key in ("crag", "cliff", "boulder", "bankrock", "stone", "wallstone", "fordstone", "stonefrost", "wetstone",
                "runestone", "runestonemoss"):
        W.M[key] = r
    W.M["water"] = w
    W.M["iceshelf"] = W.M["icefrost"] = W.M["ice"] = w
    W.M["mountain"] = mountain()
    W.M["farhills"] = plain("SummerFarHills", "#7FA0D0", 1.0)
    MATS.update(grass=g, path=p, rock=r, water=w, bark=bark(), foliage=foliage(), leafcard=leafcard())
    return MATS
