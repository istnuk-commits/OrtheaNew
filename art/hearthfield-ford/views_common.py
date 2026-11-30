"""The named views of Hearthfield Ford, and what the tools share. build_scene.py sets its views up with this code
while it builds (--view, --views), and render_views.py, walkcheck.py and tricount.py use it on the saved scene, so
a view looks the same whichever of them renders it. All of them run in the Blender Python.

- the named views of views.json: where each camera stands and looks, where the Wanderer stands in it, and the
  falling snow round the camera (Stage);
- the zone of zone.json, and its transform from art (Blender) to server coordinates;
- which objects export_unity.py sends to Unity, which of them get a collider there and which cast shadows.

Heights. A view's height given as "gN" is N metres above what one stands on under that point (stand_height):
the ground, or the top of a stepping stone, a rock, the bridge's deck or a step: anything in the Terrain, Props or
Village collections (the groups export_unity.py gives colliders) but the water, the foam, the ice shards, the dry
grass and the hanging lantern. It is found by a ray cast down from 2 m above the ground or the water, so a roof or
a bough above never counts. Where there is no ground at all (beyond the edge of the terrain), it is z 0. The
Wanderer's feet stand on the same height, 2 cm into it, as main() in build_scene.py sets them at its own place by
the rune stone.

The Wanderer's facing. build_character makes the figure with its own y axis the way it faces, so at rotation 0
it faces north (+y). A heading h in degrees clockwise from north, as views.json and zone.json give it, is the turn
rotation_euler.z = -radians(h). The hero shot's rotation of radians(14) is heading 346: the figure faces a little
west of north, away from the hero camera, which stands south of it. Its own place, where it stands in a view that
names no player, is kept on the object as the custom property "home" (location and rotation, six numbers).

The snowfall. It is built afresh round the camera of every view but a plan (snowfall_mesh): the wedge laid out for
the hero camera, turned, widened and tipped to the view (see there). For the hero view it is the same snow, flake
for flake, as the scene had before the views came in.
"""
import ast
import json
import math
import os
import random
import re

import bpy  # noqa: E402  (must come before mathutils when running as the bpy module)
import bmesh
from mathutils import Euler, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
VIEWS_JSON = os.path.join(HERE, "views.json")
ZONE_JSON = os.path.join(HERE, "zone.json")
EXPORTER = os.path.join(HERE, "export_unity.py")

SENSOR = 36.0                   # the cameras' sensor width in mm; the pictures are 16:9
CLIP_END = 2000.0               # how far the cameras see
PLAN_HEIGHT = 500.0             # how high above the world the plan cameras stand, above the tallest thing there
GAME_LENS = 17.5                # the game camera's lens: on the 36 mm sensor, 60 degrees from the picture's top to bottom
FREE_LENS = 24.0                # the lens of a free view that names none
FOLLOW = {"close": (4.0, 1.6), "far": (9.0, 3.5)}   # the game's follow camera: metres behind and up (SpeedTest.cs)
LOOK_HEIGHT = 1.5               # the game camera looks at this point above the player's feet
FEET_SINK = 0.02                # the Wanderer's soles stand this far into the snow (as main() in build_scene.py)

# what one stands on: the collections that export_unity.py gives colliders in Unity, but not the water, the foam
# on it, the ice shards, the dry grass or the lantern that hangs on the rune stone
STAND_ON = ("Terrain", "Props", "Village")
STAND_NOT = ("RiverWater", "RapidsFoam", "IceShards", "Shrubs", "Lantern")
WATER_TOP = 0.0                 # the search for what one stands on starts 2 m above the ground or this, the water

# The falling snow is laid out for the hero camera (the old hero shot, build_scene.py's placement frame PLACE_*):
# its heading, pitch and lens, which every other view's wedge is measured against, and the wedge itself.
SNOW_FRAME_HEADING = 6.0
SNOW_FRAME_PITCH = -9.6
SNOW_FRAME_LENS = 24.0
SNOW_FLAKES = 22000             # flakes in the hero camera's wedge; a wider lens gets more, a longer one fewer
SNOW_NEAR, SNOW_FAR = 1.5, 30.0  # metres out from the eye

# In Unity these meshes cast no shadow (HearthfieldFordBuilder.cs, where it makes the renderers), nor does the
# group "Mirrors", which only the reflection probe sees.
UNITY_NO_SHADOW = {"RiverWater", "Moon"}


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def pick_views(doc, names=None, set_name=None, default_set="probes_core"):
    """The view names asked for: a comma list, or a set from views.json."""
    if names:
        chosen = [n.strip() for n in names.split(",") if n.strip()]
    else:
        set_name = set_name or default_set
        if set_name not in doc.get("sets", {}):
            raise SystemExit("no set %r in views.json; sets: %s" % (set_name, ", ".join(sorted(doc.get("sets", {})))))
        chosen = list(doc["sets"][set_name])
    missing = [n for n in chosen if n not in doc["views"]]
    if missing:
        raise SystemExit("no view %s in views.json; views: %s" % (", ".join(missing), ", ".join(sorted(doc["views"]))))
    return chosen


# ============================================================== what one stands on
def terrain_height(x, y):
    """The height of the Terrain mesh at (x, y): the snow, or the river bed under the water. None beyond its
    edge."""
    ob = bpy.data.objects.get("Terrain")
    if ob is None:
        return None
    inv = ob.matrix_world.inverted()
    hit, loc, _nrm, _idx = ob.ray_cast(inv @ Vector((x, y, 10000.0)), inv.to_3x3() @ Vector((0.0, 0.0, -1.0)))
    return (ob.matrix_world @ loc).z if hit else None


def stand_height(scene, x, y):
    """The height of the feet of someone standing at (x, y): the top of the first thing under that point that one
    can stand on (the snow, a stepping stone, the bridge's deck, a step: STAND_ON, less STAND_NOT), found by a ray
    cast down from 2 m above the ground or the water. Under no roof or bough: the ray starts below the eaves.
    Where nothing is hit, the ground or river bed, and beyond the terrain's edge z 0."""
    ground = terrain_height(x, y)
    dg = bpy.context.evaluated_depsgraph_get()
    z = max(ground if ground is not None else 0.0, WATER_TOP) + 2.0
    for _ in range(1000):
        hit, loc, _nrm, _idx, ob, _m = scene.ray_cast(dg, Vector((x, y, z)), Vector((0.0, 0.0, -1.0)))
        if not hit:
            break
        ob = getattr(ob, "original", None) or ob
        if ob.name not in STAND_NOT and {c.name for c in ob.users_collection} & set(STAND_ON):
            return loc.z
        z = loc.z - 0.001
    return ground if ground is not None else 0.0


class Ground:
    """stand_height for one scene, remembered for each point asked."""

    def __init__(self, scene):
        self.scene = scene
        self.cache = {}

    def __call__(self, x, y):
        key = (round(x, 4), round(y, 4))
        if key not in self.cache:
            self.cache[key] = stand_height(self.scene, x, y)
        return self.cache[key]


# ============================================================== where a view's camera stands
def resolve(p, ground):
    """A views.json point [x, y, z] as three numbers, where z may be "gN": N metres above ground(x, y)."""
    x, y, z = float(p[0]), float(p[1]), p[2]
    if isinstance(z, str):
        z = z.strip()
        if not z.startswith("g"):
            raise ValueError("a height in views.json is a number or 'g' and a number, not %r" % z)
        return x, y, ground(x, y) + float(z[1:] or 0.0)
    return x, y, float(z)


def view_pose(name, view, ground):
    """Where a named view's camera stands and how it is turned, as a dict: kind, eye, heading (degrees clockwise
    from north), pitch (degrees, negative looks down), euler and rot (the camera's turn as an Euler and a
    quaternion; it looks down its -Z with +Y up), lens (mm, None for a plan), ortho (metres across, plans only),
    look, and player: (x, y, heading) or None, with feet: the point the Wanderer's soles stand on. A plan looks
    straight down with north up. ground is what "gN" heights stand on (Ground)."""
    kind = view.get("kind", "free")
    pose = dict(name=name, kind=kind, view=view, look=None, player=None, feet=None, lens=None, ortho=None)
    if kind == "plan":
        cx, cy = view["center"]
        pose.update(eye=Vector((float(cx), float(cy), PLAN_HEIGHT)), euler=Euler((0.0, 0.0, 0.0)), rot=Quaternion(),
                    ortho=float(view["ortho"]), heading=0.0, pitch=-90.0)
        return pose
    player = view.get("player")
    if player:
        px, py, ph = (float(v) for v in player)
        pose["player"] = (px, py, ph % 360.0)
        pose["feet"] = Vector((px, py, ground(px, py)))
    if "eye" in view:
        eye = resolve(view["eye"], ground)
    elif kind == "game" and player:
        # the game's follow camera behind the player (the views in views.json give their eye; this is the fallback)
        back, up = FOLLOW[view.get("preset", "far")]
        h = math.radians(pose["player"][2])
        f = pose["feet"]
        eye = (f.x - math.sin(h) * back, f.y - math.cos(h) * back, f.z + up)
    else:
        raise SystemExit("view %s has no eye" % name)
    if "look" in view:
        look = resolve(view["look"], ground)
    elif "yaw" not in view and kind == "game" and player:
        f = pose["feet"]
        look = (f.x, f.y, f.z + LOOK_HEIGHT)
    else:
        look = None
    if look is not None:
        dx, dy, dz = look[0] - eye[0], look[1] - eye[1], look[2] - eye[2]
        heading = math.degrees(math.atan2(dx, dy))
        pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
        pose["look"] = Vector(look)
    elif "yaw" in view:
        heading, pitch = float(view["yaw"]), float(view.get("pitch", 0.0))
    else:
        raise SystemExit("view %s has neither a look point nor a yaw" % name)
    # a camera looks down its -z: turned up by 90 degrees about x it looks north, then about z to its heading
    euler = Euler((math.radians(90 + pitch), 0.0, math.radians(-heading)))
    pose.update(eye=Vector(eye), euler=euler, rot=euler.to_quaternion(), heading=heading % 360.0, pitch=pitch,
                lens=float(view.get("lens", GAME_LENS if kind == "game" else FREE_LENS)))
    return pose


def frustum_tans(pose, aspect=16.0 / 9.0):
    """tan of the half angles across and up of a perspective view (the sensor fits the picture's width)."""
    half_w = SENSOR / 2.0 / pose["lens"]
    return half_w, half_w / aspect


def pose_camera(cam, pose):
    """Stands a camera object where a pose (view_pose) puts it: orthographic, straight down, for a plan; else
    looking along the pose's heading and pitch with its lens."""
    d = cam.data
    d.sensor_width = SENSOR
    if pose["kind"] == "plan":
        d.type = "ORTHO"
        d.ortho_scale = pose["ortho"]
    else:
        d.type = "PERSP"
        d.lens = pose["lens"]
    cam.location = pose["eye"]
    cam.rotation_euler = pose["euler"]
    d.clip_end = CLIP_END


# ============================================================== the Wanderer
def wanderer_home(ob):
    """The Wanderer's own place: (location, rotation) from its custom property "home", which build_scene.py
    sets; for a scene saved without it, where the Wanderer stands now."""
    if "home" in ob.keys():
        h = [float(v) for v in ob["home"]]
        return Vector(h[0:3]), Euler(h[3:6])
    return ob.location.copy(), ob.rotation_euler.copy()


def place_wanderer(ob, pose, home):
    """Stands the Wanderer where a pose puts the player, turned to its heading, its soles FEET_SINK into what it
    stands on; or at home ((location, rotation)) when the view names no player."""
    if pose["player"] is None:
        ob.location, ob.rotation_euler = home[0].copy(), home[1].copy()
        return
    px, py, heading = pose["player"]
    ob.location = (px, py, pose["feet"].z - FEET_SINK)
    ob.rotation_euler = (0.0, 0.0, -math.radians(heading))


# ============================================================== the falling snow
def snowfall_mesh(name, eye, heading, pitch, lens, material):
    """The falling snow in front of a camera at eye, looking along heading (degrees clockwise from north) and pitch
    (degrees, down is negative) through a lens of lens mm, as a new mesh: small squares of varied size, as many in
    each cubic metre of the view as in any other. So most of them fall far off, as faint specks, and only a few
    close by, where a flake shows as a crisp dot.

    They fill a wedge out from the eye that was laid out for the hero camera (SNOW_FRAME_*): it runs due north from
    the eye, 1.5 to 30 m out, as wide as that camera's lens sees, and from 0.4 m below to 0.55 m above the eye for
    every metre out. For any other view the same wedge turns about the eye by as much as the view's heading
    differs from the hero camera's, widens or narrows with the view's lens (with more or fewer flakes, so that they
    stay as dense), and tips up or down as far as its pitch differs. For the hero view nothing changes: the same
    random numbers give the same flakes in the same places. As the hero camera looks 6 degrees east of north, the
    wedge lies that much to the left of its view, and so of every view: a narrow strip along the picture's right
    edge has no flakes, and nor has the bottom of the picture, below the wedge."""
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    rng = random.Random(5)
    turn = math.radians(heading - SNOW_FRAME_HEADING)
    c, s_ = math.cos(turn), math.sin(turn)
    wide = SNOW_FRAME_LENS / lens
    tip = math.tan(math.radians(pitch)) - math.tan(math.radians(SNOW_FRAME_PITCH))
    low, high = -0.4 * wide + tip, 0.55 * wide + tip
    near, far = SNOW_NEAR, SNOW_FAR
    for i in range(int(round(SNOW_FLAKES * wide * wide))):
        d = (near ** 3 + rng.random() * (far ** 3 - near ** 3)) ** (1 / 3)
        x = rng.uniform(-0.75 * wide, 0.75 * wide) * d
        z = rng.uniform(low, high) * d
        # x across the wedge and d along it, turned clockwise (seen from above) by turn
        p = Vector(eye) + Vector((x * c + d * s_, d * c - x * s_, z))
        s = rng.uniform(0.0008, 0.0026) * (1 + d * 0.07)
        # each flake faces back along the wedge
        vs = [bm.verts.new(p + Vector((q[0] * c, -q[0] * s_, q[2])) * s)
              for q in ((-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1))]
        f = bm.faces.new(vs)
        f.material_index = 0
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    if material is not None:
        me.materials.append(material)
    return me


def snow_wedge(eye, pose):
    """Where the snow wedge of a pose lies, for a log: its apex, its axis (heading, and the pitch of its middle),
    how much wider than the hero camera's it is, and how many flakes it holds."""
    if pose["kind"] == "plan":
        return None
    wide = SNOW_FRAME_LENS / pose["lens"]
    tip = math.tan(math.radians(pose["pitch"])) - math.tan(math.radians(SNOW_FRAME_PITCH))
    middle = math.degrees(math.atan((-0.4 * wide + 0.55 * wide) / 2.0 + tip))
    return dict(apex=[round(v, 2) for v in eye], heading=round((pose["heading"] - SNOW_FRAME_HEADING) % 360.0, 1),
                pitch=round(middle, 1), widen=round(wide, 3), flakes=int(round(SNOW_FLAKES * wide * wide)))


# ============================================================== setting a scene up for a view
class Stage:
    """Turns a scene to one view after another, and back: the camera, the Wanderer, the falling snow and what is
    hidden. build_scene.py uses it while it builds, and render_views.py and tricount.py on the saved scene. The
    camera used is the scene camera (one is made if the scene has none). snow=False leaves the falling snow as it
    is (tricount counts no snow)."""

    def __init__(self, scene, plan_atmo=False, hide=(), snow=True):
        self.scene = scene
        cam = scene.camera
        if cam is None:
            data = bpy.data.cameras.new("ProbeCam")
            cam = bpy.data.objects.new("ProbeCam", data)
            scene.collection.objects.link(cam)
            scene.camera = cam
        self.cam = cam
        self.cam_home = (cam.matrix_world.copy(), cam.data.type, cam.data.lens, cam.data.ortho_scale)
        self.plan_atmo = plan_atmo
        self.snow = snow
        self.wanderer = bpy.data.objects.get("Wanderer")
        self.wanderer_home = wanderer_home(self.wanderer) if self.wanderer is not None else None
        # the snow the scene has (none while build_scene.py builds), put back by restore()
        flakes = bpy.data.objects.get("Snowfall")
        self.snow_home = (flakes.data, flakes.hide_render) if flakes is not None else None
        self.atmo = bpy.data.collections.get("Atmosphere")
        self.atmo_hidden = self.atmo.hide_render if self.atmo else False
        # the parked tree prototypes are not part of the world (build_scene.py hides them too, and export_unity.py
        # skips them)
        protos = bpy.data.collections.get("TreeProtos")
        if protos is not None:
            protos.hide_render = True
        self.hidden = []
        for name in hide:
            thing = bpy.data.objects.get(name) or bpy.data.collections.get(name)
            if thing is None:
                print("nothing called %r to hide" % name)
                continue
            thing.hide_render = True
            self.hidden.append(name)

    def apply(self, pose):
        """Sets the scene up for a pose (view_pose): stands the camera there, moves the Wanderer to the view's
        player (or home), builds the falling snow round the camera afresh and, for a plan, hides the snow and,
        unless plan_atmo, the rest of the air (the Atmosphere collection: mist, haze, smoke)."""
        pose_camera(self.cam, pose)
        if self.wanderer is not None:
            place_wanderer(self.wanderer, pose, self.wanderer_home)
        if self.atmo is not None:
            self.atmo.hide_render = self.atmo_hidden or (pose["kind"] == "plan" and not self.plan_atmo)
        if self.snow:
            self.place_snow(pose)
        bpy.context.view_layer.update()

    def place_snow(self, pose):
        flakes = bpy.data.objects.get("Snowfall")
        if pose["kind"] == "plan":
            if flakes is not None:
                flakes.hide_render = True
            return
        if flakes is not None and flakes.data.materials:
            material = flakes.data.materials[0]
        else:
            material = bpy.data.materials.get("Snowflake")
        me = snowfall_mesh("Snowfall", self.cam.location, pose["heading"], pose["pitch"], pose["lens"], material)
        if flakes is None:
            flakes = bpy.data.objects.new("Snowfall", me)
            (self.atmo or self.scene.collection).objects.link(flakes)
        else:
            old = flakes.data
            flakes.data = me
            if (self.snow_home is None or old != self.snow_home[0]) and old.users == 0:
                bpy.data.meshes.remove(old)
        flakes.hide_render = self.snow_home[1] if self.snow_home is not None else False

    def snow_wedge(self, pose):
        """Where the snow wedge lies for a pose (snow_wedge), for the run log."""
        return snow_wedge(self.cam.location, pose) if self.snow else None

    def restore(self):
        """Puts the scene back as it was: the camera, the Wanderer, the snow and the air."""
        mw, kind, lens, ortho = self.cam_home
        self.cam.matrix_world = mw
        self.cam.data.type, self.cam.data.lens, self.cam.data.ortho_scale = kind, lens, ortho
        if self.wanderer is not None:
            self.wanderer.location, self.wanderer.rotation_euler = self.wanderer_home
        flakes = bpy.data.objects.get("Snowfall")
        if flakes is not None and self.snow_home is not None and flakes.data != self.snow_home[0]:
            old = flakes.data
            flakes.data = self.snow_home[0]
            flakes.hide_render = self.snow_home[1]
            if old.users == 0:
                bpy.data.meshes.remove(old)
        if self.atmo is not None:
            self.atmo.hide_render = self.atmo_hidden
        bpy.context.view_layer.update()


# ============================================================== what goes to Unity
def exporter_rules(path=EXPORTER):
    """The sets export_unity.py sorts objects with, read from its source so this follows any change there:
    SKIP_COLLECTIONS, SKIP_OBJECTS, NO_COLLIDER (mesh names), MIRROR_ONLY, TWO_SIDED (materials whose triangles
    it writes twice, once for each side) and the groups that get colliders."""
    rules = dict(SKIP_COLLECTIONS={"Atmosphere", "Lights", "TreeProtos"}, SKIP_OBJECTS={"RapidsFoam"},
                 NO_COLLIDER={"RiverWater", "IceShards", "Shrubs"}, MIRROR_ONLY={"ForestShade"},
                 TWO_SIDED={"SpruceNeedles", "SpruceNeedlesFrost", "SpruceSnow"},
                 COLLIDER_GROUPS=("Terrain", "Props", "Village"))
    read = []
    try:
        with open(path) as fh:
            src = fh.read()
        for node in ast.parse(src).body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in rules):
                rules[node.targets[0].id] = set(ast.literal_eval(node.value))
                read.append(node.targets[0].id)
        m = re.search(r"collider\s*=\s*group\s+in\s+(\([^)]*\))", src)
        if m:
            rules["COLLIDER_GROUPS"] = tuple(ast.literal_eval(m.group(1)))
            read.append("COLLIDER_GROUPS")
    except (OSError, SyntaxError, ValueError) as err:
        print("could not read export_unity.py (%s); using the copies in views_common.py" % err)
    rules["read_from_exporter"] = read
    return rules


def link_collections():
    """The collections that only say which lamp lights what (they do not count as an object's group)."""
    names = set()
    for ob in bpy.data.objects:
        if ob.type == "LIGHT":
            for c in (ob.light_linking.receiver_collection, ob.light_linking.blocker_collection):
                if c is not None:
                    names.add(c.name)
    return names


def unity_objects(rules=None):
    """(object, group, collider) for every object export_unity.py sends to Unity, sorted as it sorts them."""
    rules = rules or exporter_rules()
    links = link_collections()
    out = []
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.name in rules["SKIP_OBJECTS"]:
            continue
        colls = {c.name for c in ob.users_collection}
        if ob.name not in rules["MIRROR_ONLY"] and colls & rules["SKIP_COLLECTIONS"]:
            continue
        if ob.name in rules["MIRROR_ONLY"]:
            group = "Mirrors"
        else:
            own = sorted(colls - links)
            group = own[0] if own else sorted(colls)[0]
        collider = group in rules["COLLIDER_GROUPS"] and ob.data.name not in rules["NO_COLLIDER"]
        out.append((ob, group, collider))
    return out


# ============================================================== the zone
def _expression(text):
    """A zone.json transform formula such as "118 - y_art" as a function of (x_art, y_art). Only numbers, the
    two names and + - * / are allowed."""
    tree = ast.parse(text, mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load, ast.Add, ast.Sub,
               ast.Mult, ast.Div, ast.USub, ast.UAdd)
    for node in ast.walk(tree):
        if not isinstance(node, allowed) or (isinstance(node, ast.Name) and node.id not in ("x_art", "y_art")):
            raise ValueError("unsupported zone transform %r" % text)
    code = compile(tree, "<zone transform>", "eval")
    return lambda x, y: float(eval(code, {"__builtins__": {}}, {"x_art": x, "y_art": y}))


def zone_transform(zone):
    """to_server(x, y) -> (X, Z) and to_art(X, Z) -> (x, y), from zone.json's transform."""
    t = zone["transform"]
    fx, fz = _expression(t["server_x"]), _expression(t["server_z"])

    def to_server(x, y):
        return fx(x, y), fz(x, y)
    # the formulas are affine: read their matrix off three points and invert it for the way back
    o = to_server(0.0, 0.0)
    ex = to_server(1.0, 0.0)
    ey = to_server(0.0, 1.0)
    a, b, c, d = ex[0] - o[0], ey[0] - o[0], ex[1] - o[1], ey[1] - o[1]
    det = a * d - b * c

    def to_art(X, Z):
        u, v = X - o[0], Z - o[1]
        return (d * u - b * v) / det, (-c * u + a * v) / det
    return to_server, to_art
