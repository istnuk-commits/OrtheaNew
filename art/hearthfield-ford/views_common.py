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

A game view's camera. A game view gives no eye of its own: the game's follow camera (SpeedTest.cs, LateUpdate)
stands behind its player and above it, as its preset says, and looks at the point 1.5 m over the player's feet;
where a collider is in the way it is pulled in towards that point (game_camera). The feet are where the walker's
CharacterController rests (walker_feet), and the colliders are the triangles of what export_unity.py gives a
MeshCollider (Colliders).

The snowfall. It is built afresh round the camera of every view but a plan (snowfall_mesh): flakes that hang in
the world at the same places for every view, as many in each cubic metre as the hero shot always had, kept where
the camera sees them, 1.5 to 30 m out.
"""
import ast
import json
import math
import os
import random
import re

import bpy  # noqa: E402  (must come before mathutils when running as the bpy module)
import bmesh
import numpy as np
from mathutils import Euler, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
VIEWS_JSON = os.path.join(HERE, "views.json")
ZONE_JSON = os.path.join(HERE, "zone.json")
EXPORTER = os.path.join(HERE, "export_unity.py")

SENSOR = 36.0                   # the cameras' sensor width in mm; the pictures are 16:9
CLIP_END = 2000.0               # how far the cameras see
PLAN_HEIGHT = 500.0             # how high above the world the plan cameras stand, above the tallest thing there
FREE_LENS = 24.0                # the lens of a free view that names none
FREE_CLIP = 0.1                 # how near every view but a game view clips: Blender's camera's own, the hero shot's
FEET_SINK = 0.02                # the Wanderer's soles stand this far into the snow (as main() in build_scene.py)

# The game's follow camera, as SpeedTest.cs has it (CameraBack, CameraUp, LookHeight, LateUpdate, MakeCamera)
FOLLOW = {"close": (4.0, 1.6), "far": (9.0, 3.5)}   # metres behind the player and up from its feet
LOOK_HEIGHT = 1.5               # it turns round, and looks at, this point above the player's feet (the pivot)
CAMERA_SPHERE = 0.25            # the radius of the sphere it casts from the pivot towards where it wants to stand
CAMERA_GAP = 0.05               # it stops this short of what the sphere hits,
CAMERA_NEAREST = 0.4            # but never comes nearer the pivot than this
GAME_FOV = 60.0                 # Camera.fieldOfView: degrees from the picture's top to its bottom
GAME_CLIP = 0.15                # Camera.nearClipPlane, metres
GAME_LENS = SENSOR * 9.0 / 16.0 / 2.0 / math.tan(math.radians(GAME_FOV / 2.0))  # 17.54 mm: the 16:9 picture's height
# the walker (SpeedTest.cs, MakePlayer): a CharacterController whose capsule has this radius, its feet at the
# capsule's bottom, and keeps this skin between itself and what it stands on
WALKER_RADIUS = 0.35
WALKER_SKIN = 0.04

# what one stands on: the collections that export_unity.py gives colliders in Unity, but not the water, the foam
# on it, the ice shards, the dry grass or the lantern that hangs on the rune stone
STAND_ON = ("Terrain", "Props", "Village")
STAND_NOT = ("RiverWater", "RapidsFoam", "IceShards", "Shrubs", "Lantern")
WATER_TOP = 0.0                 # the search for what one stands on starts 2 m above the ground or this, the water

# The falling snow: flakes hang in cubes of SNOW_CELL metres laid over the world, each cube with its own random
# numbers, so a flake is at the same place whichever camera looks at it. Each camera gets those it sees from
# SNOW_NEAR to SNOW_FAR metres out (along its axis). The density is the hero shot's of old: 22000 flakes in a wedge
# 1.5 m wide and 0.95 m high for every metre out, from 1.5 to 30 m.
SNOW_NEAR, SNOW_FAR = 1.5, 30.0
SNOW_DENSITY = 22000 / (1.5 * 0.95 * (SNOW_FAR ** 3 - SNOW_NEAR ** 3) / 3.0)    # 1.716 flakes in a cubic metre
SNOW_CELL = 2.0
SNOW_SEED = 5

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
    """The height of the terrain at (x, y): the snow, or the river bed under the water. None beyond its edge. The
    terrain is built in tiles (Terrain_i_j and TerrainSkirt_i_j, see build_scene.build_terrain); an older scene's
    single Terrain mesh counts too."""
    for ob in bpy.data.objects:
        if not ob.name.startswith("Terrain") or ob.type != "MESH":
            continue
        box = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
        if not (min(c.x for c in box) <= x <= max(c.x for c in box) and min(c.y for c in box) <= y <= max(c.y for c in box)):
            continue
        inv = ob.matrix_world.inverted()
        hit, loc, _nrm, _idx = ob.ray_cast(inv @ Vector((x, y, 10000.0)), inv.to_3x3() @ Vector((0.0, 0.0, -1.0)))
        if hit:
            return (ob.matrix_world @ loc).z
    return None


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
    """stand_height for one scene, remembered for each point asked; and the scene's colliders (Colliders), made
    the first time a game view asks for them."""

    def __init__(self, scene):
        self.scene = scene
        self.cache = {}
        self._colliders = None

    def __call__(self, x, y):
        key = (round(x, 4), round(y, 4))
        if key not in self.cache:
            self.cache[key] = stand_height(self.scene, x, y)
        return self.cache[key]

    def colliders(self):
        if self._colliders is None:
            self._colliders = Colliders()
        return self._colliders


# ============================================================== what the game's physics sees
def _rows_dot(a, b):
    return np.einsum("ij,ij->i", a, b)


class Colliders:
    """The triangles of everything export_unity.py gives a MeshCollider in Unity (unity_objects: the Terrain, Props
    and Village groups but the water, the ice shards and the dry grass), in world space, as Unity has them: the
    mesh with its modifiers, each triangle facing the way it faces here (the exporter turns the winding round with
    the axes) and those of a TWO_SIDED material once each way. Trees, the Wanderer and the air have none. The
    Blockers group's colliders are here too (the walls round the deep water, the boxes round the ice crests); the
    follow camera passes through those marked "camera_ignores" (on Unity's Ignore Raycast layer, which its cast
    leaves out), the walker does not.

    sweep() is Unity's Physics.SphereCast against them (PhysX): a sphere moved along a straight line hits the
    first triangle it touches; a triangle seen from behind (its front turned the way the sphere moves) is not
    hit (Physics.queriesHitBackfaces is off), and a collider the sphere already overlaps where it starts is not
    hit at all."""

    def __init__(self, rules=None):
        rules = rules or exporter_rules()
        dg = bpy.context.evaluated_depsgraph_get()
        corners, owners, both = [], [], []
        self.names = []
        self.camera_ignores = []
        for ob, _group, collider in unity_objects(rules):
            if not collider:
                continue
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            me.calc_loop_triangles()
            nv, nt = len(me.vertices), len(me.loop_triangles)
            if nt:
                co = np.empty(nv * 3, dtype=np.float64)
                me.vertices.foreach_get("co", co)
                mw = np.array(ob.matrix_world, dtype=np.float64)
                co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
                idx = np.empty(nt * 3, dtype=np.int32)
                me.loop_triangles.foreach_get("vertices", idx)
                mat = np.empty(nt, dtype=np.int32)
                me.loop_triangles.foreach_get("material_index", mat)
                two = np.array([s.material is not None and s.material.name in rules["TWO_SIDED"]
                                for s in ob.material_slots] or [False])
                corners.append(co[idx.reshape(-1, 3)])
                owners.append(np.full(nt, len(self.names), dtype=np.int32))
                both.append(two[np.clip(mat, 0, len(two) - 1)])
                self.names.append(ob.name)
                self.camera_ignores.append(bool(ob.get("camera_ignores")))
            ev.to_mesh_clear()
        tri = np.concatenate(corners) if corners else np.zeros((0, 3, 3))
        owner = np.concatenate(owners) if owners else np.zeros(0, dtype=np.int32)
        two = np.concatenate(both) if both else np.zeros(0, dtype=bool)
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(normal, axis=1)
        keep = area > 1e-12
        self.tri = tri[keep].astype(np.float32)
        self.normal = (normal[keep] / area[keep, None]).astype(np.float32)
        self.owner, self.two = owner[keep], two[keep]
        self.lo, self.hi = self.tri.min(axis=1), self.tri.max(axis=1)
        print("colliders: %d triangles of %d objects" % (len(self.tri), len(self.names)))

    def sweep(self, start, direction, distance, radius, skip_overlapping=True, camera=False):
        """Physics.SphereCast: a sphere of radius from start along direction for distance. Returns (how far it
        went when it first touched, the collider's name), or None. skip_overlapping=False leaves out only the
        triangles the sphere overlaps where it starts instead of their whole collider. camera=True casts as the
        follow camera does, through the colliders it ignores."""
        p = np.array(start, dtype=np.float64)
        d = np.array(direction, dtype=np.float64)
        d /= np.linalg.norm(d)
        end = p + d * distance
        lo, hi = np.minimum(p, end) - radius, np.maximum(p, end) + radius
        box = np.all(self.lo <= hi, axis=1) & np.all(self.hi >= lo, axis=1)
        if camera and any(self.camera_ignores):
            box &= ~np.array(self.camera_ignores, dtype=bool)[self.owner]
        near = np.nonzero(box)[0]
        if not len(near):
            return None
        tri = self.tri[near].astype(np.float64)
        nrm = self.normal[near].astype(np.float64)
        owner = self.owner[near]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        r2 = radius * radius

        def inside(x):
            return ((_rows_dot(np.cross(b - a, x - a), nrm) >= 0) & (_rows_dot(np.cross(c - b, x - b), nrm) >= 0)
                    & (_rows_dot(np.cross(a - c, x - c), nrm) >= 0))

        # where the sphere starts: does it overlap a triangle already?
        s0 = _rows_dot(p - a, nrm)
        overlap = (np.abs(s0) <= radius) & inside(p - nrm * s0[:, None])
        edges = ((a, b), (b, c), (c, a))
        for e0, e1 in edges:
            e = e1 - e0
            t = np.clip(_rows_dot(p - e0, e) / _rows_dot(e, e), 0.0, 1.0)
            q = e0 + e * t[:, None]
            overlap |= _rows_dot(p - q, p - q) <= r2
        if skip_overlapping:
            overlap = np.isin(owner, owner[overlap])
        # a triangle seen from behind is not hit, unless its material is two-sided (then its other face is)
        dn = nrm @ d
        flip = self.two[near] & (dn > 0)
        nrm = np.where(flip[:, None], -nrm, nrm)
        dn = np.where(flip, -dn, dn)
        live = ~overlap & (dn < 0)
        best = np.full(len(near), np.inf)
        # its face: the sphere's front meets the plane inside the triangle
        s0 = _rows_dot(p - a, nrm)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (s0 - radius) / -dn
            ok = live & (s0 >= radius) & (t >= 0) & (t <= distance)
            ok &= inside(p + np.outer(np.where(ok, t, 0.0), d) - nrm * radius)
            best = np.where(ok, np.minimum(best, t), best)
            # its edges: the sphere's centre meets a cylinder of its radius round the edge
            for e0, e1 in edges:
                e = e1 - e0
                m = p - e0
                ee, ed, em, md, mm = _rows_dot(e, e), e @ d, _rows_dot(e, m), m @ d, _rows_dot(m, m)
                qa = ee - ed * ed
                qb = ee * md - em * ed
                qc = ee * mm - em * em - r2 * ee
                disc = qb * qb - qa * qc
                t = (-qb - np.sqrt(np.maximum(disc, 0.0))) / qa
                s = (em + t * ed) / ee
                ok = live & (qa > 1e-12) & (disc >= 0) & (t >= 0) & (t <= distance) & (s >= 0) & (s <= 1)
                best = np.where(ok, np.minimum(best, t), best)
            # its corners: the centre meets a ball of its radius round the corner
            for v in (a, b, c):
                m = p - v
                qb, qc = m @ d, _rows_dot(m, m) - r2
                disc = qb * qb - qc
                t = -qb - np.sqrt(np.maximum(disc, 0.0))
                ok = live & (disc >= 0) & (t >= 0) & (t <= distance)
                best = np.where(ok, np.minimum(best, t), best)
        i = int(np.argmin(best))
        if not np.isfinite(best[i]):
            return None
        return float(best[i]), self.names[owner[i]]


def walker_feet(ground, x, y):
    """Where the feet of the game's walker rest at (x, y): its CharacterController's capsule (SpeedTest.cs) let
    down onto the colliders, as gravity sets it down, keeping its skin off them. On flat snow that is WALKER_SKIN
    above it; on a slope or a rounded stone a little more. Where there is nothing to stand on, stand_height."""
    z0 = ground(x, y)
    top = z0 + 1.2
    hit = ground.colliders().sweep((x, y, top), (0.0, 0.0, -1.0), 3.0, WALKER_RADIUS + WALKER_SKIN,
                                   skip_overlapping=False)
    if hit is None:
        return z0
    return top - hit[0] - WALKER_RADIUS


def game_camera(ground, player, preset):
    """The game's follow camera for a player (x, y, heading) and a preset (FOLLOW), as SpeedTest.cs's LateUpdate
    places it: the pivot LOOK_HEIGHT above the walker's feet; the camera turned to the player's heading and down by
    atan(up / back); wanted where that puts it, back and up from the pivot; then a sphere of CAMERA_SPHERE cast
    from the pivot towards it, and if that hits a collider the camera comes in to CAMERA_GAP short of the hit,
    but no nearer than CAMERA_NEAREST. Returns the eye, the pivot (which it looks at), heading and pitch (degrees,
    negative is down), the walker's feet and what pulled it in (None, or how far it came, of how far, by what)."""
    px, py, heading = player
    back, up = FOLLOW[preset]
    rise = up - LOOK_HEIGHT
    distance = math.sqrt(back * back + rise * rise)
    pitch = math.degrees(math.atan2(rise, back))            # Unity's: positive looks down
    feet = walker_feet(ground, px, py)
    pivot = Vector((px, py, feet + LOOK_HEIGHT))
    h, p = math.radians(heading), math.radians(pitch)
    forward = Vector((math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), -math.sin(p)))
    eye = pivot - forward * distance
    pulled = None
    hit = ground.colliders().sweep(pivot, -forward, distance, CAMERA_SPHERE, camera=True)
    if hit is not None:
        reach = max(CAMERA_NEAREST, hit[0] - CAMERA_GAP)
        eye = pivot - forward * reach
        pulled = dict(to=round(reach, 2), of=round(distance, 2), by=hit[1])
    return dict(eye=eye, pivot=pivot, heading=heading, pitch=-pitch, walker_feet=feet, pulled=pulled)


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
    straight down with north up. A game view's camera is the game's (game_camera), and its pose also has
    clip_start, walker_feet (the height the game's walker rests at) and pulled (None, or how far a collider in the
    way pulled the camera in). ground is what "gN" heights stand on (Ground)."""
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
    if kind == "game":
        # the game's follow camera stands where its player and preset put it, and nowhere else
        given = [k for k in ("eye", "look", "yaw", "pitch", "lens") if k in view]
        if given or not player:
            raise SystemExit("game view %s: a game view gives its player and preset only, and the camera follows "
                             "the player as the game's does (%s)" % (name, "it gives " + ", ".join(given) if given
                                                                       else "it has no player"))
        cam = game_camera(ground, pose["player"], view.get("preset", "far"))
        euler = Euler((math.radians(90 + cam["pitch"]), 0.0, math.radians(-cam["heading"])))
        pose.update(eye=cam["eye"], look=cam["pivot"], euler=euler, rot=euler.to_quaternion(),
                    heading=cam["heading"] % 360.0, pitch=cam["pitch"], lens=GAME_LENS, clip_start=GAME_CLIP,
                    walker_feet=cam["walker_feet"], pulled=cam["pulled"])
        return pose
    if "eye" in view:
        eye = resolve(view["eye"], ground)
    else:
        raise SystemExit("view %s has no eye" % name)
    if "look" in view:
        look = resolve(view["look"], ground)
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
                lens=float(view.get("lens", FREE_LENS)))
    return pose


def frustum_tans(pose, aspect=16.0 / 9.0):
    """tan of the half angles across and up of a perspective view (the sensor fits the picture's width)."""
    half_w = SENSOR / 2.0 / pose["lens"]
    return half_w, half_w / aspect


def pose_camera(cam, pose, clip_start=None):
    """Stands a camera object where a pose (view_pose) puts it: orthographic, straight down, for a plan; else
    looking along the pose's heading and pitch with its lens. A game view clips as near as the game's camera;
    any other view at clip_start if given, else at FREE_CLIP, whatever the camera clipped at before (so that a
    scene saved while it showed a game view does not hand the game camera's clip on to the free views)."""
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
    if pose.get("clip_start") is not None:
        d.clip_start = pose["clip_start"]
    else:
        d.clip_start = clip_start if clip_start is not None else FREE_CLIP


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
def _snow_cell(ix, iy, iz):
    """The flakes of one cube of the snow's grid: (x, y, z, size) for each, from the cube's own random numbers."""
    key = SNOW_SEED
    for i in (ix, iy, iz):
        key = key * 2 ** 21 + (i + 2 ** 20)
    rng = random.Random(key)
    mean = SNOW_DENSITY * SNOW_CELL ** 3
    count = int(mean) + (1 if rng.random() < mean - int(mean) else 0)
    out = []
    for _ in range(count):
        x, y, z = (ix + rng.random()) * SNOW_CELL, (iy + rng.random()) * SNOW_CELL, (iz + rng.random()) * SNOW_CELL
        out.append((x, y, z, rng.uniform(0.0008, 0.0026)))
    return out


def snow_frame(heading, pitch):
    """A camera's forward, right and up for its heading (degrees clockwise from north) and pitch (degrees, down is
    negative)."""
    h, p = math.radians(heading), math.radians(pitch)
    forward = Vector((math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)))
    right = Vector((math.cos(h), -math.sin(h), 0.0))
    return forward, right, right.cross(forward)


def snowfall_mesh(name, eye, heading, pitch, lens, material):
    """The falling snow that a camera at eye sees, looking along heading (degrees clockwise from north) and pitch
    (degrees, down is negative) through a lens of lens mm on the SENSOR (a 16:9 picture), as a new mesh of small
    squares, each square to the camera. The flakes hang in cubes of SNOW_CELL metres laid over the world: a cube's
    own random numbers (keyed by where it is) give it its flakes, SNOW_DENSITY in a cubic metre on average, their
    places and their sizes, so a flake is in the same place whichever camera looks at it. The camera gets every
    flake it sees from SNOW_NEAR to SNOW_FAR metres out along its axis: the whole picture is filled, as densely
    everywhere, and the same rule holds for every view. A flake is 1.6 to 5.2 mm across and grows by 7 % for
    every metre out, so that far off it still shows as a faint speck, and close by as a crisp dot (the hero shot's
    rule of old)."""
    eye = Vector(eye)
    forward, right, up = snow_frame(heading, pitch)
    tan_w = SENSOR / 2.0 / lens * 1.005          # a hair wider than the picture, for flakes on its edges
    tan_h = tan_w * 9.0 / 16.0
    near, far = SNOW_NEAR, SNOW_FAR
    corners = [eye + forward * z + right * (sx * tan_w * z) + up * (sy * tan_h * z)
               for z in (near, far) for sx in (-1, 1) for sy in (-1, 1)]
    lo = [min(c[i] for c in corners) for i in range(3)]
    hi = [max(c[i] for c in corners) for i in range(3)]
    reach = SNOW_CELL * math.sqrt(3.0) / 2.0     # from a cube's middle to its corners
    side_w, side_h = math.sqrt(1.0 + tan_w * tan_w), math.sqrt(1.0 + tan_h * tan_h)
    verts, faces = [], []
    cell = [range(int(math.floor(lo[i] / SNOW_CELL)), int(math.floor(hi[i] / SNOW_CELL)) + 1) for i in range(3)]
    for ix in cell[0]:
        for iy in cell[1]:
            for iz in cell[2]:
                v = Vector(((ix + 0.5) * SNOW_CELL, (iy + 0.5) * SNOW_CELL, (iz + 0.5) * SNOW_CELL)) - eye
                z = v.dot(forward)
                if (z < near - reach or z > far + reach or abs(v.dot(right)) - tan_w * z > reach * side_w
                        or abs(v.dot(up)) - tan_h * z > reach * side_h):
                    continue        # the whole cube is out of sight
                for x, y, zz, size in _snow_cell(ix, iy, iz):
                    v = Vector((x, y, zz)) - eye
                    z = v.dot(forward)
                    if z < near or z > far or abs(v.dot(right)) > tan_w * z or abs(v.dot(up)) > tan_h * z:
                        continue
                    s = size * (1.0 + z * 0.07)
                    c = Vector((x, y, zz))
                    k = len(verts)
                    # corners in this order face the camera
                    verts += [c + (right * q0 + up * q1) * s for q0, q1 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                    faces.append((k, k + 1, k + 2, k + 3))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.uv_layers.new(name="UVMap")
    me.update()
    if material is not None:
        me.materials.append(material)
    return me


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
        self.cam_home = (cam.matrix_world.copy(), cam.data.type, cam.data.lens, cam.data.ortho_scale,
                         cam.data.clip_start)
        self.flakes = None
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
        unless plan_atmo, the rest of the air (the Atmosphere collection: mist, haze, smoke). The camera clips as
        its view says (pose_camera), not as it did when the scene was saved; restore() puts that back."""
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
            self.flakes = None
            return
        if flakes is not None and flakes.data.materials:
            material = flakes.data.materials[0]
        else:
            material = bpy.data.materials.get("Snowflake")
        me = snowfall_mesh("Snowfall", self.cam.location, pose["heading"], pose["pitch"], pose["lens"], material)
        self.flakes = len(me.polygons)
        if flakes is None:
            flakes = bpy.data.objects.new("Snowfall", me)
            (self.atmo or self.scene.collection).objects.link(flakes)
        else:
            old = flakes.data
            flakes.data = me
            if (self.snow_home is None or old != self.snow_home[0]) and old.users == 0:
                bpy.data.meshes.remove(old)
        flakes.hide_render = self.snow_home[1] if self.snow_home is not None else False

    def snow_info(self, pose):
        """The falling snow of the view set up last, for the run log: how many flakes the camera got."""
        if not self.snow or pose["kind"] == "plan":
            return None
        return dict(flakes=self.flakes, near=SNOW_NEAR, far=SNOW_FAR, per_cubic_metre=round(SNOW_DENSITY, 4))

    def restore(self):
        """Puts the scene back as it was: the camera, the Wanderer, the snow and the air."""
        mw, kind, lens, ortho, clip = self.cam_home
        self.cam.matrix_world = mw
        self.cam.data.type, self.cam.data.lens, self.cam.data.ortho_scale = kind, lens, ortho
        self.cam.data.clip_start = clip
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
