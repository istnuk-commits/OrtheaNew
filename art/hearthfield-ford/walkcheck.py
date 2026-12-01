"""Can Hearthfield Ford be walked like the game? A top-down grid over the zone square, tried with the game's
character controller (client/Assets/Orthea/Tests/SpeedTest/Scripts/SpeedTest.cs: the capsule's radius, height,
slope limit and step offset, read from that file) against what Unity gives colliders (export_unity.py: the
Terrain, Props and Village groups, less NO_COLLIDER; read from that file too).

    <blender python> walkcheck.py --blend scene.blend --zone zone.json --out DIR [--cell 0.5] [--trees] [--drop M]

Writes into DIR:
  walk.json           the controller used, counts, reachability, routes, leaks, river crossings and one line per
                      required check
  walkmap.png         the map: what each cell is, what can be reached from the spawn, the boundary, the routes
                      (failures marked), a labelled 10 m grid; two panels, Unity as it is today (water has no
                      collider, so deep water is walked on its bed) and as intended (deep water blocks)
  zone_walkmask.json  where a character may stand, in server coordinates (zone.json's transform), 1 m cells,
                      run-length encoded, for the server
The exit code is 2 when a required check fails (0 with --exit-zero), 0 when all pass.

How a cell is judged, at its centre (Blender metres, z up):
1. Surfaces. A ray straight down through all the colliders keeps every surface it meets. A surface with at least
   the capsule's height of free space above it (up to the next surface) is a place to stand: a layer. A cell can
   have several, as a deck over a river bed or a floor under a roof. A floor with less room above it, under the
   underside of something (a face looking down), is covered (headroom); a face inside a closed solid, as the
   river bed under a stepping stone, is neither.
2. Support. The capsule's round foot rests on the highest surface within radius x sin(slope limit) of its middle
   (0.25 m for the game's capsule), lower by the curve of the foot there (0.10 m): it bridges gaps narrower than
   about half a metre, between stepping stones say, and stands on the edge of a step, as Unity's
   CharacterController does. Only surfaces below head height count.
3. Slope. The rise of the surface over the capsule's radius, from samples that far to either side of the
   middle, against the surface under the middle; a sample more than the step offset away is the edge of a step,
   not slope, and where an axis has no other sample the tilt of the face under the foot counts.
4. Body. Nothing may come closer than the radius, less the skin width, to the capsule above the step offset.
5. Water. RiverWater's depth over where the capsule stands: up to 0.5 m is shallow, more is deep.
6. Trees (--trees). A forest instance's trunk (its prototype's trunk radius at the foot, times its scale) blocks.
A move goes to one of the 8 neighbours, up by at most the step offset and down by at most the step offset (or
--drop, for falls), and never cuts a corner. Reachability is a flood fill from zone.json's spawn: once with deep
water walkable (Unity today) and once with it blocked (intended). Routes R1-R4 run A* through reachable cells,
each waypoint snapped to the nearest reachable cell within 3 m. A failed segment says why: the barriers a path
must cross when they are allowed at a cost (void, deep water, slope, a solid, a step...).
Doors: every house's door (the Door_ markers build_scene.py puts in the Doors collection) has an apron in front
of it, as wide as the door and reaching DOOR_APRON metres out from where the capsule's side touches it, and every
cell of the apron must be ground to stand on, reached from the spawn (deep water blocked). The lanes (zone.json
"paths") are measured too: at every half metre along each, but for its last 2 m at either end, how wide the reached
ground runs across it, and so about how wide the lane is clear between what stands either side of it (that width
and the capsule's breadth, as the capsule's middle keeps its radius from both sides; nothing, where its middle line
is not reached); walk.json lists the narrowest place of each (reported, not a check).
A leak is ground reached outside zone.json's boundary. The ground reached beyond the gate (zone.json "gate"), out
of the zone square, is not one: that is the way on into the next zone (Oldroot Edge), and it is reported as the
exit. A patch counts as that only when all of it lies outside the zone square and it touches the gate.
"""
import argparse
import heapq
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

import draw2d  # noqa: E402
import views_common as vc  # noqa: E402

SPEEDTEST = os.path.join(vc.REPO, "client", "Assets", "Orthea", "Tests", "SpeedTest", "Scripts", "SpeedTest.cs")
DEEP = 0.5              # water deeper than this is deep water
SNAP = 3.0              # a waypoint may move this far to the nearest reachable cell
BAND = 3.0              # the river may only be crossed within this distance of zone.json's ford band
MAX_LAYERS = 4          # places to stand kept per cell, from the top down
MAX_HITS = 24           # surfaces met by one ray, at most
WATER_OBJECTS = ("RiverWater",)
DOOR_APRON = 1.0        # metres of clear ground to stand on in front of every door
LANE_REACH = 5.0        # how far either side of a lane its width is measured, at most

# what the map shows for a cell
VOID, WALK, SHALLOW, DEEPW, SLOPE, SOLID, HEADROOM, STEP, TREE = range(9)
CLASS_NAMES = ["void (no ground)", "walkable", "shallow water", "deep water", "too steep", "solid (the capsule touches)",
               "headroom (under 1.8 m)", "isolated by steps", "tree trunk"]
CLASS_KEYS = ["void", "walkable", "shallow", "deep", "slope", "solid", "headroom", "step", "tree"]
# what a layer is
L_STAND, L_SLOPE, L_SOLID, L_HEAD, L_TREE = 0, 1, 2, 3, 4
LAYER_CLASS = {L_SLOPE: SLOPE, L_SOLID: SOLID, L_HEAD: HEADROOM, L_TREE: TREE}

D8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))     # (di east, dj north)
MODES = ("today", "intended")
MODE_TITLES = {"today": "Unity today: water has no collider, deep water is walked on its bed",
               "intended": "intended: deep water blocks"}


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--blend", required=True)
    ap.add_argument("--zone", default=vc.ZONE_JSON)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", type=float, default=0.5, help="grid cell in metres")
    ap.add_argument("--trees", action="store_true",
                    help="the forest's trunks block (in Unity only those within reach of the boundary have a collider)")
    ap.add_argument("--drop", type=float, default=None,
                    help="how far a move may go down (a fall); the default is the step offset, the same as up")
    ap.add_argument("--margin", type=float, default=6.0, help="metres checked beyond the zone square")
    ap.add_argument("--map-scale", type=int, default=0, help="map pixels per cell (default: 4 per metre)")
    ap.add_argument("--exit-zero", action="store_true", help="exit 0 even when a check fails")
    return ap.parse_args(argv)


def read_controller(path=SPEEDTEST):
    """The game's CharacterController settings, read from SpeedTest.cs (the audit's values if a line is missing)."""
    defaults = dict(height=1.8, radius=0.35, slope_limit=45.0, step_offset=0.4, skin_width=0.04)
    fields = dict(height="height", radius="radius", slope_limit="slopeLimit", step_offset="stepOffset",
                  skin_width="skinWidth")
    try:
        with open(path) as fh:
            src = fh.read()
    except OSError:
        src = ""
    values, read = {}, []
    for key, field in fields.items():
        m = re.search(r"_controller\.%s\s*=\s*(-?[0-9.]+)f?\s*;" % field, src)
        values[key] = float(m.group(1)) if m else defaults[key]
        if m:
            read.append(key)
    return values, dict(source=os.path.relpath(path, vc.REPO), read=read,
                        missing=[k for k in fields if k not in read])


# ============================================================== geometry
def world_mesh(ob, dg):
    """An object's evaluated triangles in world space: (vertices n x 3, triangles m x 3)."""
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get("co", co)
    tri = np.empty(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tri)
    ev.to_mesh_clear()
    m = np.array(ob.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], tri.reshape(-1, 3)


def build_bvh(objects, dg):
    """One BVH tree over all the objects, and which object each triangle belongs to."""
    cos, tris, owner = [], [], []
    base = 0
    for n, ob in enumerate(objects):
        co, tri = world_mesh(ob, dg)
        if len(tri) == 0:
            continue
        cos.append(co)
        tris.append(tri + base)
        owner.append(np.full(len(tri), n, np.int32))
        base += len(co)
    if not cos:
        return None, np.zeros(0, np.int32), -1e9
    co = np.concatenate(cos)
    tri = np.concatenate(tris)
    bvh = BVHTree.FromPolygons(co.tolist(), tri.tolist(), all_triangles=True)
    return bvh, np.concatenate(owner), float(co[:, 2].max())


def trunk_shape(mesh):
    """A tree prototype's trunk: its radius at the foot and the tree's height (local metres)."""
    bark = {i for i, m in enumerate(mesh.materials) if m and "bark" in m.name.lower()}
    best = 0.0
    for p in mesh.polygons:
        if p.material_index in bark:
            for vi in p.vertices:
                co = mesh.vertices[vi].co
                if co.z < 1.0:
                    best = max(best, math.hypot(co.x, co.y))
    top = max((v.co.z for v in mesh.vertices), default=18.0)
    return (best or 0.25), top


def forest_trunks():
    """(x, y, radius, foot z, top z) of every forest instance's trunk."""
    coll = bpy.data.collections.get("Forest")
    if coll is None:
        return []
    shapes, out = {}, []
    for ob in coll.objects:
        if ob.type != "MESH" or ob.hide_render:
            continue
        if ob.data.name not in shapes:
            shapes[ob.data.name] = trunk_shape(ob.data)
        r0, top = shapes[ob.data.name]
        s = ob.matrix_world.to_scale()
        k = (abs(s.x) + abs(s.y)) / 2.0
        loc = ob.matrix_world.translation
        out.append((loc.x, loc.y, r0 * k, loc.z, loc.z + top * abs(s.z)))
    return out


# ============================================================== the grid
class Grid:
    def __init__(self, x_range, y_range, cell, margin):
        self.cell = cell
        self.x0, self.y0 = x_range[0] - margin, y_range[0] - margin
        self.nx = int(round((x_range[1] - x_range[0] + 2 * margin) / cell))
        self.ny = int(round((y_range[1] - y_range[0] + 2 * margin) / cell))
        self.xs = self.x0 + (np.arange(self.nx) + 0.5) * cell
        self.ys = self.y0 + (np.arange(self.ny) + 0.5) * cell
        self.X, self.Y = np.meshgrid(self.xs, self.ys)        # [j, i]: row j runs east along y = ys[j]
        self.square = ((self.X >= x_range[0]) & (self.X <= x_range[1]) & (self.Y >= y_range[0]) & (self.Y <= y_range[1]))

    def index(self, x, y):
        return int(math.floor((y - self.y0) / self.cell)), int(math.floor((x - self.x0) / self.cell))

    def inside(self, j, i):
        return 0 <= j < self.ny and 0 <= i < self.nx

    def centre(self, j, i):
        return float(self.xs[i]), float(self.ys[j])


def polygon_mask(X, Y, poly):
    inside = np.zeros(X.shape, bool)
    for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
        if ay == by:
            continue
        inside ^= ((ay > Y) != (by > Y)) & (X < ax + (Y - ay) * (bx - ax) / (by - ay))
    return inside


def polyline_distance(X, Y, pts):
    best = np.full(X.shape, np.inf)
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        dx, dy = bx - ax, by - ay
        ll = dx * dx + dy * dy
        t = np.zeros(X.shape) if ll == 0 else np.clip(((X - ax) * dx + (Y - ay) * dy) / ll, 0, 1)
        best = np.minimum(best, np.hypot(X - ax - t * dx, Y - ay - t * dy))
    return best


# ============================================================== surveying the cells
def survey(grid, bvh, owner, ztop, water, trunks, ctl, log_every=20.0):
    """Every cell's places to stand: arrays [layer, j, i] of standing height, what the layer is, water depth and
    the object it stands on or bumps into; and per cell the covered floor (headroom) and the water's surface."""
    H, r, step = ctl["height"], ctl["radius"], ctl["step_offset"]
    limit = math.radians(ctl["slope_limit"])
    rho, sag = r * math.sin(limit), r * (1.0 - math.cos(limit))      # where the round foot can still rest
    clear = r - ctl["skin_width"]
    body = [step + clear, (step + clear + H - clear) / 2.0, H - clear]    # the body's spheres, above the feet
    ring = [(rho * math.cos(a), rho * math.sin(a)) for a in (k * math.pi / 4 for k in range(8))]
    axes = ((r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r))
    ny, nx, K = grid.ny, grid.nx, MAX_LAYERS
    Z = np.full((K, ny, nx), np.nan, np.float32)
    CODE = np.full((K, ny, nx), -1, np.int8)
    DEPTH = np.zeros((K, ny, nx), np.float32)
    BY = np.full((K, ny, nx), -1, np.int32)
    COVER = np.full((ny, nx), np.nan, np.float32)
    WATER = np.full((ny, nx), np.nan, np.float32)
    dropped = 0
    # trunks by the cell they stand in, to find the ones near a point quickly
    bucket = {}
    for t in trunks:
        bucket.setdefault((int(t[0] // 4), int(t[1] // 4)), []).append(t)
    down = Vector((0.0, 0.0, -1.0))
    ray = bvh.ray_cast
    nearest = bvh.find_nearest
    wray = water.ray_cast if water is not None else None
    started = last = time.time()
    for j in range(ny):
        y = float(grid.ys[j])
        if time.time() - last > log_every:
            last = time.time()
            print("  surveyed %d of %d rows (%.0f s)" % (j, ny, last - started), flush=True)
        for i in range(nx):
            x = float(grid.xs[i])
            hits = []
            z0 = ztop
            while len(hits) < MAX_HITS:
                loc, nrm, idx, _d = ray(Vector((x, y, z0)), down)
                if loc is None:
                    break
                hits.append((loc.z, nrm.z, idx))
                z0 = loc.z - 0.001
            if not hits:
                continue
            if wray is not None:
                wl = wray(Vector((x, y, ztop + 10.0)), down)[0]
                if wl is not None:
                    WATER[j, i] = wl.z
            layers = []
            ceiling, ceiling_nz = float("inf"), 0.0
            for z, nz, idx in hits:
                free = ceiling - z
                if free >= H:
                    layers.append((z, ceiling, nz, idx))
                elif nz > 0.3 and ceiling_nz < -0.3 and free > 0.5 and (math.isnan(COVER[j, i]) or z < COVER[j, i]):
                    COVER[j, i] = z         # a floor under a ceiling too low (not the inside of a closed solid)
                ceiling, ceiling_nz = z, nz
            if len(layers) > K:
                dropped += 1
                layers = layers[:K]
            for k, (z, ceil, nz, idx) in enumerate(layers):
                # where the round foot rests: the highest surface near the middle, below head height
                top = min(z + H, ceil - 0.005)
                stand, snz, sidx = z, nz, idx
                for dx, dy in ring:
                    loc, nrm, hidx, _d = ray(Vector((x + dx, y + dy, top)), down, top - z)
                    if loc is not None and loc.z - sag > stand:
                        stand, snz, sidx = loc.z - sag, nrm.z, hidx
                code = L_STAND
                by = int(owner[sidx])
                if ceil - stand < H:
                    code = L_HEAD
                else:
                    # the slope over the capsule's radius, against the surface under the middle (z), not the
                    # foot's resting height: that is raised on a slope, and would make a steep one look gentle
                    top = min(stand + H, ceil - 0.005)
                    samples = []
                    for dx, dy in axes:
                        loc = ray(Vector((x + dx, y + dy, top)), down, top - stand + step + 1.0)[0]
                        zs = loc.z if loc is not None else None
                        samples.append(zs if zs is not None and abs(zs - z) <= step + 0.01 else None)
                    grads = []
                    for a, b in ((samples[0], samples[1]), (samples[2], samples[3])):
                        if a is not None and b is not None:
                            grads.append((a - b) / (2 * r))
                        elif a is not None:
                            grads.append((a - z) / r)
                        elif b is not None:
                            grads.append((z - b) / r)
                        else:
                            grads.append(None)
                    slope = math.atan(math.hypot(grads[0] or 0.0, grads[1] or 0.0))
                    if grads[0] is None or grads[1] is None:
                        slope = max(slope, math.acos(min(1.0, abs(snz))))
                    if slope > limit + 1e-6:
                        code = L_SLOPE
                    else:
                        for hz in body:
                            loc, _n, hidx, _d = nearest(Vector((x, y, stand + hz)), clear)
                            if loc is not None:
                                code, by = L_SOLID, int(owner[hidx])
                                break
                    if code == L_STAND and bucket:
                        for bi in (int(x // 4) - 1, int(x // 4), int(x // 4) + 1):
                            for bj in (int(y // 4) - 1, int(y // 4), int(y // 4) + 1):
                                for tx, ty, tr, tz0, tz1 in bucket.get((bi, bj), ()):
                                    if tz0 - 1.0 < stand < tz1 and (x - tx) ** 2 + (y - ty) ** 2 < (tr + r) ** 2:
                                        code = L_TREE
                Z[k, j, i] = stand
                CODE[k, j, i] = code
                BY[k, j, i] = by
                if not math.isnan(WATER[j, i]):
                    DEPTH[k, j, i] = max(0.0, WATER[j, i] - stand)
    print("  surveyed %d x %d cells in %.0f s" % (nx, ny, time.time() - started), flush=True)
    used = int(max(1, (~np.isnan(Z)).any(axis=(1, 2)).sum()))
    return dict(Z=Z[:used], CODE=CODE[:used], DEPTH=DEPTH[:used], BY=BY[:used], COVER=COVER, WATER=WATER,
                dropped=dropped)


# ============================================================== moving about
def look(a, di, dj, fill):
    """b[..., j, i] = a[..., j + dj, i + di]: what the neighbour (di east, dj north) holds."""
    b = np.full(a.shape, fill, a.dtype)
    ny, nx = a.shape[-2:]
    ys, yd = (slice(dj, ny), slice(0, ny - dj)) if dj >= 0 else (slice(0, ny + dj), slice(-dj, ny))
    xs, xd = (slice(di, nx), slice(0, nx - di)) if di >= 0 else (slice(0, nx + di), slice(-di, nx))
    b[..., yd, xd] = a[..., ys, xs]
    return b


def push(a, di, dj):
    """Move a mask one cell (di east, dj north): b[j + dj, i + di] = a[j, i]."""
    return look(a, -di, -dj, False)


def edges(Z, ok, step, drop):
    """E[d][k][k2]: from layer k of a cell to layer k2 of its neighbour in direction D8[d]."""
    K = Z.shape[0]
    E = []
    for di, dj in D8:
        nz = look(Z, di, dj, np.nan)
        nok = look(ok, di, dj, False)
        per = [[ok[k] & nok[k2] & (nz[k2] - Z[k] <= step) & (nz[k2] - Z[k] >= -drop) for k2 in range(K)] for k in range(K)]
        E.append(per)
    # no cutting corners: a diagonal move needs both of the cells beside it passable at this height
    side = {d: [np.logical_or.reduce(E[D8.index(d)][k]) for k in range(K)] for d in ((1, 0), (-1, 0), (0, 1), (0, -1))}
    for n, (di, dj) in enumerate(D8):
        if di and dj:
            for k in range(K):
                both = side[(di, 0)][k] & side[(0, dj)][k]
                for k2 in range(K):
                    E[n][k][k2] &= both
    return E


def flood(E, seeds, shape, blocked=None):
    """Every node (layer, j, i) reachable from the seeds; nodes in blocked (a [j, i] mask) are never entered."""
    K = shape[0]
    reach = np.zeros(shape, bool)
    for k, j, i in seeds:
        reach[k, j, i] = True
    frontier = reach.copy()
    while frontier.any():
        new = np.zeros(shape, bool)
        for n, (di, dj) in enumerate(D8):
            for k in range(K):
                f = frontier[k]
                if not f.any():
                    continue
                for k2 in range(K):
                    new[k2] |= push(f & E[n][k][k2], di, dj)
        if blocked is not None:
            new &= ~blocked
        new &= ~reach
        reach |= new
        frontier = new
    return reach


def move_bits(E):
    """Per node the moves it may make, as bits (d * K + k2), flattened for the path search."""
    K = len(E[0])
    bits = np.zeros((K,) + E[0][0][0].shape, np.int64)
    for n in range(8):
        for k in range(K):
            for k2 in range(K):
                bits[k] |= E[n][k][k2].astype(np.int64) << (n * K + k2)
    return bits.ravel().tolist()


def astar(grid, Zflat, bits, K, start, goal):
    """The shortest path over the nodes from start to goal ((k, j, i) each), or None."""
    nx, ny = grid.nx, grid.ny
    N = nx * ny
    cell = grid.cell

    def nid(k, j, i):
        return k * N + j * nx + i
    g0 = nid(*start)
    gk, gj, gi = goal
    target = nid(*goal)
    best = {g0: 0.0}
    came = {}
    heap = [(0.0, g0)]
    while heap:
        f, node = heapq.heappop(heap)
        if node == target:
            path = [node]
            while path[-1] in came:
                path.append(came[path[-1]])
            path.reverse()
            return [(p // N, (p % N) // nx, p % nx) for p in path]
        g = best[node]
        k, rest = divmod(node, N)
        j, i = divmod(rest, nx)
        b = bits[node]
        if not b:
            continue
        z = Zflat[node]
        for n, (di, dj) in enumerate(D8):
            for k2 in range(K):
                if b >> (n * K + k2) & 1:
                    j2, i2 = j + dj, i + di
                    nb = k2 * N + j2 * nx + i2
                    step = cell * (1.4142135 if di and dj else 1.0) + abs(Zflat[nb] - z) * 0.5
                    g2 = g + step
                    if g2 < best.get(nb, float("inf")):
                        best[nb] = g2
                        came[nb] = node
                        h = math.hypot(i2 - gi, j2 - gj) * cell
                        heapq.heappush(heap, (g2 + h, nb))
    return None


# ============================================================== the checks
class Mode:
    """Reachability with one rule for deep water."""

    def __init__(self, name, ok, E, reach, seed, step):
        self.name, self.ok, self.E, self.reach, self.seed, self.step = name, ok, E, reach, seed, step
        self.any = reach.any(axis=0)
        self._bits = None

    def bits(self):
        if self._bits is None:
            self._bits = move_bits(self.E)
        return self._bits


def door_check(grid, mode, ctl):
    """Each door's apron (see the docstring): {door: dict(cells, bad, at, heading)}. A cell is in the apron when its
    middle lies from the capsule's radius to that plus DOOR_APRON out of the door, and within half the door's width
    (at least the capsule's radius) of the line out of its middle."""
    doors = bpy.data.collections.get("Doors")
    out = {}
    for ob in sorted(doors.objects, key=lambda o: o.name) if doors else []:
        x, y = ob.matrix_world.translation.xy
        h = math.radians(float(ob["heading"]))
        fx, fy = math.sin(h), math.cos(h)
        half = max(float(ob["width"]) / 2.0, ctl["radius"])
        a0, a1 = ctl["radius"], ctl["radius"] + DOOR_APRON
        cells, bad = 0, []
        j0, i0 = grid.index(x, y)
        n = int(math.ceil((a1 + half) / grid.cell)) + 1
        for j in range(j0 - n, j0 + n + 1):
            for i in range(i0 - n, i0 + n + 1):
                if not grid.inside(j, i):
                    continue
                cx, cy = grid.centre(j, i)
                a = (cx - x) * fx + (cy - y) * fy
                c = (cx - x) * fy - (cy - y) * fx
                if a0 <= a <= a1 and abs(c) <= half:
                    cells += 1
                    if not mode.reach[:, j, i].any():
                        bad.append([round(cx, 2), round(cy, 2)])
        out[ob.name] = dict(at=[round(x, 2), round(y, 2)], heading=round(float(ob["heading"]), 1), cells=cells,
                            bad=bad, ok=cells > 0 and not bad)
    return out


def lane_widths(grid, zone, mode, ctl):
    """How wide the reached ground runs across each lane of zone.json (see the docstring): {lane: dict(narrowest,
    clear, at, mean)}, clear being about how wide the lane is clear at its narrowest place."""
    out = {}
    for name, pts in zone.get("paths", {}).items():
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))
        widths = []
        run = 0.0
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            seg = math.hypot(bx - ax, by - ay)
            if seg < 1e-6:
                continue
            tx, ty = (bx - ax) / seg, (by - ay) / seg
            for t in np.arange(0.0, seg, 0.5).tolist():
                if run + t < 2.0 or run + t > length - 2.0:
                    continue
                x, y = ax + tx * t, ay + ty * t
                width = 0.0
                j, i = grid.index(x, y)
                if grid.inside(j, i) and mode.any[j, i]:
                    for side in (1.0, -1.0):
                        d = 0.0
                        while d < LANE_REACH:
                            j, i = grid.index(x - ty * side * (d + 0.25), y + tx * side * (d + 0.25))
                            if not grid.inside(j, i) or not mode.any[j, i]:
                                break
                            d += 0.25
                        width += d
                widths.append((width, round(x, 2), round(y, 2)))
            run += seg
        if widths:
            w, x, y = min(widths)
            j, i = grid.index(x, y)
            clear = w + 2.0 * ctl["radius"] if mode.any[j, i] else 0.0
            out[name] = dict(narrowest=round(w, 2), clear=round(clear, 2), at=[x, y],
                             mean=round(sum(v[0] for v in widths) / len(widths), 2))
    return out


def snap(grid, Z, mask, x, y, radius=SNAP):
    """The node of mask nearest to (x, y) within radius: ((k, j, i), distance) or (None, None)."""
    j0, i0 = grid.index(x, y)
    n = int(math.ceil(radius / grid.cell)) + 1
    best = None
    for j in range(max(0, j0 - n), min(grid.ny, j0 + n + 1)):
        for i in range(max(0, i0 - n), min(grid.nx, i0 + n + 1)):
            cx, cy = grid.centre(j, i)
            d = math.hypot(cx - x, cy - y)
            if d > radius:
                continue
            for k in range(Z.shape[0]):
                if mask[k, j, i] and (best is None or d < best[1] - 1e-9):
                    best = ((k, j, i), d)
    return best if best else (None, None)


def display(survey_, mode):
    """For the map and the reasons: per cell the class, the height and whether it is reached, in one mode."""
    Z, CODE, DEPTH = survey_["Z"], survey_["CODE"], survey_["DEPTH"]
    K, ny, nx = Z.shape
    cls = np.full((ny, nx), VOID, np.int8)
    z = np.full((ny, nx), np.nan, np.float32)
    reached = np.zeros((ny, nx), bool)
    # the top layer first, then any standable layer, then the reached one, each overriding the last
    present = ~np.isnan(Z)
    order = [("top", None)] + [("ok", k) for k in reversed(range(K))] + [("reach", k) for k in reversed(range(K))]
    for kind, k in order:
        if kind == "top":
            for kk in reversed(range(K)):
                sel = present[kk]
                code = CODE[kk]
                c = np.where(code == L_STAND, WALK, 0).astype(np.int8)
                for lc, mc in LAYER_CLASS.items():
                    c[code == lc] = mc
                cls[sel] = c[sel]
                z[sel] = Z[kk][sel]
            continue
        sel = (mode.ok[k] if kind == "ok" else mode.reach[k])
        cls[sel] = WALK
        z[sel] = Z[k][sel]
        if kind == "reach":
            reached |= sel
    # water classes, and which standable cells have no neighbour within a step
    for k in range(K):
        on = (~np.isnan(z)) & (np.abs(Z[k] - z) < 1e-4) & (cls == WALK)
        cls[on & (DEPTH[k] > 0.0)] = SHALLOW
        cls[on & (DEPTH[k] > DEEP)] = DEEPW
    stand = mode.ok.any(axis=0) | (cls == DEEPW)
    moves = np.zeros((ny, nx), bool)
    for n in range(8):
        for k in range(K):
            moves |= np.logical_or.reduce(mode.E[n][k])
    cls[stand & ~moves & ~reached & (cls == WALK)] = STEP
    # headroom: a floor under a ceiling lower than the capsule, that the reached ground leads into within a step
    cover = survey_["COVER"]
    walked = np.where(reached, z, np.nan)
    low = np.zeros((ny, nx), bool)
    for _ in range(64):
        before = low.sum()
        src = np.where(low, cover, walked)
        for di, dj in D8:
            nb = look(src, di, dj, np.nan)
            low |= ~reached & (np.abs(nb - cover) <= mode.step)
        if low.sum() == before:
            break
    cls[low] = HEADROOM
    return cls, z, reached


def barrier_path(grid, cls, z, ok_cls, a, b, step):
    """What a path from a to b (world xy) must get over, when getting over things it may not is allowed at a
    cost: runs of cells it may not enter, as (class, metres, start point), the longest first, and the steps it
    must climb that are higher than the step offset, as (height, point), the highest first."""
    ja, ia = grid.index(*a)
    jb, ib = grid.index(*b)
    if not (grid.inside(ja, ia) and grid.inside(jb, ib)):
        return [], []
    nx, ny = grid.nx, grid.ny
    cost_of = np.full(9, 25.0)          # a metre of a cell it may not enter
    cost_of[VOID] = 60.0
    for c in ok_cls:
        cost_of[c] = 1.0
    too_high = 10.0                     # one step higher than the step offset
    cl = cls.ravel().tolist()
    zz = np.nan_to_num(z, nan=-1e6).ravel().tolist()
    cost = [float(cost_of[c]) for c in cl]
    start, goal = ja * nx + ia, jb * nx + ib
    best = {start: 0.0}
    came = {}
    heap = [(0.0, start)]
    while heap:
        f, node = heapq.heappop(heap)
        if node == goal:
            break
        if f > best.get(node, float("inf")) + math.hypot(node % nx - ib, node // nx - jb) * grid.cell + 1e-9:
            continue
        g = best[node]
        j, i = divmod(node, nx)
        for di, dj in D8:
            j2, i2 = j + dj, i + di
            if not (0 <= j2 < ny and 0 <= i2 < nx):
                continue
            nb = j2 * nx + i2
            d = grid.cell * (1.4142135 if di and dj else 1.0)
            climb = cost[nb] == 1.0 and cost[node] == 1.0 and abs(zz[nb] - zz[node]) > step
            g2 = g + d * cost[nb] + (too_high if climb else 0.0)
            if g2 < best.get(nb, float("inf")):
                best[nb] = g2
                came[nb] = node
                heapq.heappush(heap, (g2 + math.hypot(i2 - ib, j2 - jb) * grid.cell, nb))
    if goal not in best:
        return [], []
    path = [goal]
    while path[-1] in came:
        path.append(came[path[-1]])
    path.reverse()
    steps = []
    for p, q in zip(path[:-1], path[1:]):
        if cost[p] == 1.0 and cost[q] == 1.0 and abs(zz[q] - zz[p]) > step:
            j, i = divmod(q, nx)
            steps.append((round(zz[q] - zz[p], 2), [round(v, 1) for v in grid.centre(j, i)]))
    steps.sort(key=lambda s: -abs(s[0]))
    runs = []
    cur = None
    for p in path:
        c = cl[p]
        if cost[p] == 1.0:
            cur = None
            continue
        j, i = divmod(p, nx)
        if cur is None or cur[0] != c:
            cur = [c, 0.0, grid.centre(j, i)]
            runs.append(cur)
        cur[1] += grid.cell
    runs.sort(key=lambda r: -r[1])
    return [(CLASS_KEYS[c], round(m, 1), [round(v, 1) for v in p]) for c, m, p in runs], steps


def components(mask, limit=8):
    """The connected patches of a mask (8-neighbours), the largest first: (size, cells as (j, i) arrays)."""
    seen = np.zeros(mask.shape, bool)
    out = []
    js, is_ = np.nonzero(mask)
    for j0, i0 in zip(js.tolist(), is_.tolist()):
        if seen[j0, i0]:
            continue
        stack = [(j0, i0)]
        seen[j0, i0] = True
        cells = []
        while stack:
            j, i = stack.pop()
            cells.append((j, i))
            for di, dj in D8:
                j2, i2 = j + dj, i + di
                if 0 <= j2 < mask.shape[0] and 0 <= i2 < mask.shape[1] and mask[j2, i2] and not seen[j2, i2]:
                    seen[j2, i2] = True
                    stack.append((j2, i2))
        out.append(cells)
    out.sort(key=lambda c: -len(c))
    return out[:limit], len(out)


def examples(grid, cells, n=4):
    """A few points spread along a patch of cells."""
    cells = sorted(cells)
    pick = [cells[int(round(t * (len(cells) - 1)))] for t in ([0.5] if n == 1 else np.linspace(0, 1, n))]
    seen, out = set(), []
    for j, i in pick:
        if (j, i) not in seen:
            seen.add((j, i))
            out.append([round(v, 1) for v in grid.centre(j, i)])
    return out


def main():
    args = parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    zone = vc.load_json(args.zone)
    ctl, ctl_src = read_controller()
    step = ctl["step_offset"]
    drop = max(step, args.drop) if args.drop is not None else step
    t_start = time.time()

    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(args.blend))
    dg = bpy.context.evaluated_depsgraph_get()
    rules = vc.exporter_rules()
    colliders = [ob for ob, _g, c in vc.unity_objects(rules) if c]
    waters = [bpy.data.objects[n] for n in WATER_OBJECTS if n in bpy.data.objects]
    print("colliders: %s" % ", ".join(ob.name for ob in colliders))
    bvh, owner, ztop = build_bvh(colliders, dg)
    if bvh is None:
        raise SystemExit("no colliders in the scene")
    wbvh = build_bvh(waters, dg)[0] if waters else None
    trunks = forest_trunks() if args.trees else []
    names = [ob.name for ob in colliders]
    sq = zone["transform"]["art_square"]
    grid = Grid(sq["x"], sq["y"], args.cell, args.margin)
    print("grid %d x %d cells of %.2f m; capsule r %.2f h %.2f, slope %.0f, step %.2f%s" % (
        grid.nx, grid.ny, grid.cell, ctl["radius"], ctl["height"], ctl["slope_limit"], step,
        ", %d trunks" % len(trunks) if trunks else ""), flush=True)
    sv = survey(grid, bvh, owner, ztop + 5.0, wbvh, trunks, ctl)
    Z, CODE, DEPTH = sv["Z"], sv["CODE"], sv["DEPTH"]
    K = Z.shape[0]
    stand = CODE == L_STAND
    boundary = zone.get("boundary") or []
    in_boundary = polygon_mask(grid.X, grid.Y, [tuple(p) for p in boundary]) if boundary else np.ones(grid.X.shape, bool)
    band = zone.get("ford_band") or []
    near_band = polyline_distance(grid.X, grid.Y, band) <= BAND if band else np.zeros(grid.X.shape, bool)
    wet = (~np.isnan(sv["WATER"])) & (DEPTH.max(axis=0) > 0.0)

    # ---- reachability, today and intended
    spawn = zone["spawn"]["pos"]
    modes = {}
    for name in MODES:
        ok = stand.copy() if name == "today" else stand & (DEPTH <= DEEP)
        E = edges(Z, ok, step, drop)
        seed, d = snap(grid, Z, ok, *spawn)
        reach = flood(E, [seed] if seed else [], Z.shape)
        modes[name] = Mode(name, ok, E, reach, seed, step)
        modes[name].seed_snap = d
        print("%-8s reachable %d cells (%.0f m2, with the %g m margin round the zone square)" % (
            name, modes[name].any.sum(), modes[name].any.sum() * grid.cell ** 2, args.margin), flush=True)

    report = dict(
        about="walkcheck.py: can Hearthfield Ford be walked with the game's character controller (see the script's "
              "docstring for the rules). Coordinates are Blender metres, x east, y north. 'today' is Unity as it "
              "is (water has no collider, so deep water is walked on its bed); 'intended' blocks deep water.",
        blend=os.path.abspath(args.blend), zone=os.path.abspath(args.zone),
        controller=dict(ctl, **ctl_src, drop=drop, note="the game's capsule from SpeedTest.cs, not the area "
                                                         "builder's (radius 0.3, slope 50)"),
        model=dict(cell=grid.cell, grid=[grid.nx, grid.ny], x=[round(grid.x0, 2), round(grid.x0 + grid.nx * grid.cell, 2)],
                   y=[round(grid.y0, 2), round(grid.y0 + grid.ny * grid.cell, 2)], margin=args.margin,
                   foot_rest_radius=round(ctl["radius"] * math.sin(math.radians(ctl["slope_limit"])), 3),
                   foot_sag=round(ctl["radius"] * (1 - math.cos(math.radians(ctl["slope_limit"]))), 3),
                   body_clearance=round(ctl["radius"] - ctl["skin_width"], 3), deep_water=DEEP, snap=SNAP,
                   ford_band=BAND, layers=K, cells_with_more_layers=sv["dropped"], trees=bool(args.trees),
                   trunks=len(trunks), colliders=names, collider_rules=dict(
                       groups=list(rules["COLLIDER_GROUPS"]), no_collider=sorted(rules["NO_COLLIDER"]),
                       read_from_exporter=rules["read_from_exporter"]), water=[w.name for w in waters]),
        counts={}, modes={}, crossings={}, reserved={}, checks=[])

    # ---- counts by class (each cell once, as the map shows it)
    shown = {}
    for name, mode in modes.items():
        cls, z, reached = display(sv, mode)
        shown[name] = (cls, z, reached)
        inside = grid.square
        report["counts"][name] = dict(
            cells_in_square=int(inside.sum()),
            by_class={CLASS_KEYS[c]: int(((cls == c) & inside).sum()) for c in range(9)},
            reachable_cells=int((reached & inside).sum()),
            reachable_m2=round(float((reached & inside).sum()) * grid.cell ** 2, 1),
            standable_unreachable_cells=int((mode.ok.any(axis=0) & ~reached & inside).sum()))

    # ---- routes
    owner_name = lambda idx: names[idx] if 0 <= idx < len(names) else "?"  # noqa: E731
    for name, mode in modes.items():
        cls, z, reached = shown[name]
        ok_cls = (WALK, SHALLOW, DEEPW) if name == "today" else (WALK, SHALLOW)
        flatz = np.nan_to_num(Z, nan=-1e6).ravel().tolist()
        routes = {}
        for rname, pts in sorted(zone.get("routes", {}).items()):
            segs = []
            for a, b in zip(pts[:-1], pts[1:]):
                seg = dict(start=a, end=b)
                sa, da = snap(grid, Z, mode.reach, *a)
                sb, db = snap(grid, Z, mode.reach, *b)
                seg["snap"] = [None if da is None else round(da, 2), None if db is None else round(db, 2)]
                path = None
                if sa and sb:
                    path = astar(grid, flatz, mode.bits(), K, sa, sb)
                if path:
                    pz = [float(Z[k, j, i]) for k, j, i in path]
                    on = sorted({owner_name(int(sv["BY"][k, j, i])) for k, j, i in path})
                    length = sum(math.hypot(grid.xs[p[2]] - grid.xs[q[2]], grid.ys[p[1]] - grid.ys[q[1]])
                                 for p, q in zip(path[:-1], path[1:]))
                    seg.update(ok=True, metres=round(float(length), 1),
                               max_step=round(max([abs(b2 - a2) for a2, b2 in zip(pz[:-1], pz[1:])] or [0.0]), 2),
                               on=on, path=[[round(float(grid.xs[i]), 2), round(float(grid.ys[j]), 2), round(float(Z[k, j, i]), 2)]
                                            for k, j, i in path[::max(1, len(path) // 60)]] + [
                                   [round(float(grid.xs[path[-1][2]]), 2), round(float(grid.ys[path[-1][1]]), 2),
                                    round(float(Z[path[-1]]), 2)]])
                else:
                    why = []
                    for p, s in ((a, sa), (b, sb)):
                        if s is None:
                            j, i = grid.index(*p)
                            if not grid.inside(j, i):
                                what = "outside the grid"
                            elif mode.ok[:, j, i].any() or (name == "today" and cls[j, i] in (WALK, SHALLOW, DEEPW)):
                                what = "%s not reached from the spawn" % CLASS_KEYS[int(cls[j, i])]
                            else:
                                what = CLASS_KEYS[int(cls[j, i])]
                            why.append("no reachable cell within %g m of (%g, %g) (%s)" % (SNAP, p[0], p[1], what))
                    runs, steps = barrier_path(grid, cls, z, ok_cls, a, b, step)
                    over = ["%s for %g m from (%g, %g)" % (c, m, p[0], p[1]) for c, m, p in runs[:3]]
                    over += ["a step of %.2f m %s at (%g, %g)" % (abs(h), "up" if h > 0 else "down", p[0], p[1])
                             for h, p in steps[:2]]
                    if over:
                        why.append("the way there must get over " + "; ".join(over))
                    if not why:
                        why.append("not connected (a one-way drop?)")
                    seg.update(ok=False, reason="; ".join(why), barriers=runs[:6],
                               steps=[dict(height=h, at=p) for h, p in steps[:6]])
                segs.append(seg)
            n_ok = sum(1 for s in segs if s["ok"])
            routes[rname] = dict(ok=n_ok == len(segs), segments=segs, passed=n_ok, of=len(segs),
                                 metres=round(sum(s.get("metres", 0.0) for s in segs), 1))
        mode.routes = routes

    # ---- leaks, crossings
    far_pt, near_pt = spawn, (zone.get("road") or [[0.7, -1.5]])[0]
    gate = zone.get("gate")
    at_gate = np.zeros(grid.X.shape, bool)
    if gate:
        # the cells by the gate: within half its width (and two cells) of where the road leaves the square
        gx, gy = gate["pos"]
        at_gate = np.hypot(grid.X - gx, grid.Y - gy) <= gate.get("width", 0.0) / 2.0 + 2.0 * grid.cell
    for name, mode in modes.items():
        cls, z, reached = shown[name]
        outside = reached & ~in_boundary
        # the way on: patches out of the zone square, reached through the gate (see the top of this file)
        way_on = np.zeros(outside.shape, bool)
        for cells in components(outside, limit=None)[0]:
            js, is_ = np.array(cells).T
            if not grid.square[js, is_].any() and at_gate[js, is_].any():
                way_on[js, is_] = True
        leak = outside & ~way_on
        comps, ncomp = components(leak)
        leaks = dict(cells=int(leak.sum()), m2=round(float(leak.sum()) * grid.cell ** 2, 1), patches=ncomp,
                     largest=[dict(cells=len(c), m2=round(len(c) * grid.cell ** 2, 1), at=examples(grid, c, 3))
                              for c in comps[:6]],
                     outside_square_cells=int((reached & ~grid.square).sum()),
                     beyond_gate=dict(cells=int(way_on.sum()), m2=round(float(way_on.sum()) * grid.cell ** 2, 1),
                                      to=(gate or {}).get("to")))
        # the river: does the far bank (the spawn's) reach the near bank (where the road starts)?
        far, _ = snap(grid, Z, mode.reach, *far_pt)
        near_any, dn = snap(grid, Z, mode.ok, *near_pt)
        connected = bool(near_any and mode.reach[near_any])
        # and without the ford band?
        blocked = np.broadcast_to(near_band, Z.shape)
        from_far = flood(mode.E, [far] if far and not near_band[far[1], far[2]] else [], Z.shape, blocked).any(axis=0)
        from_near = flood(mode.E, [near_any] if near_any and not near_band[near_any[1], near_any[2]] else [], Z.shape,
                          blocked).any(axis=0)
        outside_band = bool(near_any is not None and from_far[near_any[1], near_any[2]])
        crossing = wet & from_far & from_near & ~near_band
        ccomps, nc = components(crossing)
        mode.crossing_mask = crossing
        mode.leak_mask = leak
        report["crossings"][name] = dict(
            far_bank=far_pt, near_bank=near_pt, near_snap=None if dn is None else round(dn, 2),
            connected=connected, connected_outside_band=outside_band,
            wet_cells_crossable_outside_band=int(crossing.sum()),
            m2=round(float(crossing.sum()) * grid.cell ** 2, 1),
            examples=[p for c in ccomps[:4] for p in examples(grid, c, 3)][:8])
        report["modes"][name] = dict(title=MODE_TITLES[name],
                                     seed=None if mode.seed is None else [round(v, 2) for v in grid.centre(*mode.seed[1:])],
                                     seed_snap=None if mode.seed_snap is None else round(mode.seed_snap, 2),
                                     reachable_m2=report["counts"][name]["reachable_m2"], leaks=leaks, routes=mode.routes)

    # ---- reserved spots (intended)
    mode = modes["intended"]
    spots = {}
    for spot in zone.get("reserved", []):
        p = spot["pos"]
        reach_r = {"circle": spot.get("r", 0.0) + 1.0, "box": max(spot.get("size", [0, 0])) / 2.0 + 2.0}.get(spot.get("kind"), SNAP)
        node, d = snap(grid, Z, mode.reach, p[0], p[1], max(reach_r, SNAP))
        spots[spot["name"]] = dict(ok=node is not None, nearest=None if d is None else round(d, 2), within=round(max(reach_r, SNAP), 2))
    report["reserved"] = spots

    # ---- the checks
    checks = []

    def check(name, ok, line):
        checks.append(dict(name=name, ok=bool(ok), verdict=("PASS " if ok else "FAIL ") + name + ": " + line))
    it, td = modes["intended"], modes["today"]
    if it.seed is not None:
        sx, sy = grid.centre(*it.seed[1:])
        check("spawn", it.seed_snap <= 1.0, "(%g, %g) stands on walkable ground at z %.2f, %.2f m from the spawn point"
              % (sx, sy, Z[it.seed], it.seed_snap))
    else:
        check("spawn", False, "no walkable ground within %g m of (%g, %g)" % (SNAP, spawn[0], spawn[1]))
    for rname, r in sorted(it.routes.items()):
        if r["ok"]:
            check(rname, True, "%d segments, %.0f m, deep water blocked" % (r["of"], r["metres"]))
        else:
            bad = [(n, s) for n, s in enumerate(r["segments"]) if not s["ok"]]
            n, s = bad[0]
            check(rname, False, "%d of %d segments fail; first: %d (%g, %g) to (%g, %g): %s" % (
                len(bad), r["of"], n + 1, s["start"][0], s["start"][1], s["end"][0], s["end"][1], s["reason"]))
    missing = [k for k, v in spots.items() if not v["ok"]]
    check("reserved", not missing, "%d of %d reserved spots reachable%s" % (
        len(spots) - len(missing), len(spots), (": not " + ", ".join(missing)) if missing else ""))
    doors = door_check(grid, modes["intended"], ctl)
    report["doors"] = doors
    shut = [k for k, v in doors.items() if not v["ok"]]
    check("doors", bool(doors) and not shut, "%d of %d doors have a clear apron %g m deep, reached%s" % (
        len(doors) - len(shut), len(doors), DOOR_APRON, (": not " + ", ".join(
            "%s (%d of %d cells, e.g. (%g, %g))" % (k, len(doors[k]["bad"]), doors[k]["cells"],
                                                   *(doors[k]["bad"][0] if doors[k]["bad"] else (0, 0)))
            for k in shut)) if shut else ""))
    report["lanes"] = lane_widths(grid, zone, modes["intended"], ctl)
    for name, title in (("intended", "deep water blocked"), ("today", "Unity today")):
        lk = report["modes"][name]["leaks"]
        bg = lk["beyond_gate"]
        check("leaks_" + name, lk["cells"] == 0, "%d reachable cells (%.0f m2) outside the boundary (%s)%s%s" % (
            lk["cells"], lk["m2"], title, ("; largest patches at " + ", ".join(
                "(%g, %g) %.0f m2" % (p["at"][0][0], p["at"][0][1], p["m2"]) for p in lk["largest"][:3])) if lk["cells"] else "",
            ("; not counted: %.0f m2 beyond the gate, the way on to %s" % (bg["m2"], bg["to"] or "the next zone"))
            if bg["cells"] else ""))
    cr = report["crossings"]["intended"]
    check("ford", cr["connected"], "with deep water blocked the far bank (%g, %g) %s the near bank (%g, %g)" % (
        far_pt[0], far_pt[1], "reaches" if cr["connected"] else "does not reach", near_pt[0], near_pt[1]))
    for name, title in (("intended", "deep water blocked"), ("today", "Unity today, water has no collider")):
        cr = report["crossings"][name]
        bad = cr["connected_outside_band"] or cr["wet_cells_crossable_outside_band"] > 0
        if bad:
            line = "the banks connect away from the ford band; %.0f m2 of water outside it can be crossed, e.g. at %s" % (
                cr["m2"], ", ".join("(%g, %g)" % tuple(p) for p in cr["examples"][:3]))
        elif cr["connected"]:
            line = "the river is crossed only within %g m of the ford band" % BAND
        else:
            line = "no crossing at all, so none outside the ford band (see ford)"
        check("river_" + name, not bad, "%s: %s" % (title, line))
    report["checks"] = checks
    failed = [c for c in checks if not c["ok"]]
    report["verdict"] = "PASS: all %d checks" % len(checks) if not failed else "FAIL: %d of %d checks (%s)" % (
        len(failed), len(checks), ", ".join(c["name"] for c in failed))
    report["seconds"] = round(time.time() - t_start, 1)

    # ---- the walk mask for the server
    report["walkmask"] = write_walkmask(os.path.join(out, "zone_walkmask.json"), grid, zone, modes["intended"], spawn)

    with open(os.path.join(out, "walk.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    draw_map(os.path.join(out, "walkmap.png"), grid, zone, modes, shown, in_boundary, report, args)
    for c in checks:
        print(c["verdict"])
    for name, lane in sorted(report["lanes"].items()):
        print("lane %-28s reached ground %.2f m wide at its narrowest (about %.2f m clear), at (%g, %g); %.2f m on "
              "average" % (name, lane["narrowest"], lane["clear"], lane["at"][0], lane["at"][1], lane["mean"]))
    print(report["verdict"])
    print("walk.json, walkmap.png and zone_walkmask.json in %s (%.0f s)" % (out, time.time() - t_start))
    if failed and not args.exit_zero:
        sys.exit(2)


def write_walkmask(path, grid, zone, mode, spawn):
    """The intended walkable mask in server coordinates, 1 m cells, run-length encoded."""
    to_server, to_art = vc.zone_transform(zone)
    sq = zone["transform"]["art_square"]
    corners = [to_server(x, y) for x in sq["x"] for y in sq["y"]]
    X0, X1 = math.floor(min(c[0] for c in corners)), math.ceil(max(c[0] for c in corners))
    Z0, Z1 = math.floor(min(c[1] for c in corners)), math.ceil(max(c[1] for c in corners))
    nX, nZ = int(X1 - X0), int(Z1 - Z0)
    sub = max(1, int(round(1.0 / grid.cell)))
    off = (np.arange(sub) + 0.5) / sub
    count = np.zeros((nX, nZ), np.int32)
    reach = mode.any
    iX, iZ = np.meshgrid(np.arange(nX), np.arange(nZ), indexing="ij")
    for a in off:
        for b in off:
            sx, sz = X0 + iX + a, Z0 + iZ + b
            ax, ay = to_art(sx, sz)
            i = np.floor((ax - grid.x0) / grid.cell).astype(int)
            j = np.floor((ay - grid.y0) / grid.cell).astype(int)
            inside = (i >= 0) & (i < grid.nx) & (j >= 0) & (j < grid.ny)
            hit = np.zeros(i.shape, bool)
            hit[inside] = reach[j[inside], i[inside]]
            count += hit
    walk = (count * 2 >= sub * sub).ravel()
    runs, cur, n = [], False, 0
    for v in walk.tolist():
        if v == cur:
            n += 1
        else:
            runs.append(n)
            cur, n = v, 1
    runs.append(n)
    doc = dict(
        about="Where a character may stand in the Ford zone, from walkcheck.py: cells reachable from the spawn with the "
              "game's capsule when deep water blocks (the intended rule). For a later Orthea.Sim task.",
        frame="server", cell=1.0, x=[X0, X1], z=[Z0, Z1], size=[nX, nZ],
        order="row-major, x then z: index = ix * %d + iz; cell (ix, iz) covers x %d+ix .. +1 and z %d+iz .. +1" % (nZ, X0, Z0),
        encoding="runs: alternating run lengths over that order, starting with not walkable (the first run may be 0)",
        rule="walkable when at least half of the %d x %d art cells of %.2f m inside it are reachable" % (sub, sub, grid.cell),
        transform=zone["transform"], spawn_server=[round(v, 2) for v in to_server(*spawn)],
        walkable_cells=int(walk.sum()), runs=runs)
    with open(path, "w") as fh:
        json.dump(doc, fh)
    return dict(path=path, walkable_cells=int(walk.sum()), size=[nX, nZ], x=[X0, X1], z=[Z0, Z1])


# ============================================================== the map
COLOURS = {
    VOID: (14, 14, 18), WALK: (236, 236, 226), SHALLOW: (125, 200, 245), DEEPW: (45, 95, 205), SLOPE: (235, 140, 35),
    SOLID: (190, 50, 45), HEADROOM: (165, 85, 205), STEP: (235, 210, 60), TREE: (30, 125, 60)}


def class_picture(grid, cls, reached, mode, scale):
    """The map's raster: a colour per cell, darker where a standable cell is not reached, rows from the north."""
    pal = np.zeros((9, 3), np.float32)
    for c, rgb in COLOURS.items():
        pal[c] = rgb
    img = pal[cls]
    standish = np.isin(cls, (WALK, SHALLOW, DEEPW)) & ~reached
    img[standish] = img[standish] * 0.45 + np.array((70, 70, 80), np.float32) * 0.25
    if mode.name == "intended":
        deep = cls == DEEPW
        img[deep] = np.array((25, 45, 100), np.float32)
    img[mode.crossing_mask] = img[mode.crossing_mask] * 0.3 + np.array((255, 40, 40), np.float32) * 0.7
    img[mode.leak_mask] = img[mode.leak_mask] * 0.35 + np.array((255, 0, 200), np.float32) * 0.65
    out = ~grid.square
    img[out] = img[out] * 0.55 + np.array((90, 90, 100), np.float32) * 0.45
    img = img[::-1]
    return np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)


def draw_map(path, grid, zone, modes, shown, in_boundary, report, args):
    scale = args.map_scale or max(1, int(round(4.0 * grid.cell)))
    pw, ph = grid.nx * scale, grid.ny * scale
    gap, head, foot = 12, 64, 118
    w, h = 2 * pw + 3 * gap, head + ph + foot
    raster = np.full((h, w, 3), 30, np.float32)
    mpp = grid.cell / scale
    steps = []
    title = "Hearthfield Ford walk check: %s. capsule r %.2f h %.2f, slope %.0f deg, step %.2f m%s; cells %.2f m" % (
        report["verdict"], report["controller"]["radius"], report["controller"]["height"],
        report["controller"]["slope_limit"], report["controller"]["step_offset"], ", trunks block" if args.trees else "",
        grid.cell)
    steps.append(["text", [gap, 10], title[:220], [240, 240, 240], 15, None, "lt"])
    cx = grid.x0 + grid.nx * grid.cell / 2
    cy = grid.y0 + grid.ny * grid.cell / 2
    xr = (grid.x0, grid.x0 + grid.nx * grid.cell)
    yr = (grid.y0, grid.y0 + grid.ny * grid.cell)
    route_colours = [(255, 255, 255), (255, 230, 0), (0, 235, 255), (255, 120, 220), (140, 255, 120)]
    for n, name in enumerate(MODES):
        mode = modes[name]
        cls, z, reached = shown[name]
        ox, oy = gap + n * (pw + gap), head
        raster[oy:oy + ph, ox:ox + pw] = class_picture(grid, cls, reached, mode, scale)
        to_px = draw2d.top_down(cx, cy, mpp, pw, ph, ox, oy)
        steps.append(["text", [ox, head - 22], MODE_TITLES[name] + ": %.0f m2 reachable" % report["counts"][name]["reachable_m2"],
                      [230, 230, 230], 14, None, "lt"])
        steps += draw2d.grid_steps(to_px, mpp, xr, yr, (ox, oy, pw, ph), step=10.0, size=11)
        zsteps = draw2d.zone_steps(dict(boundary=zone.get("boundary"), ford_band=zone.get("ford_band"),
                                        gate=zone.get("gate"), spawn=zone.get("spawn"),
                                        transform=zone.get("transform")), to_px, mpp, detail=False, size=11,
                                   bounds=(ox, oy, ox + pw, oy + ph),
                                   keep_clear=[(ox, oy, ox + pw, oy + 20), (ox, oy, ox + 40, oy + ph)])
        steps += zsteps
        starts = {}
        for rn, (rname, r) in enumerate(sorted(mode.routes.items())):
            colour = list(route_colours[rn % len(route_colours)])
            for s in r["segments"]:
                if s["ok"]:
                    pts = [to_px(p[0], p[1]) for p in s["path"]]
                    steps += draw2d.stroke(pts, colour, 2.0)
                else:
                    a, b = to_px(*s["start"]), to_px(*s["end"])
                    steps += draw2d.dashes([a, b], [255, 40, 40], 3.0, 7, 5)
                    for p in (s["start"], s["end"]):
                        q = to_px(*p)
                        steps.append(["line", [[q[0] - 6, q[1] - 6], [q[0] + 6, q[1] + 6]], [255, 40, 40], 3.0])
                        steps.append(["line", [[q[0] - 6, q[1] + 6], [q[0] + 6, q[1] - 6]], [255, 40, 40], 3.0])
            # the route's name under its start, below the spawn's name, stacked where routes start together
            first = r["segments"][0]["start"]
            q = to_px(*first)
            key = (round(q[0] / 10.0), round(q[1] / 10.0))
            k = starts[key] = starts.get(key, -1) + 1
            steps.append(["text", [q[0] + 8, q[1] + 22 + 14 * k], "%s %s" % (rname, "ok" if r["ok"] else "FAIL"),
                          colour if r["ok"] else [255, 80, 80], 12, [0, 0, 0, 170], "lt"])
        near = report["crossings"][name]["near_bank"]
        q = to_px(*near)
        steps.append(["circle", q, 5, [0, 0, 0], [0, 235, 255], 2])
        steps.append(["text", [q[0] - 8, q[1] + 6], "near bank", [0, 235, 255], 11, [0, 0, 0, 170], "rt"])
    # the legend
    ly = head + ph + 12
    items = [(COLOURS[WALK], "walkable, reached"), ((112, 112, 122), "walkable, not reached"),
             (COLOURS[SHALLOW], "shallow water (0.5 m or less)"), (COLOURS[DEEPW], "deep water, walked (today)"),
             ((25, 45, 100), "deep water, blocked (intended)"), (COLOURS[SLOPE], "too steep"), (COLOURS[SOLID], "solid"),
             (COLOURS[HEADROOM], "headroom"), (COLOURS[STEP], "isolated by steps"), (COLOURS[TREE], "tree trunk"),
             (COLOURS[VOID], "void: no ground"), ((255, 0, 200), "leak: reached outside the boundary"),
             ((255, 40, 40), "river crossed outside the ford band"), ((150, 150, 160), "outside the zone square (dimmed)")]
    per_row = 5
    for n, (rgb, text) in enumerate(items):
        x = gap + (n % per_row) * 330
        y = ly + (n // per_row) * 24
        steps.append(["poly", [[x, y], [x + 18, y], [x + 18, y + 14], [x, y + 14]], [200, 200, 200], list(rgb), 1])
        steps.append(["text", [x + 24, y + 7], text, [225, 225, 225], 12, None, "lm"])
    steps.append(["text", [gap, h - 10], "lines: yellow boundary, cyan ford band (3 m) and gate, white spawn; routes "
                  "R1-R4 drawn where they pass, red dashes with crosses where a segment fails; grid 10 m",
                  [200, 200, 200], 12, None, "lb"])
    base = path + ".base.png"
    draw2d.write_png(base, raster)
    draw2d.draw([dict(size=[w, h], background=[30, 30, 30], steps=[["image", base, [0, 0, w, h]]] + steps, out=path)],
                os.path.dirname(path))
    os.remove(base)


if __name__ == "__main__":
    main()
