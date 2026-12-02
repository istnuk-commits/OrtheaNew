"""What a view of Hearthfield Ford costs in Unity: the triangles and draw calls its camera would draw there, and
the triangles that would cast shadows near it.

    <blender python> tricount.py --blend scene.blend [--views a,b | --set probes_core] --out FILE.json [--exit-zero]

The views are those of views.json, set up with the same code as render_views.py and build_scene.py
(views_common.Stage): a view with a 'player' puts the Wanderer there (the falling snow is left out). What is
counted is what export_unity.py sends to Unity, as it sends it: every mesh object outside its skipped
collections, each with its evaluated mesh (modifiers applied, as the exporter's depsgraph has them), the
triangles of a two-sided material twice (the exporter writes a turned copy of each), and objects that share a
mesh each counted in full. Objects hidden from renders are left out, and so are the tree prototypes and the
Atmosphere collection whatever the exporter does with them.

For each view:
  main     every object whose world bounding box meets what the camera sees. The box is the one Unity culls
           with: the mesh's own box turned into the world and boxed again. The camera is Unity's (near 0.08 m,
           far 1400 m) with the view's lens on a 36 mm wide 16:9 picture. The mirror-only group is left out:
           the game camera does not draw it. The sky dome (export_unity.sky_dome, always drawn) is added as
           the group 'Sky'.
  shadow   the objects that cast shadows in Unity (all but the RiverWater and Moon meshes, the mirror-only
           group and what the exporter marks as casting none) whose box comes within 60 m of the camera, seen
           or not. The same count at 90 m, the shadow distance the Unity project sets today, is in the JSON as
           shadow_90m.
  draw calls  one per object per material it uses (a submesh of the exported mesh). This is before Unity's
           static batching, which merges objects that share a material, so it is an upper bound.
  trees    the forest goes to Unity as LODGroups (export_unity.tree_layout), and a tree counts as the LOD Unity
           draws at the view's camera: its prototype (LOD0), its lighter LOD1 or its cards (LOD2), or nothing
           beyond the cull distance (build_scene.TREE_LOD; each tree carries where it switches as lod_at, and
           a tree beyond build_scene.FAR_REACH is only ever its cards). Unity picks the LOD by the height the
           tree shows on the screen, so a view with a longer lens than the game camera's switches further off,
           as Unity would. In the shadow pass a tree at LOD0 casts with its LOD1 (the builder's shadow proxy), a
           tree at LOD1 with itself, and the cards cast none. The trees are drawn with GPU instancing, not
           batched: their draw calls are one per LOD mesh and material for every INSTANCES_PER_CALL trees that
           show it (a lower bound: Unity also splits instanced batches as it sorts what it draws). The JSON also
           gives each view's trees by LOD and what its forest would cost all at LOD0 (no LODGroups).
Plans are counted too (their orthographic box from above, the trees at LOD0), but they are not game views and
are not held to the budget.

Budget for the GTX 1050 laptop: main pass at most 2.0M triangles, shadow casters within 60 m at most 1.5M,
draw calls of the main pass at most about 1500 (the shadow pass's are listed beside them). The table marks each number over its budget with '!' and names the views over
budget. The exit code is 2 when a game view is over budget (0 with --exit-zero).

Not counted: the Crest water's own surface and its draw calls, the smoke and other particles, post effects, and
the repeats of the shadow casters (the moon's shadow has 4 cascades, and the lantern's point light draws its
casters into 6 cube faces within its reach); each of those draws the casters again.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

import views_common as vc  # noqa: E402

NEAR, FAR = 0.08, 1400.0            # the Unity camera's clip planes (HearthfieldFordBuilder.cs)
SHADOW_REACH = 60.0                 # shadow casters are counted this far from the camera
SHADOW_DISTANCE_UNITY = 90.0        # the shadow distance the Unity project sets today (QualitySettings)
BUDGET = dict(main_tris=2000000, shadow_tris=1500000, draw_calls=1500)
SKY_DOME_TRIS = 96 * 48 * 2         # export_unity.sky_dome: 96 by 48 quads, one material, no shadow
INSTANCES_PER_CALL = 500            # GPU instancing: the instances one draw call takes (Unity's 64 KB constant
                                    # buffer holds two matrices for each of about 500)
EXCLUDE_COLLECTIONS = {"TreeProtos", "Atmosphere"}
GROUPS = ("Terrain", "Props", "Village", "Forest", "Backdrop", "Character", "Sky")


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--blend", required=True, help="the saved scene (build_scene.py --save)")
    ap.add_argument("--out", required=True, help="the JSON file to write")
    ap.add_argument("--views", default=None, help="view names, comma separated")
    ap.add_argument("--set", default=None, help="a set of views from views.json (default probes_core)")
    ap.add_argument("--views-json", default=vc.VIEWS_JSON)
    ap.add_argument("--exit-zero", action="store_true", help="exit 0 even when a view is over budget")
    return ap.parse_args(argv)


# ============================================================== what each object costs
def rendered_collections(view_layer):
    """The collections whose objects render: neither they nor a parent hidden from renders or left out of
    the view layer."""
    on = set()

    def walk(lc):
        if lc.exclude or lc.collection.hide_render:
            return
        on.add(lc.collection.name)
        for child in lc.children:
            walk(child)

    walk(view_layer.layer_collection)
    return on


def counted_objects(rules, view_layer):
    """(object, group) for each object Unity gets and draws, and the names of those left out as hidden."""
    on = rendered_collections(view_layer)
    kept, hidden = [], []
    for ob, group, _ in vc.unity_objects(rules):
        colls = {c.name for c in ob.users_collection}
        if colls & EXCLUDE_COLLECTIONS:
            continue
        if ob.hide_render or not colls & on:
            hidden.append(ob.name)
            continue
        kept.append((ob, group))
    return kept, hidden


def mesh_costs(objects, rules, dg):
    """(triangles, draw calls) of each object as export_unity.write_omesh writes its mesh: the evaluated mesh,
    the triangles of a two-sided material twice, and one submesh for each material that has triangles. Objects
    that share a mesh and have no modifiers share the count."""
    cache = {}
    out = []
    for ob in objects:
        key = ob.data.name if not ob.modifiers else None
        if key is not None and key in cache:
            out.append(cache[key])
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        mats = [m.name if m else "Default" for m in me.materials] or ["Default"]
        n = len(me.loop_triangles)
        index = np.zeros(n, np.int32)
        if n:
            me.loop_triangles.foreach_get("material_index", index)
        per = np.bincount(np.minimum(index, len(mats) - 1), minlength=len(mats))
        tris = sum(int(per[i]) * (2 if mats[i] in rules["TWO_SIDED"] else 1) for i in range(len(mats)))
        calls = int((per > 0).sum())
        ev.to_mesh_clear()
        cost = (tris, calls)
        if key is not None:
            cache[key] = cost
        out.append(cost)
    return out


def world_boxes(objects, dg):
    """Each object's world bounding box as Unity has it (renderer.bounds): the corners of its own box turned
    into the world, boxed again. Two (N, 3) arrays: the low and the high corners."""
    lo = np.zeros((len(objects), 3))
    hi = np.zeros((len(objects), 3))
    for k, ob in enumerate(objects):
        ev = ob.evaluated_get(dg)
        m = ev.matrix_world
        corners = np.array([tuple(m @ Vector(c)) for c in ev.bound_box])
        lo[k] = corners.min(axis=0)
        hi[k] = corners.max(axis=0)
    return lo, hi


def mesh_cost(me, rules):
    """(triangles, the materials that have triangles) of a plain mesh as Unity gets it: the triangles of a
    two-sided material twice."""
    me.calc_loop_triangles()
    mats = [m.name if m else "Default" for m in me.materials] or ["Default"]
    index = np.zeros(len(me.loop_triangles), np.int32)
    if len(index):
        me.loop_triangles.foreach_get("material_index", index)
    per = np.bincount(np.minimum(index, len(mats) - 1), minlength=len(mats))
    tris = sum(int(per[i]) * (2 if mats[i] in rules["TWO_SIDED"] else 1) for i in range(len(mats)))
    return tris, [mats[i] for i in range(len(mats)) if per[i] > 0]


class Trees:
    """The forest's LODGroups: which of the counted objects are trees, where each switches, and what each of its
    LODs costs (build_scene.build_tree_lods, export_unity.tree_layout)."""

    def __init__(self, objects, rules, scene):
        lod = scene.get("tree_lod")
        self.index = np.array([k for k, ob in enumerate(objects) if "lod1" in ob.data and "lod_at" in ob], np.int64)
        self.on = lod is not None and len(self.index) > 0
        if not self.on:
            return
        self.cull = float(lod["cull"])
        self.tan_game = math.tan(math.radians(float(lod["fov"]) / 2.0))
        trees = [objects[k] for k in self.index]
        self.near = np.array([ob["lod_at"][0] for ob in trees])
        self.card = np.array([ob["lod_at"][1] for ob in trees])
        self.only_card = np.array([ob.get("tree_class") == "distant" for ob in trees])
        self.ref = np.array([tuple(ob.matrix_world.translation) for ob in trees])
        self.ref[:, 2] += np.array([ob.data["tree_mid"] * ob.matrix_world.to_scale().z for ob in trees])
        costs = {}
        self.meshes, self.tris = [], []
        for level in range(3):
            names, tris = [], []
            for ob in trees:
                name = ob.data.name if level == 0 else ob.data["lod%d" % level]
                if name not in costs:
                    costs[name] = mesh_cost(bpy.data.meshes[name], rules)
                names.append(name)
                tris.append(costs[name][0])
            self.meshes.append(np.array(names))
            self.tris.append(np.array(tris, np.int64))
        self.materials = {name: mats for name, (_, mats) in costs.items()}

    def levels(self, pose):
        """The LOD Unity draws each tree at for a view: 0, 1, 2 (the cards) or 3 (culled)."""
        tan_view = vc.frustum_tans(pose)[1]
        d = np.linalg.norm(self.ref - np.array(tuple(pose["eye"])), axis=1) * tan_view / self.tan_game
        level = np.where(d < self.near, 0, np.where(d < self.card, 1, np.where(d < self.cull, 2, 3)))
        return np.where(self.only_card, np.where(d < self.cull, 2, 3), level)

    def calls(self, mask, meshes):
        """Instanced draw calls of the trees in a mask, each drawn with the mesh named in meshes."""
        total = 0
        for name, n in zip(*np.unique(meshes[mask], return_counts=True)):
            total += len(self.materials[name]) * int(math.ceil(n / float(INSTANCES_PER_CALL)))
        return total


# ============================================================== what a camera sees
def view_planes(pose, aspect=16.0 / 9.0):
    """The planes round what a view's camera sees, as rows (nx, ny, nz, d): a point p is on the seen side of
    a plane when n.p + d >= 0."""
    eye, rot = pose["eye"], pose["rot"]
    right = rot @ Vector((1.0, 0.0, 0.0))
    up = rot @ Vector((0.0, 1.0, 0.0))
    fwd = rot @ Vector((0.0, 0.0, -1.0))
    rows = []

    def plane(n, through):
        rows.append((n.x, n.y, n.z, -n.dot(through)))

    if pose["kind"] == "plan":
        w = pose["ortho"]
        h = w / aspect
        plane(right, eye - right * (w / 2.0))
        plane(-right, eye + right * (w / 2.0))
        plane(up, eye - up * (h / 2.0))
        plane(-up, eye + up * (h / 2.0))
        plane(fwd, eye + fwd)
        plane(-fwd, eye + fwd * (vc.PLAN_HEIGHT + 2000.0))
    else:
        tan_w, tan_h = vc.frustum_tans(pose, aspect)
        plane(right + fwd * tan_w, eye)
        plane(-right + fwd * tan_w, eye)
        plane(up + fwd * tan_h, eye)
        plane(-up + fwd * tan_h, eye)
        plane(fwd, eye + fwd * NEAR)
        plane(-fwd, eye + fwd * FAR)
    return np.array(rows)


def boxes_seen(planes, lo, hi):
    """Which boxes meet the space between the planes. A box is out when its corner furthest along a plane's
    normal is still on the wrong side of that plane (the test Unity's culling makes, so a box near a corner
    of the view can count as seen when it is not)."""
    seen = np.ones(len(lo), bool)
    for nx, ny, nz, d in planes:
        n = np.array((nx, ny, nz))
        far_corner = np.where(n >= 0.0, hi, lo)
        seen &= far_corner @ n + d >= 0.0
    return seen


def box_distance(point, lo, hi):
    """How far each box is from a point (0 for a point inside it)."""
    p = np.array(tuple(point))
    return np.linalg.norm(np.clip(p, lo, hi) - p, axis=1)


def tally(mask, tris, calls, groups, extra=None):
    """Triangles, objects, draw calls and triangles by group of the objects in a mask; extra is a (group,
    triangles, calls), or a list of them, added on top (the sky dome, the trees' instanced draw calls)."""
    by = {g: 0 for g in GROUPS}
    for g in set(groups[mask]):
        by[g] = int(tris[mask & (groups == g)].sum())
    total, ncalls = int(tris[mask].sum()), int(calls[mask].sum())
    for group, t, c in ([extra] if isinstance(extra, tuple) else extra or []):
        by[group] = by.get(group, 0) + t
        total += t
        ncalls += c
    return dict(tris=total, objects=int(mask.sum()), draw_calls=ncalls,
                by_group={g: v for g, v in by.items() if v or g in GROUPS[:5]})


def top_meshes(mask, tris, meshes, count=6):
    """The meshes that cost the most in a mask: mesh name, objects, triangles."""
    out = {}
    for k in np.flatnonzero(mask):
        n, t = out.get(meshes[k], (0, 0))
        out[meshes[k]] = (n + 1, t + int(tris[k]))
    best = sorted(out.items(), key=lambda kv: -kv[1][1])[:count]
    return [dict(mesh=name, objects=n, tris=t) for name, (n, t) in best]


def over_budget(main, shadow):
    """The budget lines a game view breaks, in words."""
    over = []
    if main["tris"] > BUDGET["main_tris"]:
        over.append("main %s > %s triangles" % (mega(main["tris"]), mega(BUDGET["main_tris"])))
    if shadow["tris"] > BUDGET["shadow_tris"]:
        over.append("shadow casters %s > %s triangles" % (mega(shadow["tris"]), mega(BUDGET["shadow_tris"])))
    if main["draw_calls"] > BUDGET["draw_calls"]:
        over.append("%d > %d draw calls" % (main["draw_calls"], BUDGET["draw_calls"]))
    return over


def mega(n):
    return "%.2fM" % (n / 1e6)


# ============================================================== the table
def print_tables(rows):
    print()
    print("%-16s %-5s %10s %6s %6s | %10s %6s %6s | %s" % (
        "view", "kind", "main tris", "calls", "objs", "shadow 60m", "calls", "objs", "verdict"))
    print("-" * 110)
    for r in rows:
        m, s = r["main"], r["shadow"]
        if r["kind"] == "plan":
            print("%-16s %-5s %10s %6d %6d | %10s %6s %6s | plan: not a game view, no budget" % (
                r["name"], r["kind"], "{:,}".format(m["tris"]), m["draw_calls"], m["objects"], "-", "-", "-"))
            continue
        mark = lambda over: "!" if over else " "   # noqa: E731
        print("%-16s %-5s %9s%s %5d%s %6d | %9s%s %6d %6d | %s" % (
            r["name"], r["kind"], "{:,}".format(m["tris"]), mark(m["tris"] > BUDGET["main_tris"]),
            m["draw_calls"], mark(m["draw_calls"] > BUDGET["draw_calls"]), m["objects"],
            "{:,}".format(s["tris"]), mark(s["tris"] > BUDGET["shadow_tris"]), s["draw_calls"], s["objects"],
            "OVER: " + "; ".join(r["over"]) if r["over"] else "within budget"))
    print("budget: main <= %s triangles, shadow casters within %d m <= %s, main draw calls <= %d ('!' marks a "
          "number over it)" % (mega(BUDGET["main_tris"]), SHADOW_REACH, mega(BUDGET["shadow_tris"]), BUDGET["draw_calls"]))
    print()
    print("main pass by group, thousands of triangles")
    print("%-16s " % "view" + " ".join("%9s" % g for g in GROUPS))
    for r in rows:
        by = r["main"]["by_group"]
        print("%-16s " % r["name"] + " ".join("%9.1f" % (by.get(g, 0) / 1000.0) for g in GROUPS))
    if not any(r.get("trees") for r in rows):
        return
    print()
    print("trees in the main pass (game views): how many Unity draws at each LOD, the forest's triangles with the")
    print("LODs and as they would be all at LOD0, and its draw calls instanced and object by object")
    print("%-16s %6s %6s %6s %6s | %10s %10s | %6s %7s" % (
        "view", "LOD0", "LOD1", "cards", "culled", "forest", "all LOD0", "calls", "w/o inst"))
    for r in rows:
        t = r.get("trees")
        if not t:
            continue
        n = t["seen_by_lod"]
        print("%-16s %6d %6d %6d %6d | %10s %10s | %6d %7d" % (
            r["name"], n["lod0"], n["lod1"], n["lod2"], n["culled"], "{:,}".format(r["main"]["by_group"].get("Forest", 0)),
            "{:,}".format(t["forest_tris_all_lod0"]), t["forest_draw_calls"], t["forest_draw_calls_without_instancing"]))


# ============================================================== main
def main():
    args = parse_args()
    doc = vc.load_json(args.views_json)
    names = vc.pick_views(doc, args.views, args.set)
    started = time.time()

    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(args.blend))
    scene = bpy.context.scene
    ground = vc.Ground(scene)
    stage = vc.Stage(scene, snow=False)
    rules = vc.exporter_rules()
    pairs, hidden = counted_objects(rules, bpy.context.view_layer)
    objects = [ob for ob, _ in pairs]
    groups = np.array([g for _, g in pairs])
    meshes = np.array([ob.data.name for ob in objects])
    dg = bpy.context.evaluated_depsgraph_get()
    costs = mesh_costs(objects, rules, dg)
    tris = np.array([c[0] for c in costs], np.int64)
    calls = np.array([c[1] for c in costs], np.int64)
    drawn = groups != "Mirrors"
    # what the exporter marks as casting no shadow ("cast": the trodden snow, the lanterns' glass) casts none either
    casts = drawn & ~np.isin(meshes, list(vc.UNITY_NO_SHADOW)) & np.array([ob.get("cast_shadows") is not False
                                                                         for ob in objects], bool)
    # what Unity draws from a lighter mesh beyond some distance from the camera (export_unity.py's "far", a
    # LODGroup of its own: the hero tile): (index, that mesh, its triangles, the distance from the middle of its box)
    far = [(k, ob.data["far_mesh"], mesh_cost(bpy.data.meshes[ob.data["far_mesh"]], rules)[0], float(ob.data["far_at"]))
           for k, ob in enumerate(objects) if "far_mesh" in ob.data and ob.data["far_mesh"] in bpy.data.meshes]
    sky = ("Sky", SKY_DOME_TRIS, 1)

    everything = np.ones(len(objects), bool)
    scene_total = tally(everything, tris, calls, groups)
    report = dict(
        blend=os.path.abspath(args.blend),
        views_json=os.path.abspath(args.views_json),
        budget=dict(BUDGET, shadow_reach_m=SHADOW_REACH, draw_calls_of="the main pass"),
        camera=dict(near=NEAR, far=FAR, sensor_mm=vc.SENSOR, aspect="16:9"),
        exporter_rules_read=rules["read_from_exporter"],
        scene=dict(objects=len(objects), meshes=len(set(meshes)), tris=scene_total["tris"],
                   draw_calls=scene_total["draw_calls"], by_group=scene_total["by_group"],
                   left_out_hidden=hidden),
        not_counted=["Crest water surface and its draw calls", "smoke and other particles", "post effects",
                     "shadow casters drawn again for each of the moon's 4 cascades and the lantern's 6 cube faces",
                     "static batching, which merges draw calls of objects that share a material"],
        views={},
    )
    trees = Trees(objects, rules, scene)
    if trees.on:
        report["trees"] = dict(count=len(trees.index), cull_m=trees.cull, instances_per_call=INSTANCES_PER_CALL,
                               lod_meshes={n: dict(tris=mesh_cost(bpy.data.meshes[n], rules)[0])
                                           for n in sorted(trees.materials)})
    rows = []
    for name in names:
        pose = vc.view_pose(name, doc["views"][name], ground)
        stage.apply(pose)
        dg = bpy.context.evaluated_depsgraph_get()
        lo, hi = world_boxes(objects, dg)
        seen = boxes_seen(view_planes(pose), lo, hi) & drawn
        if pose["kind"] == "plan" or not trees.on:
            view_tris, view_calls, view_meshes, extra, shadow_view = tris, calls, meshes, [sky], None
        else:
            # what Unity draws of the trees: each at its LOD, the cards casting no shadow, instanced draw calls
            level = trees.levels(pose)
            k = trees.index
            view_tris, view_calls, view_meshes = tris.copy(), calls.copy(), meshes.copy()
            tree_meshes = np.choose(np.minimum(level, 2), trees.meshes)
            view_tris[k] = np.choose(np.minimum(level, 2), trees.tris) * (level < 3)
            view_meshes[k] = tree_meshes
            view_calls[k] = 0
            in_view = seen[k] & (level < 3)
            extra = [sky, ("Forest", 0, trees.calls(in_view, tree_meshes))]
            # the shadow pass: LOD0 casts with its LOD1 proxy, LOD1 with itself, the cards and culled trees none
            shadow_view = (view_tris.copy(), view_calls.copy(), view_meshes.copy())
            shadow_view[0][k] = trees.tris[1] * (level < 2)
            shadow_view[2][k] = trees.meshes[1]
        if far and pose["kind"] != "plan":
            view_tris, view_meshes = view_tris.copy(), view_meshes.astype(object)
            if shadow_view is not None:
                shadow_view = (shadow_view[0], shadow_view[1], shadow_view[2].astype(object))
            eye = np.array(pose["eye"], float)
            for k, lighter, n, at in far:
                if np.linalg.norm((lo[k] + hi[k]) / 2.0 - eye) > at:
                    view_tris[k], view_meshes[k] = n, lighter
                    if shadow_view is not None:
                        shadow_view[0][k], shadow_view[2][k] = n, lighter
        shown = seen.copy()
        if shadow_view is not None:
            shown[trees.index] &= level < 3            # a culled tree draws nothing
        main_cost = tally(shown, view_tris, view_calls, groups, extra)
        rec = dict(kind=pose["kind"], eye=[round(v, 2) for v in pose["eye"]], heading=round(pose["heading"], 1),
                   pitch=round(pose["pitch"], 1), main=main_cost, top_meshes=top_meshes(shown, view_tris, view_meshes))
        if pose["kind"] == "plan":
            rec.update(ortho=pose["ortho"], shadow=None, shadow_90m=None, over=[],
                       verdict="plan: not a game view, no budget")
        else:
            dist = box_distance(pose["eye"], lo, hi)
            s_tris, s_calls, s_meshes = shadow_view if shadow_view else (tris, calls, meshes)
            near60, near90 = casts & (dist <= SHADOW_REACH) & (s_tris > 0), casts & (dist <= SHADOW_DISTANCE_UNITY) & (s_tris > 0)
            s_extra, s_extra90 = None, None
            if shadow_view:
                k = trees.index
                s_calls = s_calls.copy()
                s_calls[k] = 0
                s_extra = [("Forest", 0, trees.calls(near60[k], trees.meshes[1]))]
                s_extra90 = [("Forest", 0, trees.calls(near90[k], trees.meshes[1]))]
            shadow = tally(near60, s_tris, s_calls, groups, s_extra)
            rec.update(lens=pose["lens"], shadow=shadow,
                       shadow_90m=tally(near90, s_tris, s_calls, groups, s_extra90),
                       shadow_top_meshes=top_meshes(near60, s_tris, s_meshes))
            if trees.on:
                k = trees.index
                in_frustum = seen[k]
                rec["trees"] = dict(
                    seen_by_lod={("lod%d" % i if i < 3 else "culled"): int((in_frustum & (level == i)).sum()) for i in range(4)},
                    forest_tris_all_lod0=int(tris[k][in_frustum].sum()),
                    forest_draw_calls=trees.calls(in_frustum & (level < 3), tree_meshes),
                    forest_draw_calls_without_instancing=int(calls[k][in_frustum].sum()))
            rec["over"] = over_budget(main_cost, shadow)
            rec["verdict"] = "OVER: " + "; ".join(rec["over"]) if rec["over"] else "within budget"
        if pose["player"]:
            rec["player"] = [round(v, 2) for v in pose["player"]]
        report["views"][name] = rec
        rows.append(dict(name=name, kind=pose["kind"], main=main_cost, shadow=rec["shadow"], over=rec["over"],
                         trees=rec.get("trees")))
    stage.restore()

    report["over_budget"] = [r["name"] for r in rows if r["over"]]
    report["seconds"] = round(time.time() - started, 1)
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1)

    print("scene: %d objects (%d meshes), %s triangles, %d draw calls; %s" % (
        len(objects), len(set(meshes)), "{:,}".format(scene_total["tris"]), scene_total["draw_calls"],
        ", ".join("%s %s" % (g, "{:,}".format(v)) for g, v in scene_total["by_group"].items() if v)))
    if hidden:
        print("left out, hidden from renders: %s" % ", ".join(hidden))
    print_tables(rows)
    games = [r for r in rows if r["kind"] != "plan"]
    print()
    print("%d of %d game views over budget%s; wrote %s in %.1f s" % (
        len(report["over_budget"]), len(games),
        (": " + ", ".join(report["over_budget"])) if report["over_budget"] else "", out, report["seconds"]))
    if report["over_budget"] and not args.exit_zero:
        sys.exit(2)


if __name__ == "__main__":
    main()
