"""Renders named views of Hearthfield Ford from a saved .blend: probes that show the area from many places, plans
with the zone drawn over them, and a contact sheet of the lot.

    <blender python> render_views.py --blend scene.blend --out DIR [--views a,b | --set probes_core] [--res 640]
        [--samples 16] [--zone zone.json] [--sheet] [--plan-atmo] [--plan-res N] [--hide NAME,...]

The views are those of views.json next to this file (see its 'about' and views_common.py):
  free  a fixed camera: an eye and a look point, or an eye with yaw and pitch;
  game  the game's follow camera: eye and look as given, and the Wanderer stands at 'player' [x, y, heading];
  plan  a top-down orthographic view of 'ortho' metres across, centred on 'center'.
A height "gN" is N metres above what one stands on at the point (views_common.stand_height). Any view with a
'player' puts the Wanderer there; the others stand it at its own place, by the rune stone. The falling snow is
built afresh round each camera; plans hide it, and they hide the haze and mist (the Atmosphere collection) unless
--plan-atmo. The parked tree prototypes are always hidden. All of this is views_common.Stage, the same code
build_scene.py sets its views up with, so a view rendered here looks as build_scene.py --view renders it.

Writes DIR/<view>.png for each view; with --zone, DIR/<view>_zone.png for each plan, with a labelled 10 m grid,
the zone square, the boundary, the gate, the road, the paths, the ford band, the reserved spots and the spawn;
with --sheet, DIR/sheet.png, every view of the run with its name. DIR/render_log.json records where each camera
stood, where the Wanderer and the snow wedge were, any wall between a game camera and its player, and how long
each view took.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import draw2d  # noqa: E402
import views_common as vc  # noqa: E402

SHEET_COLUMNS = 4
TILE_W = 480                    # contact sheet tiles: this wide, 16:9, with a name bar under each
TILE_BAR = 24


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--blend", required=True, help="the saved scene (build_scene.py --save)")
    ap.add_argument("--out", required=True, help="the folder for the pictures")
    ap.add_argument("--views", default=None, help="view names, comma separated")
    ap.add_argument("--set", default=None, help="a set of views from views.json (default probes_core)")
    ap.add_argument("--res", type=int, default=640, help="picture width; the height is 9/16 of it")
    ap.add_argument("--plan-res", type=int, default=None, help="picture width for plan views (default --res)")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--zone", default=None, help="zone.json: draw the zone over the plan views")
    ap.add_argument("--sheet", action="store_true", help="write a contact sheet of the views (sheet.png)")
    ap.add_argument("--plan-atmo", action="store_true", help="keep the haze and mist in plan views")
    ap.add_argument("--overlay-scale", type=int, default=2,
                    help="the zone overlay is drawn this many times the plan render's size, so its labels read")
    ap.add_argument("--hide", default="", help="objects or collections to hide from every view, comma separated")
    ap.add_argument("--no-render", action="store_true",
                    help="reuse the pictures already in --out and only redraw the zone and the sheet")
    ap.add_argument("--views-json", default=vc.VIEWS_JSON)
    return ap.parse_args(argv)


def setup_render(scene, samples):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.render.resolution_percentage = 100
    scene.render.use_border = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    # the scene's data stays loaded between the views, so only what changed is sent to Cycles again
    scene.render.use_persistent_data = True


def collider_names():
    return {ob.name for ob, _group, collider in vc.unity_objects() if collider}


def camera_blocked(scene, pose, colliders):
    """For a game view: the distance from the player's head (the point the game camera turns round) to the
    first collider on the way to the camera, if one is closer than the camera. The game pulls its camera in to
    there (SpeedTest.cs, LateUpdate)."""
    if pose["feet"] is None:
        return None
    pivot = pose["feet"] + Vector((0.0, 0.0, vc.LOOK_HEIGHT))
    to_eye = pose["eye"] - pivot
    dist = to_eye.length
    d = to_eye.normalized()
    dg = bpy.context.evaluated_depsgraph_get()
    origin = pivot.copy()
    travelled = 0.0
    for _ in range(50):
        hit, loc, _n, _i, ob, _m = scene.ray_cast(dg, origin, d, distance=dist - travelled)
        if not hit:
            return None
        travelled = (loc - pivot).length
        name = getattr(ob, "original", ob).name
        if name in colliders:
            return dict(distance=round(travelled, 2), of=round(dist, 2), by=name)
        origin = loc + d * 0.01
    return None


def render_view(scene, path):
    scene.render.filepath = path
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    return time.time() - t0


def overlay_picture(name, pose, zone, png, size, out, detail=True, title=True):
    """A plan render with the zone drawn over it, at size (w, h) pixels: a 10 m grid (numbered when detail is on),
    the zone square, the boundary, the gate, the road, the paths, the ford band, the reserved spots and the spawn."""
    w, h = size
    mpp = pose["ortho"] / w
    cx, cy = pose["eye"].x, pose["eye"].y
    to_px = draw2d.top_down(cx, cy, mpp, w, h)
    xr = (cx - w * mpp / 2, cx + w * mpp / 2)
    yr = (cy - h * mpp / 2, cy + h * mpp / 2)
    steps = [["image", png, [0, 0, w, h]]]
    grid = 10.0 if 10.0 / mpp >= 12 else 50.0
    steps += draw2d.grid_steps(to_px, mpp, xr, yr, (0, 0, w, h), step=grid, numbers=detail, size=13)
    # the names keep off the grid's numbers (along the top and the left) and the title (bottom left)
    clear = [(0, 0, w, 22), (0, 0, 46, h)] if detail else []
    text = "%s: centre (%g, %g), %g m across; grid %g m, numbers in metres (x east, y north)" % (
        name, cx, cy, pose["ortho"], grid)
    if title:
        clear.append(draw2d.Labels.box(8, h - 8, text, 14, "lb"))
    steps += draw2d.zone_steps(zone, to_px, mpp, detail=detail, size=13, bounds=(0, 0, w, h), keep_clear=clear)
    if title:
        steps.append(["text", [8, h - 8], text, [255, 255, 255], 14, [0, 0, 0, 170], "lb"])
    return dict(size=[w, h], background=[0, 0, 0], steps=steps, out=out)


def sheet_picture(entries, title, legend, out):
    """Every view of the run in a grid, each with its name under it (plans as their tiles with the zone)."""
    tile_h = TILE_W * 9 // 16
    cols = min(SHEET_COLUMNS, len(entries))
    rows = (len(entries) + cols - 1) // cols
    gap, head = 6, 50
    w = max(cols * TILE_W + (cols + 1) * gap, 960)
    h = head + rows * (tile_h + TILE_BAR + gap) + gap
    steps = [["text", [gap, 8], title, [235, 235, 235], 16, None, "lt"],
             ["text", [gap, 30], legend, [190, 190, 190], 12, None, "lt"]]
    for i, e in enumerate(entries):
        x = gap + (i % cols) * (TILE_W + gap)
        y = head + (i // cols) * (tile_h + TILE_BAR + gap)
        steps.append(["image", e.get("tile") or e["png"], [x, y, TILE_W, tile_h]])
        pose = e["pose"]
        preset = pose["view"].get("preset")
        info = "%s%s, %.0f s" % (pose["kind"], " " + preset if preset else "", e["seconds"])
        steps.append(["poly", [[x, y + tile_h], [x + TILE_W, y + tile_h], [x + TILE_W, y + tile_h + TILE_BAR],
                               [x, y + tile_h + TILE_BAR]], None, [12, 12, 14], 0])
        steps.append(["text", [x + 6, y + tile_h + TILE_BAR / 2], e["name"], [255, 255, 255], 16, None, "lm"])
        steps.append(["text", [x + TILE_W - 6, y + tile_h + TILE_BAR / 2], info, [170, 170, 170], 12, None, "rm"])
    return dict(size=[w, h], background=[34, 34, 38], steps=steps, out=out)


def main():
    args = parse_args()
    doc = vc.load_json(args.views_json)
    names = vc.pick_views(doc, args.views, args.set)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    zone = vc.load_json(args.zone) if args.zone else None

    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(args.blend))
    scene = bpy.context.scene
    setup_render(scene, args.samples)
    ground = vc.Ground(scene)
    stage = vc.Stage(scene, plan_atmo=args.plan_atmo, hide=[n for n in args.hide.split(",") if n.strip()])
    colliders = collider_names()

    log = dict(blend=os.path.abspath(args.blend), res=args.res, samples=args.samples, views={})
    old_log = {}
    if args.no_render and os.path.exists(os.path.join(out, "render_log.json")):
        old_log = vc.load_json(os.path.join(out, "render_log.json")).get("views", {})
    entries = []
    started = time.time()
    for name in names:
        pose = vc.view_pose(name, doc["views"][name], ground)
        stage.apply(pose)
        width = (args.plan_res or args.res) if pose["kind"] == "plan" else args.res
        scene.render.resolution_x = width
        scene.render.resolution_y = width * 9 // 16
        png = os.path.join(out, name + ".png")
        if args.no_render and os.path.exists(png):
            seconds = old_log.get(name, {}).get("seconds", 0.0)
        else:
            seconds = render_view(scene, png)
        entry = dict(name=name, pose=pose, png=png, seconds=seconds, size=(width, width * 9 // 16))
        entries.append(entry)
        rec = dict(kind=pose["kind"], seconds=round(seconds, 1), eye=[round(v, 2) for v in pose["eye"]],
                   heading=round(pose["heading"], 1), pitch=round(pose["pitch"], 1))
        if pose["kind"] == "plan":
            rec.update(ortho=pose["ortho"], metres_per_pixel=round(pose["ortho"] / width, 4))
        else:
            rec.update(lens=pose["lens"], look=[round(v, 2) for v in pose["look"]] if pose["look"] else None,
                       snow=stage.snow_wedge(pose))
        if pose["player"]:
            wpos = stage.wanderer.location if stage.wanderer is not None else None
            rec["wanderer"] = dict(feet=[round(v, 2) for v in pose["feet"]], heading=pose["player"][2],
                                   location=[round(v, 3) for v in wpos] if wpos is not None else None,
                                   rotation_z_deg=round(math.degrees(stage.wanderer.rotation_euler.z), 2))
            if pose["kind"] == "game":
                rec["camera_blocked"] = camera_blocked(scene, pose, colliders)
        log["views"][name] = rec
        note = ""
        if rec.get("camera_blocked"):
            b = rec["camera_blocked"]
            note = "  (the game would pull this camera in to %.1f of %.1f m: %s is in the way)" % (b["distance"], b["of"], b["by"])
        print("VIEW %-18s %-5s %6.1f s  eye (%s)%s" % (name, pose["kind"], seconds,
                                                         ", ".join("%.2f" % v for v in pose["eye"]), note), flush=True)
    stage.restore()

    pictures, scratch = [], []
    if zone is not None:
        for e in entries:
            if e["pose"]["kind"] != "plan":
                continue
            zpng = os.path.join(out, e["name"] + "_zone.png")
            size = (e["size"][0] * args.overlay_scale, e["size"][1] * args.overlay_scale)
            pictures.append(overlay_picture(e["name"], e["pose"], zone, e["png"], size, zpng))
            log["views"][e["name"]]["zone_png"] = zpng
            if args.sheet:
                # the sheet's tile of a plan gets its own, plainer drawing of the zone, made at the tile's size
                e["tile"] = os.path.join(out, ".tile_%s.png" % e["name"])
                scratch.append(e["tile"])
                pictures.append(overlay_picture(e["name"], e["pose"], zone, e["png"], (TILE_W, TILE_W * 9 // 16),
                                                e["tile"], detail=False, title=False))
    if args.sheet:
        title = "Hearthfield Ford views: %s, %d px wide, %d samples" % (os.path.basename(args.blend), args.res, args.samples)
        legend = ("plans: yellow boundary, cyan gate and ford band (3 m each side), orange road, green paths, "
                  "pink reserved spots, white spawn with its heading, grid 10 m (50 m when small)") if (
            zone and any(e["pose"]["kind"] == "plan" for e in entries)) else ""
        pictures.append(sheet_picture(entries, title, legend, os.path.join(out, "sheet.png")))
    if pictures:
        how = draw2d.draw(pictures, out)
        log["drawn_with"] = how
        print("drew %d pictures with %s" % (len(pictures), how))
    for path in scratch:
        if os.path.exists(path):
            os.remove(path)
    log["total_seconds"] = round(time.time() - started, 1)
    with open(os.path.join(out, "render_log.json"), "w") as fh:
        json.dump(log, fh, indent=1)
    print("%d views in %.0f s; slowest %s (%.0f s)" % (len(entries), time.time() - started,
                                                      *max(((e["name"], e["seconds"]) for e in entries), key=lambda t: t[1])))


if __name__ == "__main__":
    main()
