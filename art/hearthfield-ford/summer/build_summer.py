"""Builds Hearthfield Ford in its summer look (style sheet: /mnt/project-files/hearthfield-ford/art-direction/).

    python summer/build_summer.py --models DIR [--view village_approach] [--render out.png] [--res 960]
                                  [--samples 32] [--border x0,y0,x1,y1] [--save scene.blend]

The land is the winter builder's (build_scene.py, imported, not run): the ground's heights, the water's outline,
the lanes and the named camera views, so the summer zone keeps the same map, paths and walk checks. Everything
seen is summer: painted textures (summer/paint.py), the Tripo models of the village (DIR holds their FBX files,
from the claude/tripo-models branch's summer/ folder), broadleaf trees, a summer sky and a late-afternoon sun.
The modules split the work by area: materials, models (village and props), trees, world (sky, sun, render).
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ZONE_DIR = os.path.dirname(HERE)
sys.path[:0] = [HERE, ZONE_DIR]

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True, help="folder of the Tripo FBX files (claude/tripo-models: summer/)")
ap.add_argument("--textures", default=os.path.join(ZONE_DIR, "textures"), help="the winter builder's textures")
ap.add_argument("--view", default="summer_approach")
ap.add_argument("--render", default=None)
ap.add_argument("--res", type=int, default=960)
ap.add_argument("--samples", type=int, default=32)
ap.add_argument("--border", default=None)
ap.add_argument("--save", default=None)
ARGS = ap.parse_args(argv)

# the winter builder reads its own arguments when it is imported; it builds nothing until its main() is called
sys.argv = [os.path.join(ZONE_DIR, "build_scene.py"), "--textures", ARGS.textures, "--view", ARGS.view,
            "--res", str(ARGS.res), "--samples", str(ARGS.samples)]
import build_scene as W  # noqa: E402
import bpy  # noqa: E402
import views_common  # noqa: E402

import land  # noqa: E402
import materials  # noqa: E402
import meadow  # noqa: E402
import models  # noqa: E402
import trees  # noqa: E402
import world  # noqa: E402


def main():
    t0 = time.time()
    W.build_materials()             # the winter slots, which the summer materials then take over
    materials.summer(W)
    world.sky()
    land.setup()
    W.build_terrain()
    W.build_water()
    W.build_paths()
    W.build_blockers()
    models.village(os.path.abspath(ARGS.models))
    trees.forest()
    meadow.meadow()
    W.build_mountains()
    W.build_far_hills()
    world.sun()
    cam = W.setup_camera()
    stage = views_common.Stage(W.SCENE, snow=False)
    # the wanderer: the Tripo model under an empty that the views move to their player
    wanderer = bpy.data.objects.new("Wanderer", None)
    W.SCENE.collection.objects.link(wanderer)
    body = bpy.data.objects.new("WandererBody", models.proto("wanderer"))
    body.parent = wanderer
    W.coll("Characters").objects.link(body)
    stage.wanderer = wanderer
    stage.wanderer_home = (wanderer.location.copy(), wanderer.rotation_euler.copy())
    stage.apply(W.view_pose(ARGS.view))
    if ARGS.view == "summer_approach":
        # the summer target shows the wanderer nearer than the view's player: he stands on the lane as near as it
        # comes to where the target shows him, walking up it towards the inn
        cast = models.on_ground(0.43, 0.83)
        feet, along = models.nearest_on_lane(cast.x, cast.y)
        steps = models.on_ground(0.73, 0.565)
        if along.dot(steps.xy - feet) < 0:
            along = -along
        wanderer.location = (feet.x, feet.y, W.ground_height(feet.x, feet.y) - 0.02)
        wanderer.rotation_euler = (0, 0, models.facing(feet, feet + along) - math.pi)
        print("wanderer at (%.1f, %.1f), %.1f m from where the target shows him" % (feet.x, feet.y, (feet - cast.xy).length))
    world.haze()
    world.render(ARGS)
    print("summer scene built in %.0f s" % (time.time() - t0))
    if ARGS.save:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(ARGS.save))
    if ARGS.render:
        W.SCENE.render.filepath = os.path.abspath(ARGS.render)
        bpy.ops.render.render(write_still=True)
        print("rendered in %.0f s" % (time.time() - t0))


main()
