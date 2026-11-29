"""Checks that Blender and Unity pick the same tile version as the reference in tilevariants.py.

    python check_tiles.py          (the Python that has bpy; exits with 1 when anything differs)

Blender: renders a flat sheet of 48 x 48 tile cells whose colour is the output of the
TileVariantUV node group, for several sheet layouts and seeds, and compares every cell with
tilevariants.pick_version().

Unity: its shader cannot run here, so the check reads TileVariants.shader and makes sure the
lines that do the sums are the ones this reference was written against. Change one without the
other and this fails.
"""
import os
import sys
import tempfile

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tilevariants  # noqa: E402

SHADER = os.path.join(HERE, "..", "..", "client", "Assets", "Orthea", "Areas", "HearthfieldFord", "Shaders",
                      "TileVariants.shader")
CELLS = 48          # the sheet shows CELLS x CELLS tile cells, centred on cell (0, 0) so negative cells are covered
PX = 8              # pixels per cell in the test render


def render_pick(cols, rows, cells_per_uv, seed, folder):
    """Renders the node group's output and returns (col, row) per cell as two CELLS x CELLS arrays."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    half = CELLS / 2
    mesh = bpy.data.meshes.new("Sheet")
    mesh.from_pydata([(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    for loop, corner in zip(uv.data, ((-half, -half), (half, -half), (half, half), (-half, half))):
        loop.uv = (corner[0] / cells_per_uv, corner[1] / cells_per_uv)
    ob = bpy.data.objects.new("Sheet", mesh)
    scene.collection.objects.link(ob)

    mat = bpy.data.materials.new("Pick")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    uvn = nt.nodes.new("ShaderNodeUVMap")
    pick = nt.nodes.new("ShaderNodeGroup")
    pick.node_tree = tilevariants.uv_node_group()
    for label, value in (("Cols", cols), ("Rows", rows), ("Cells", cells_per_uv), ("Seed", seed)):
        pick.inputs[label].default_value = value
    glow = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(uvn.outputs["UV"], pick.inputs["UV"])
    nt.links.new(pick.outputs["UV"], glow.inputs["Color"])
    nt.links.new(glow.outputs["Emission"], out.inputs["Surface"])
    mesh.materials.append(mat)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = CELLS
    cam = bpy.data.objects.new("Cam", cam_data)
    cam.location = (0, 0, 10)
    scene.collection.objects.link(cam)
    scene.camera = cam

    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 0.01
    scene.render.resolution_x = scene.render.resolution_y = CELLS * PX
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    path = os.path.join(folder, "pick_%d_%d_%d_%d.exr" % (cols, rows, cells_per_uv, seed))
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)

    img = bpy.data.images.load(path)
    px = np.array(img.pixels[:], dtype=np.float32).reshape(CELLS * PX, CELLS * PX, 4)   # row 0 is the bottom row
    centre = px[PX // 2::PX, PX // 2::PX]
    return np.floor(centre[..., 0] * cols).astype(np.int32), np.floor(centre[..., 1] * rows).astype(np.int32)


def check_blender():
    ok = True
    ys, xs = np.mgrid[-CELLS // 2:CELLS // 2, -CELLS // 2:CELLS // 2]
    with tempfile.TemporaryDirectory() as folder:
        for cols, rows, cells_per_uv, seed in ((4, 2, 2, 0), (2, 2, 2, 0), (4, 4, 1, 3), (4, 2, 1, 11), (8, 2, 4, 5)):
            col, row = render_pick(cols, rows, cells_per_uv, seed, folder)
            want = tilevariants.pick_version(xs, ys, seed, cols * rows)
            got = row * cols + col
            wrong = int((got != want).sum())
            ok &= wrong == 0
            print("Blender, sheet %dx%d, %d cells per UV unit, seed %2d: %d of %d cells differ, versions used %d of %d" % (
                cols, rows, cells_per_uv, seed, wrong, want.size, len(np.unique(got)), cols * rows))
    return ok


def check_unity():
    with open(SHADER) as fh:
        text = " ".join(fh.read().split())
    p, w, s, (m0, m1) = tilevariants.PRIME, tilevariants.WRAP, tilevariants.SEED_STEP, tilevariants.MIX
    wanted = [
        "return x - m * floor((x + 0.5) / m);",
        "return imod(imod(h * h, %d.0) * h, %d.0);" % (p, p),
        "float cx = imod(cell.x, %d.0);" % w,
        "float cy = imod(cell.y, %d.0);" % w,
        "float h = cube(imod(cx + seed * %d.0, %d.0));" % (s, p),
        "h = cube(imod(h + cy, %d.0));" % p,
        "h = cube(imod(h + cx * %d.0 + %d.0, %d.0));" % (m0, m1, p),
        "return floor(h * count / %d.0);" % p,
        "float row = floor((n + 0.5) / _Sheet.x);",
        "float col = n - row * _Sheet.x;",
        "float2 sheetUV = (inside + float2(col, row)) / _Sheet.xy;",
    ]
    missing = [line for line in wanted if line not in text]
    for line in missing:
        print("Unity shader: this line is missing or changed:", line)
    if not missing:
        print("Unity shader: the %d lines that do the sums match the reference" % len(wanted))
    return not missing


if __name__ == "__main__":
    good = check_unity()
    good = check_blender() and good
    print("tile versions:", "all the same" if good else "DIFFERENT")
    sys.exit(0 if good else 1)
