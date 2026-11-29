"""Which version of a tile goes where, and the Blender node group that puts it there.

A material that mixes tile versions cuts its UV plane into tile cells. Every cell shows one of
the versions on the material's tile sheet (see tileset.py). Three places must agree on which:

  pick_version()   below, the reference
  uv_node_group()  below, the same sums as Blender shader nodes (used by build_scene.py)
  pickVersion()    in client/Assets/Orthea/Areas/HearthfieldFord/Shaders/TileVariants.shader

All three do exactly the same sums. Every value in them is a whole number below 2^20, which
32-bit floats hold exactly, so Cycles, graphics cards and Python get the same answer in every
cell. check_tiles.py renders the node group and compares it with pick_version().
"""
import numpy as np

PRIME = 1013       # h -> h^3 mod 1013 shuffles 0..1012 without losing a value (1012 has no factor 3)
WRAP = 1024        # the layout repeats every 1024 cells, far more than any surface is wide
SEED_STEP = 97     # how far a material's seed shifts the layout
MIX = (7, 13)      # the third round takes the cell's column in again: 7 * column + 13


def pick_version(cx, cy, seed, count):
    """The version (0 .. count-1) shown in tile cell (cx, cy). Takes numbers or numpy arrays.

    Three rounds of "add, then cube" give an even, patternless spread: every version turns up
    equally often and neighbouring cells match only as often as chance allows."""
    f = np.float32

    def imod(x, m):         # remainder of a whole number; the half keeps the division clear of whole results
        x = np.asarray(x, dtype=np.float32)
        return x - f(m) * np.floor((x + f(0.5)) / f(m))

    def cube(h):
        return imod(imod(h * h, PRIME) * h, PRIME)

    cx = imod(cx, WRAP)
    cy = imod(cy, WRAP)
    h = cube(imod(cx + f(seed) * f(SEED_STEP), PRIME))
    h = cube(imod(h + cy, PRIME))
    h = cube(imod(h + cx * f(MIX[0]) + f(MIX[1]), PRIME))
    return np.floor(h * f(count) / f(PRIME)).astype(np.int32)


def uv_node_group():
    """Node group "TileVariantUV": turns a plain UV into a UV inside a tile sheet.

    Inputs: UV, the sheet's Cols and Rows, Cells (tile cells per UV unit) and Seed (a whole number).
    Tile 0 sits at the bottom left of the sheet and the versions run left to right, then up."""
    import bpy

    name = "TileVariantUV"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "ShaderNodeTree")
    ng.interface.new_socket(name="UV", in_out="INPUT", socket_type="NodeSocketVector")
    for label in ("Cols", "Rows", "Cells", "Seed"):
        ng.interface.new_socket(name=label, in_out="INPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="UV", in_out="OUTPUT", socket_type="NodeSocketVector")
    nodes = ng.nodes
    links = ng.links
    gin = nodes.new("NodeGroupInput")
    gout = nodes.new("NodeGroupOutput")

    def vmath(op, a, b=None):
        n = nodes.new("ShaderNodeVectorMath")
        n.operation = op
        for socket, value in zip(n.inputs, (a, b)):
            if value is not None:
                links.new(value, socket)
        return n

    def fmath(op, a, b=None, c=None):
        n = nodes.new("ShaderNodeMath")
        n.operation = op
        for socket, value in zip(n.inputs, (a, b, c)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                socket.default_value = value
            else:
                links.new(value, socket)
        return n.outputs[0]

    def separate(v):
        n = nodes.new("ShaderNodeSeparateXYZ")
        links.new(v, n.inputs[0])
        return n.outputs

    def imod(x, m):
        return fmath("SUBTRACT", x, fmath("MULTIPLY", fmath("FLOOR", fmath("DIVIDE", fmath("ADD", x, 0.5), m)), m))

    def cube(h):
        return imod(fmath("MULTIPLY", imod(fmath("MULTIPLY", h, h), float(PRIME)), h), float(PRIME))

    # which cell, and where inside it
    scaled = vmath("SCALE", gin.outputs["UV"])
    links.new(gin.outputs["Cells"], scaled.inputs["Scale"])
    cell = vmath("FLOOR", scaled.outputs["Vector"]).outputs["Vector"]
    inside = vmath("SUBTRACT", scaled.outputs["Vector"], cell).outputs["Vector"]
    cx, cy, _ = separate(cell)
    # the pick, step for step as in pick_version
    cx = imod(cx, float(WRAP))
    cy = imod(cy, float(WRAP))
    h = cube(imod(fmath("MULTIPLY_ADD", gin.outputs["Seed"], float(SEED_STEP), cx), float(PRIME)))
    h = cube(imod(fmath("ADD", h, cy), float(PRIME)))
    h = cube(imod(fmath("MULTIPLY_ADD", cx, float(MIX[0]), fmath("ADD", h, float(MIX[1]))), float(PRIME)))
    count = fmath("MULTIPLY", gin.outputs["Cols"], gin.outputs["Rows"])
    n = fmath("FLOOR", fmath("DIVIDE", fmath("MULTIPLY", h, count), float(PRIME)))
    # the version's column and row in the sheet
    row = fmath("FLOOR", fmath("DIVIDE", fmath("ADD", n, 0.5), gin.outputs["Cols"]))
    col = fmath("SUBTRACT", n, fmath("MULTIPLY", row, gin.outputs["Cols"]))
    ix, iy, _ = separate(inside)
    u = fmath("DIVIDE", fmath("ADD", ix, col), gin.outputs["Cols"])
    v = fmath("DIVIDE", fmath("ADD", iy, row), gin.outputs["Rows"])
    out = nodes.new("ShaderNodeCombineXYZ")
    links.new(u, out.inputs[0])
    links.new(v, out.inputs[1])
    links.new(out.outputs[0], gout.inputs["UV"])
    return ng
