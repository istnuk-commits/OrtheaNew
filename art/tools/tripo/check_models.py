"""Check Tripo models: real size, triangles, textures, and a preview picture next to a 1.8 m person.

usage: python check_models.py out_dir model.fbx[=size] [model.fbx[=size] ...]
       (run with a Python that has the bpy module, e.g. the scratch venv `bvenv`)

size is the real size the model must have, as h<metres> (height) or l<metres> (longest horizontal side),
e.g. inn.fbx=h9 or fence_section.fbx=l2. Without it the model keeps Tripo's scale. For each model the script
writes <out_dir>/<name>.png (a three-quarter view, the model scaled to its size, a grey 1.8 m figure beside
it) and adds a line to <out_dir>/report.json: native size, scale factor, size after scaling, triangles,
materials and texture sizes.
"""
import json, math, os, sys
import bpy
from mathutils import Vector

out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)
report = []

def material(name, rgb):
    m = bpy.data.materials.new(name); m.use_nodes = True
    m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (*rgb, 1)
    return m

for spec in sys.argv[2:]:
    path, _, size = spec.partition('=')
    name = os.path.splitext(os.path.basename(path))[0]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=path)
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    dg = bpy.context.evaluated_depsgraph_get()
    lo = Vector((1e9, 1e9, 1e9)); hi = Vector((-1e9, -1e9, -1e9)); tris = 0
    for o in meshes:
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, w)); hi = Vector(map(max, hi, w))
        me = o.evaluated_get(dg).to_mesh(); me.calc_loop_triangles(); tris += len(me.loop_triangles)
    dims = hi - lo
    s = 1.0
    if size:
        v = float(size[1:])
        s = v / dims.z if size[0] == 'h' else v / max(dims.x, dims.y)
    # put the model on the ground at the origin, scaled to its real size
    root = bpy.data.objects.new('root', None); bpy.context.scene.collection.objects.link(root)
    for o in bpy.context.scene.objects:
        if o.parent is None and o is not root:
            o.parent = root
    root.location = (-(lo.x + hi.x) / 2 * s, -(lo.y + hi.y) / 2 * s, -lo.z * s); root.scale = (s, s, s)
    D = dims * s
    mats = sorted({m.name for o in meshes for m in o.data.materials if m})
    imgs = sorted({f'{i.size[0]}x{i.size[1]}' for i in bpy.data.images if i.size[0]})
    rec = dict(name=name, file_mb=round(os.path.getsize(path) / 1e6, 1), triangles=tris,
               native_m=[round(x, 3) for x in dims], scale=round(s, 4), real_m=[round(x, 2) for x in D],
               materials=len(mats), textures=imgs)
    report.append(rec); print(json.dumps(rec))
    # 1.8 m reference figure: a grey capsule beside the model
    grey = material('ref', (0.18, 0.2, 0.24))
    bpy.ops.mesh.primitive_cylinder_add(radius=0.2, depth=1.38, location=(D.x / 2 + 0.6, 0, 0.69))
    bpy.context.object.data.materials.append(grey)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(D.x / 2 + 0.6, 0, 1.6))
    bpy.context.object.data.materials.append(grey)
    # ground, sun, sky
    bpy.ops.mesh.primitive_plane_add(size=max(D.x, D.y, 2) * 6)
    bpy.context.object.data.materials.append(material('ground', (0.45, 0.47, 0.42)))
    sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 3.0
    so = bpy.data.objects.new('sun', sun); so.rotation_euler = (math.radians(50), 0, math.radians(35)); bpy.context.scene.collection.objects.link(so)
    world = bpy.data.worlds.new('w'); world.use_nodes = True
    world.node_tree.nodes['Background'].inputs[0].default_value = (0.75, 0.82, 0.9, 1); world.node_tree.nodes['Background'].inputs[1].default_value = 0.8
    bpy.context.scene.world = world
    # camera: three-quarter view from slightly above, framing model and figure
    span = max(D.x + 1.4, D.y, D.z, 2.0)
    cam = bpy.data.cameras.new('cam'); cam.lens = 50
    co = bpy.data.objects.new('cam', cam); bpy.context.scene.collection.objects.link(co); bpy.context.scene.camera = co
    target = Vector((0.35, 0, max(D.z, 1.8) * 0.45)); dist = span * 2.3
    co.location = target + Vector((dist * 0.62, -dist * 0.72, dist * 0.32))
    co.rotation_euler = (target - co.location).to_track_quat('-Z', 'Y').to_euler()
    sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.samples = 24; sc.cycles.use_denoising = False
    sc.render.resolution_x = sc.render.resolution_y = 420; sc.render.filepath = os.path.join(out_dir, name + '.png')
    bpy.ops.render.render(write_still=True)
json.dump(report, open(os.path.join(out_dir, 'report.json'), 'w'), indent=1)
