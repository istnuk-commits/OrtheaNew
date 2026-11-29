"""Exports the Hearthfield Ford scene from Blender into the Unity client.

    python export_unity.py            (runs build_scene.py first, then exports)

Writes into client/Assets/Orthea/Areas/HearthfieldFord/:
  Meshes/*.omesh        one binary mesh per unique Blender mesh (see OMeshImporter.cs)
  Textures/*.png        the textures the materials use (not every texture texgen.py makes)
  hearthfield_ford.json scene layout: objects, materials, lights, camera, effects, and a stamp
                        that changes whenever any of the above changes

Coordinates are converted from Blender (right-handed, Z up) to Unity (left-handed, Y up)
by swapping Y and Z. That swap is a mirror, so triangle winding is reversed as well.
"""
import hashlib
import json
import math
import os
import shutil
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "client", "Assets", "Orthea", "Areas", "HearthfieldFord")

# build the scene in this process (no render)
sys.argv = [sys.argv[0], "--textures", os.path.join(HERE, "textures")]
exec(compile(open(os.path.join(HERE, "build_scene.py")).read(), os.path.join(HERE, "build_scene.py"), "exec"))

import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

TWO_SIDED = {"SpruceNeedles", "SpruceSnow"}
SKIP_COLLECTIONS = {"Atmosphere", "Lights", "TreeProtos"}


def u_vec(v):
    return [round(v[0], 5), round(v[2], 5), round(v[1], 5)]


def u_quat(q):
    # Blender quaternion (w, x, y, z) -> Unity (x, y, z, w) under the Y/Z swap
    return [round(-q.x, 6), round(-q.z, 6), round(-q.y, 6), round(q.w, 6)]


def write_omesh(path, ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    uvl = me.uv_layers.active.data if me.uv_layers.active else None
    normals = me.corner_normals
    mats = [m.name if m else "Default" for m in me.materials] or ["Default"]
    verts = {}
    pos = []
    nrm = []
    uvs = []
    subs = {i: [] for i in range(len(mats))}

    def vid(loop_index, flip=False):
        vi = me.loops[loop_index].vertex_index
        n = normals[loop_index].vector
        uv = uvl[loop_index].uv if uvl else (0.0, 0.0)
        if flip:
            n = -n
        key = (vi, round(n.x, 3), round(n.y, 3), round(n.z, 3), round(uv[0], 4), round(uv[1], 4))
        idx = verts.get(key)
        if idx is None:
            idx = len(pos)
            verts[key] = idx
            co = me.vertices[vi].co
            pos.append((co.x, co.z, co.y))
            nrm.append((n.x, n.z, n.y))
            uvs.append((uv[0], uv[1]))
        return idx

    for tri in me.loop_triangles:
        mi = min(tri.material_index, len(mats) - 1)
        a, b, c = tri.loops
        # reversed winding because of the Y/Z mirror
        subs[mi].extend((vid(a), vid(c), vid(b)))
        if mats[mi] in TWO_SIDED:
            subs[mi].extend((vid(a, True), vid(b, True), vid(c, True)))
    ev.to_mesh_clear()
    used = [(mats[i], subs[i]) for i in range(len(mats)) if subs[i]]
    with open(path, "wb") as fh:
        fh.write(b"OMSH")
        fh.write(struct.pack("<III", 1, len(pos), len(used)))
        for name, idx in used:
            nb = name.encode("utf-8")
            fh.write(struct.pack("<H", len(nb)))
            fh.write(nb)
            fh.write(struct.pack("<I", len(idx)))
        for p in pos:
            fh.write(struct.pack("<3f", *p))
        for n in nrm:
            fh.write(struct.pack("<3f", *n))
        for t in uvs:
            fh.write(struct.pack("<2f", *t))
        for _, idx in used:
            fh.write(struct.pack("<%dI" % len(idx), *idx))
    return len(pos), sum(len(i) for _, i in used) // 3, [n for n, _ in used]


def sky_dome(path, radius=950.0, seg_u=96, seg_v=48):
    """A UV sphere whose UVs reproduce Blender's equirectangular lookup (with the 90 degree mapping rotation)."""
    pos, nrm, uvs, idx = [], [], [], []
    for j in range(seg_v + 1):
        el = math.pi / 2 - math.pi * j / seg_v
        for i in range(seg_u + 1):
            az = 2 * math.pi * i / seg_u
            d = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
            r = Matrix.Rotation(math.radians(-90), 3, "Z") @ d
            u = math.atan2(r.y, -r.x) / (2 * math.pi) + 0.5
            v = math.atan2(r.z, math.hypot(r.x, r.y)) / math.pi + 0.5
            if i == seg_u:
                u = 1.0 + (u if u < 0.5 else u - 1.0) if u < 0.5 else u
            pos.append((d.x * radius, d.z * radius, d.y * radius))
            nrm.append((-d.x, -d.z, -d.y))
            uvs.append((u, v))
    # fix the texture seam: make u continuous along each ring
    for j in range(seg_v + 1):
        row = j * (seg_u + 1)
        for i in range(1, seg_u + 1):
            pu = uvs[row + i - 1][0]
            u, v = uvs[row + i]
            while u - pu > 0.5:
                u -= 1.0
            while pu - u > 0.5:
                u += 1.0
            uvs[row + i] = (u, v)
    for j in range(seg_v):
        for i in range(seg_u):
            a = j * (seg_u + 1) + i
            b = a + 1
            c = a + seg_u + 1
            d = c + 1
            # viewed from inside
            idx.extend((a, b, c, b, d, c))
    with open(path, "wb") as fh:
        fh.write(b"OMSH")
        fh.write(struct.pack("<III", 1, len(pos), 1))
        nb = b"SkyDome"
        fh.write(struct.pack("<H", len(nb)))
        fh.write(nb)
        fh.write(struct.pack("<I", len(idx)))
        for p in pos:
            fh.write(struct.pack("<3f", *p))
        for n in nrm:
            fh.write(struct.pack("<3f", *n))
        for t in uvs:
            fh.write(struct.pack("<2f", *t))
        fh.write(struct.pack("<%dI" % len(idx), *idx))


def used_textures():
    """The textures the Unity scene refers to: every material's maps, and the sky."""
    names = {"sky_pano.png"}
    for spec in MATSPEC.values():
        names.update(spec[key] for key in ("albedo", "normal", "detail_mask") if spec.get(key))
    return sorted(names)


def stamp(layout, folders):
    """A short fingerprint of everything exported. The Unity builder remembers the stamp it built the scene
    from, and offers to rebuild the scene when the files carry another one."""
    h = hashlib.sha1(json.dumps(layout, sort_keys=True).encode("utf-8"))
    for folder, names in folders:
        for name in sorted(names):
            h.update(name.encode("utf-8"))
            with open(os.path.join(folder, name), "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:12]


def main():
    meshes_dir = os.path.join(OUT, "Meshes")
    tex_dir = os.path.join(OUT, "Textures")
    for d in (meshes_dir, tex_dir):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            if f.endswith((".omesh", ".png")):
                os.remove(os.path.join(d, f))
    textures = used_textures()
    for f in textures:
        shutil.copy(os.path.join(HERE, "textures", f), os.path.join(tex_dir, f))

    exported = {}
    objects = []
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        colls = {c.name for c in ob.users_collection}
        if colls & SKIP_COLLECTIONS:
            continue
        key = ob.data.name
        if key not in exported:
            src = ob
            # instances share mesh data with a prototype; export the prototype's mesh once
            vcount, tris, mats = write_omesh(os.path.join(meshes_dir, key + ".omesh"), src)
            exported[key] = dict(name=key, verts=vcount, tris=tris, materials=mats)
            print("exported", key, vcount, "verts", tris, "tris")
        loc, rot, scl = ob.matrix_world.decompose()
        group = sorted(colls)[0]
        objects.append(dict(name=ob.name, mesh=key, group=group, pos=u_vec(loc), rot=u_quat(rot),
                            scale=[round(scl.x, 5), round(scl.z, 5), round(scl.y, 5)],
                            collider=group in ("Terrain", "Props", "Village") and key not in ("RiverWater", "IceShards")))
    sky_dome(os.path.join(meshes_dir, "SkyDome.omesh"))

    lights = []
    for ob in bpy.data.objects:
        if ob.type != "LIGHT":
            continue
        L = ob.data
        if L.type == "SUN":
            d = ob.matrix_world.to_3x3() @ Vector((0, 0, -1))
            # Cycles sun strength is irradiance; Unity's Standard shader leaves out the 1/pi of the diffuse term
            lights.append(dict(name=ob.name, kind="directional", dir=u_vec(d), color=list(L.color),
                               intensity=round(L.energy / math.pi, 4)))
        else:
            # match Cycles' inverse-square falloff at 2 m with Unity's built-in attenuation (1 / (1 + 25 d^2 / range^2))
            e = L.energy
            rng = max(4.0, 0.3 * math.sqrt(e))
            intensity = e / (4 * math.pi ** 2 * 4.0) * (1 + 100.0 / rng ** 2)
            light = dict(name=ob.name, kind="point", pos=u_vec(ob.matrix_world.translation), color=list(L.color),
                         intensity=round(intensity, 3), range=round(rng, 2), shadows=ob.name == "LanternLight")
            if L.type == "SPOT":
                # a spot lights things far away: match Cycles at its throw distance instead of at 2 m
                throw = float(ob.get("throw", 18.0))
                rng = 2.5 * throw
                intensity = e / (4 * math.pi ** 2 * throw ** 2) * (1 + 25.0 * throw ** 2 / rng ** 2)
                light.update(kind="spot", intensity=round(intensity, 3), range=round(rng, 2), dir=u_vec(ob.matrix_world.to_3x3() @ Vector((0, 0, -1))),
                             angle=round(math.degrees(L.spot_size), 2))
            lights.append(light)
    cam = SCENE.camera
    fwd = cam.matrix_world.to_3x3() @ Vector((0, 0, -1))
    up = cam.matrix_world.to_3x3() @ Vector((0, 1, 0))
    sensor_h = cam.data.sensor_width * 9 / 16
    vfov = math.degrees(2 * math.atan(sensor_h / 2 / cam.data.lens))
    player = LAYOUT["player"]
    layout = dict(
        version=1,
        objects=objects,
        lights=lights,
        camera=dict(pos=u_vec(cam.matrix_world.translation), forward=u_vec(fwd), up=u_vec(up), fov=round(vfov, 3)),
        player=dict(pos=u_vec(player["pos"]), yaw_deg=round(-math.degrees(player["yaw"]), 3)),
        # wrapped in objects because Unity's JsonUtility cannot read nested arrays
        smoke=[dict(p=u_vec(p)) for p in LAYOUT["smoke"]],
        mist=dict(center=u_vec((-5, 30, 0.6)), size=u_vec((70, 50, 1.6))),
        river=[dict(p=u_vec((x, y, 0.0))) for x, y in RIVER],
        meshes=list(exported.values()),
        materials=[dict(name=k, **{kk: (vv if vv is not None else ([] if kk == "emission" else ""))
                                   for kk, vv in v.items()}) for k, v in MATSPEC.items()],
        exposure=SCENE.view_settings.exposure,
        white_level=list(SCENE.view_settings.curve_mapping.white_level),
        sky_strength=SCENE.world.node_tree.nodes["Background"].inputs["Strength"].default_value,
        # all values are linear and before exposure, like the Blender render; Unity applies the same exposure
        fog=dict(color=[0.2, 0.15, 0.3], density=0.012),
        ambient=dict(sky=[c * AMBIENT_STRENGTH for c in AMBIENT], equator=[c * AMBIENT_STRENGTH * 0.8 for c in AMBIENT],
                     ground=[c * AMBIENT_STRENGTH * 0.35 for c in AMBIENT]),
        bloom=dict(threshold=1.6, strength=0.28),
    )
    layout["stamp"] = stamp(layout, ((tex_dir, textures), (meshes_dir, [m + ".omesh" for m in exported] + ["SkyDome.omesh"])))
    with open(os.path.join(OUT, "hearthfield_ford.json"), "w") as fh:
        json.dump(layout, fh, indent=1)
    print("wrote layout with", len(objects), "objects,", len(exported), "meshes,", len(lights), "lights,",
          len(textures), "textures, stamp", layout["stamp"])


main()
