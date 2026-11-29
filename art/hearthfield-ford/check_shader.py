"""Compiles and runs the Unity shader that mixes tile versions, without Unity.

    python3 check_shader.py        (exits with 1 when anything differs, 2 when a tool is missing)

Unity cannot run in a cloud session, so this is the nearest thing to it: the text between
CGPROGRAM and ENDCG in TileVariants.shader is compiled as HLSL by glslang, translated to GLSL by
SPIRV-Cross and drawn by Mesa's software graphics card. Every pixel of a sheet of tile cells is
then compared with tilevariants.pick_version(), and with where inside the tile it should read.

Only Unity's own pieces are stand-ins (the lighting model, UnpackNormal and the fixed/half types),
so this checks the sums and the syntax, not how Unity wraps a surface shader.

Needs:  apt-get install glslang-tools spirv-cross libegl1 libgl1-mesa-dri
        pip install moderngl numpy
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tilevariants  # noqa: E402

SHADER = os.path.join(HERE, "..", "..", "client", "Assets", "Orthea", "Areas", "HearthfieldFord", "Shaders",
                      "TileVariants.shader")
CELLS = 48          # the test sheet shows CELLS x CELLS tile cells, centred on cell (0, 0)
PX = 8              # pixels per cell
T = 4               # texels per tile in the test tile sheet
# sheet columns, rows, tile cells per UV unit, seed
LAYOUTS = ((4, 2, 2, 0), (2, 2, 2, 0), (4, 4, 1, 3), (4, 2, 1, 11), (8, 2, 4, 5), (4, 2, 2, 1), (4, 2, 1, 0),
           (3, 3, 2, 2), (5, 1, 1, 7), (1, 1, 2, 0))

UNITY_STAND_INS = """
#define fixed float
#define fixed3 float3
#define fixed4 float4
#define half float
#define half3 float3
#define half4 float4
struct SurfaceOutputStandard
{
    fixed3 Albedo; float3 Normal; half3 Emission; half Metallic; half Smoothness; half Occlusion; fixed Alpha;
};
// as in UnityCG.cginc
float3 UnpackNormal(float4 packednormal)
{
    packednormal.x *= packednormal.w;
    float3 normal;
    normal.xy = packednormal.xy * 2 - 1;
    normal.z = sqrt(1 - saturate(dot(normal.xy, normal.xy)));
    return normal;
}
"""
ENTRY = """
float4 frag(float2 uv : TEXCOORD0) : SV_Target
{
    Input IN;
    IN.uv_MainTex = uv;
    SurfaceOutputStandard o;
    o.Albedo = 0; o.Normal = float3(0, 0, 1); o.Emission = 0; o.Metallic = 0; o.Smoothness = 0; o.Occlusion = 1; o.Alpha = 1;
    surf(IN, o);
    return float4(o.Albedo, o.Normal.z + o.Metallic + o.Smoothness);
}
"""
VERTEX = """#version 420
in vec2 pos;
in vec2 in_uv;
out vec2 uv;
void main() { uv = in_uv; gl_Position = vec4(pos, 0.0, 1.0); }
"""


def compile_shader(folder):
    """The shader's own HLSL as GLSL that a software graphics card can run."""
    with open(SHADER) as fh:
        body = fh.read().split("CGPROGRAM", 1)[1].split("ENDCG", 1)[0]
    body = "\n".join(line for line in body.splitlines() if not line.strip().startswith("#pragma"))
    hlsl = os.path.join(folder, "tilevariants.hlsl")
    spirv = os.path.join(folder, "tilevariants.spv")
    with open(hlsl, "w") as fh:
        fh.write(UNITY_STAND_INS + body + ENTRY)
    subprocess.run(["glslangValidator", "-D", "-S", "frag", "-e", "frag", "--hlsl-dx9-compatible", "-V", hlsl,
                    "-o", spirv], check=True, stdout=subprocess.DEVNULL)
    glsl = subprocess.run(["spirv-cross", spirv, "--version", "330", "--no-es", "--flatten-ubo"], check=True,
                          capture_output=True, text=True).stdout
    return glsl.replace("#version 330", "#version 420")


def run(glsl):
    import moderngl

    ctx = moderngl.create_context(standalone=True, backend="egl")
    print("drawn by:", ctx.info["GL_RENDERER"])
    prog = ctx.program(vertex_shader=VERTEX, fragment_shader=glsl)
    size = CELLS * PX
    half = CELLS / 2
    flat = ctx.texture((1, 1), 4, np.array([0.5, 0.5, 1.0, 1.0], dtype="f4").tobytes(), dtype="f4")
    flat.filter = (moderngl.NEAREST, moderngl.NEAREST)
    target = ctx.framebuffer(color_attachments=[ctx.texture((size, size), 4, dtype="f4")])
    py, px = np.mgrid[0:size, 0:size]                       # row 0 is the bottom row, as in a texture
    cx = px // PX - CELLS // 2
    cy = py // PX - CELLS // 2
    ok = True
    for cols, rows, cells, seed in LAYOUTS:
        wrong = dict(version=0, place=0)
        for axis in "uv":
            # a tile sheet whose red and green say which tile a texel is in, and whose blue says where in it
            ty, tx = np.mgrid[0:rows * T, 0:cols * T]
            sheet = np.zeros((rows * T, cols * T, 4), dtype="f4")
            sheet[..., 0] = (tx // T + 0.5) / cols
            sheet[..., 1] = (ty // T + 0.5) / rows
            sheet[..., 2] = ((tx if axis == "u" else ty) % T + 0.5) / T
            sheet[..., 3] = 1
            tex = ctx.texture((cols * T, rows * T), 4, sheet.tobytes(), dtype="f4")
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            tex.use(0)
            flat.use(1)
            prog["_MainTex"].value = 0
            prog["_BumpMap"].value = 1
            # the shader's settings in the order it declares them: _Color, then _BumpScale, _Glossiness,
            # _Metallic and _AmbientShare, then _Sheet
            prog["_Global"].write(np.array([1, 1, 1, 1, 1, 0, 0, 1, cols, rows, cells, seed], dtype="f4").tobytes())
            e = half / cells
            quad = np.array([-1, -1, -e, -e, 1, -1, e, -e, -1, 1, -e, e, 1, 1, e, e], dtype="f4")
            vao = ctx.vertex_array(prog, [(ctx.buffer(quad.tobytes()), "2f 2f", "pos", "in_uv")])
            target.use()
            ctx.viewport = (0, 0, size, size)
            ctx.clear(0, 0, 0, 0)
            vao.render(moderngl.TRIANGLE_STRIP)
            out = np.frombuffer(target.read(components=4, dtype="f4"), dtype="f4").reshape(size, size, 4)
            got = np.floor(out[..., 1] * rows).astype(np.int32) * cols + np.floor(out[..., 0] * cols).astype(np.int32)
            want = tilevariants.pick_version(cx, cy, seed, cols * rows)
            inside = ((px if axis == "u" else py) % PX + 0.5) / PX
            wrong["version"] += int((got != want).sum())
            # blue: the place inside the tile; alpha: a flat normal map must come out flat
            wrong["place"] += int((np.floor(out[..., 2] * T) != np.floor(inside * T)).sum())
            wrong["place"] += int((np.abs(out[..., 3] - 1.0) > 1e-5).sum())
        ok &= not any(wrong.values())
        print("Unity shader, sheet %dx%d, %d cells per UV unit, seed %2d: %d of %d pixels show the wrong version, "
              "%d read the wrong place in the tile" % (cols, rows, cells, seed, wrong["version"], 2 * size * size,
                                                       wrong["place"]))
    return ok


def main():
    missing = [tool for tool in ("glslangValidator", "spirv-cross") if not shutil.which(tool)]
    try:
        import moderngl  # noqa: F401
    except ImportError:
        missing.append("moderngl (pip)")
    if missing:
        print("check_shader: cannot run, missing", ", ".join(missing))
        return 2
    with tempfile.TemporaryDirectory() as folder:
        glsl = compile_shader(folder)
    good = run(glsl)
    print("Unity shader:", "compiles, and matches the reference in every pixel" if good else "DIFFERENT")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
