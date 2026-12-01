"""Generates the tileable textures for the Hearthfield Ford mood scene.

Run with plain Python 3 (numpy + Pillow + scipy):  python texgen.py <out_dir>
Every texture is periodic (built in the frequency domain or with np.roll),
so it tiles without seams in Blender and in Unity. Normal maps use the
OpenGL convention (+Y up), which both Blender and Unity expect.
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter
from scipy.special import ndtri

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grade import EXPOSURE, SKY_STRENGTH, WHITE_LEVEL  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "textures"
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- helpers
def fbm(h, w, beta=2.0, seed=0, lo=1.0, hi=None, aniso=(1.0, 1.0)):
    """Periodic fractal noise in 0..1 (power spectrum ~ 1/f^beta)."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(h)[:, None] * h * aniso[0]
    fx = np.fft.rfftfreq(w)[None, :] * w * aniso[1]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    amp = 1.0 / np.power(f, beta / 2.0)
    amp[f < lo] = 0.0
    if hi is not None:
        amp[f > hi] = 0.0
    amp[0, 0] = 0.0
    ph = rng.uniform(0, 2 * np.pi, amp.shape)
    spec = amp * (np.cos(ph) + 1j * np.sin(ph))
    n = np.fft.irfft2(spec, s=(h, w))
    n -= n.min()
    n /= max(n.max(), 1e-9)
    return n


def cells(h, w, count, seed=0):
    """Periodic Worley F1 distance (0 at the cell centre)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, (count, 2))
    yy, xx = np.mgrid[0:h, 0:w]
    yy = yy / h
    xx = xx / w
    d = np.full((h, w), 9.0)
    for py, px in pts:
        dy = np.abs(yy - py)
        dy = np.minimum(dy, 1 - dy)
        dx = np.abs(xx - px)
        dx = np.minimum(dx, 1 - dx)
        d = np.minimum(d, np.sqrt(dx * dx + dy * dy))
    return d / d.max()


def normal_from_height(hgt, strength=4.0):
    dx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5
    dy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5
    nx = -dx * strength * hgt.shape[1] / 256.0
    ny = dy * strength * hgt.shape[0] / 256.0  # image rows go down; OpenGL +Y up
    nz = np.ones_like(hgt)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    n = np.stack([nx / ln, ny / ln, nz / ln], -1)
    return ((n * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)


def lerp(a, b, t):
    t = t[..., None] if np.ndim(t) == 2 else t
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def save_rgb(name, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").save(os.path.join(OUT, name))


def save_gray(name, arr):
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), "L").save(os.path.join(OUT, name))


def srgb(hexstr):
    hexstr = hexstr.lstrip("#")
    return [int(hexstr[i:i + 2], 16) for i in (0, 2, 4)]


def smooth(t, a, b):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


S = 1024
SNOW_LIFT = 0.6    # how far the normals of the snow on a roof are tipped up its slope (the tangent of the angle)

# ---------------------------------------------------------------- snow
def snow():
    big = fbm(S, S, 2.6, 1, lo=2)
    mid = fbm(S, S, 2.0, 2, lo=8)
    fine = fbm(S, S, 1.2, 3, lo=64)
    crust = cells(S, S, 140, 4)
    h = 0.55 * big + 0.25 * mid + 0.08 * fine + 0.12 * smooth(crust, 0.0, 0.35)
    col = lerp(srgb("c9d3e6"), srgb("f4f7fc"), smooth(h, 0.25, 0.8))
    rng = np.random.default_rng(5)
    sparkle = (rng.random((S, S)) > 0.9985).astype(float)
    sparkle = np.array(Image.fromarray((sparkle * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) / 255.0
    col = col + sparkle[..., None] * 40
    save_rgb("snow_albedo.png", col)
    save_rgb("snow_normal.png", normal_from_height(h, 3.0))
    save_gray("snow_rough.png", 0.72 - sparkle * 0.5 + fine * 0.1)


# ---------------------------------------------------------------- log wall (4 logs per tile, logs run along U)
def logwall():
    yy, xx = np.mgrid[0:S, 0:S] / S
    logs = 4
    v = (yy * logs) % 1.0
    idx = np.floor(yy * logs).astype(int)
    prof = np.sqrt(np.clip(1 - (2 * v - 1) ** 2, 0, 1))  # round log profile
    grain = fbm(S, S, 2.0, 11, lo=2, aniso=(0.08, 1.0))  # stretched along U
    cracks = fbm(S, S, 1.6, 12, lo=20, aniso=(0.05, 1.0))
    crackmask = smooth(cracks, 0.78, 0.86)
    knots = smooth(1 - cells(S, S, 18, 13), 0.93, 0.99)
    gap = 1 - smooth(prof, 0.0, 0.35)
    moss = fbm(S, S, 2.2, 14, lo=4) * gap
    tone = np.array([0.9, 1.05, 0.95, 1.1])[idx]
    dark = srgb("1c140f")
    mid = srgb("3b2a1f")
    light = srgb("5a4433")
    c = lerp(dark, mid, smooth(grain, 0.2, 0.8))
    c = lerp(c, light, smooth(grain, 0.75, 1.0) * prof)
    c = c * tone[..., None] * (0.55 + 0.45 * prof[..., None])
    c = lerp(c, dark, np.clip(crackmask + knots * 0.7, 0, 1))
    c = lerp(c, srgb("3c4a26"), smooth(moss, 0.45, 0.7) * 0.85)
    c = lerp(c, srgb("0d0907"), gap * 0.6)
    h = prof * 0.8 + grain * 0.12 - crackmask * 0.15 - knots * 0.05
    save_rgb("logwall_albedo.png", c)
    save_rgb("logwall_normal.png", normal_from_height(h, 6.0))
    save_gray("logwall_rough.png", 0.82 + 0.1 * gap - 0.1 * prof)


# ---------------------------------------------------------------- roofs: thatch dusted with snow
def roofslope():
    """One whole slope of a thatched roof under a dusting of snow: the ridge is at the top of the picture, the
    eave at the bottom, and along the ridge (U) it repeats. The picture is as long as the hall's slope; a
    shorter slope shows its upper part (build_scene.py, ROOF_PICTURE), so the small houses show more straw.
    The thatch is laid in courses of bundles. On the upper half the snow lies in clumps on some of the
    bundles, with dark straw between, frosted pale in streaks down the slope, and the wind has swept most of
    it from a band under the ridge; lower down the clumps run together into a blue sheet that the straw pokes
    through in dashes, and above the eave the sheet ends in tongues over a band of dark, bare thatch. Also
    paints the bare thatch of the roofs' edges and undersides."""
    yy, xx = np.mgrid[0:S, 0:S] / S                         # yy: 0 at the ridge, 1 at the eave

    def unit(n):
        return (n - n.mean()) / n.std()

    def hash01(*keys):
        """A value in 0..1 that is the same for equal keys and unrelated between different ones."""
        h = np.zeros_like(keys[0], dtype=float)
        for i, k in enumerate(keys):
            h = h + k * (12.9898 + 65.71 * i)
        return (np.sin(h) * 43758.5453) % 1.0

    # 22 courses down the slope (a third of a metre each on the hall); their lines rise and fall along the ridge
    rows_f = yy * 22 + 0.5 * unit(fbm(S, S, 3.0, 67, lo=1, hi=7)) + 0.12 * unit(fbm(S, S, 1.0, 73, lo=6, hi=20))
    rows = rows_f % 1.0
    course = np.floor(rows_f)
    # every course is laid in bundles about three quarters of a metre wide, staggered from one course to the
    # next; each bundle holds its own share of snow, so the snow lies in separate clumps and not in long stripes
    bundles = 10
    bx = xx * bundles + hash01(course) * bundles + 0.3 * unit(fbm(S, S, 1.0, 74, lo=4, hi=16))
    bundle = np.floor(bx) % bundles
    share = hash01(course, bundle + 7.0)
    inb = bx % 1.0
    ends = smooth(inb, 0.0, 0.25) * (1 - smooth(inb, 0.75, 1.0))      # a clump thins out towards its ends
    lump = unit(fbm(S, S, 2.2, 63, lo=2, hi=6))                         # patches a few metres across
    dash = unit(fbm(S, S, 0.5, 61, lo=10, hi=24, aniso=(1.0, 0.35)))   # tufts, longer down the slope
    strand = fbm(S, S, 1.5, 62, lo=8, aniso=(1.0, 0.07))                # the straw itself
    grain = fbm(S, S, 1.0, 65, lo=70)
    pale = smooth(unit(fbm(S, S, 0.8, 75, lo=12, hi=48, aniso=(1.0, 0.25))), 0.0, 1.2)
    # the butt ends of a course are a step that holds no snow and shows as a dark line, deeper under some
    # bundles than others; the snow lies on the course just above it
    butt = smooth(rows, 0.76, 0.84) * (1 - smooth(rows, 0.92, 0.98)) * (0.5 + 0.5 * ends)
    butt = butt * (0.35 + 0.65 * hash01(course, bundle + 19.0))
    line = smooth(rows, 0.22, 0.36) * (1 - smooth(rows, 0.66, 0.78))
    # how much snow a place holds, measured so that it lies wherever this is above nought: least under the
    # ridge, more down the slope, and on the lowest third a sheet over the courses
    sheet = smooth(yy, 0.56, 0.74)
    swept = 1 - smooth(yy, 0.06, 0.18)                                  # the band under the ridge
    depth = -0.35 + 0.5 * smooth(yy, 0.05, 0.5) + 1.9 * sheet + 0.4 * lump - 0.8 * swept
    q = depth + line * ends * (2.2 * share - 0.2) - (1.0 - 0.8 * sheet) * butt
    # straw tufts poke through the snow in dark dashes, most of them at the butt ends of a course
    tuft = smooth(dash + 0.5 * butt, 1.1, 1.4) * (0.3 + 0.7 * sheet)
    cover = smooth(q, -0.1, 0.1) * (1 - tuft)
    # the bare straw is frosted pale in streaks down the slope, and most of all next to the snow
    frost = np.clip(0.7 * pale + 0.3 * smooth(q + 0.4, 0.0, 0.4), 0, 0.7) * (1 - 0.8 * butt) * (1 - tuft)
    frost = frost * (1 - 0.6 * swept)
    # the eave: the sheet ends in tongues some way above the edge, over a band of dark, bare thatch
    tongues = fbm(S, S, 1.8, 68, lo=4)[7][None, :]
    edge_y = 0.93 + 0.035 * tongues
    hang = 1 - smooth(yy, edge_y - 0.008, edge_y + 0.003)
    cover, frost = cover * hang, frost * (0.3 + 0.7 * hang)
    # under the snow roll on the ridge
    cover = np.maximum(cover, 1 - smooth(yy, 0.008, 0.016))
    tip = smooth(yy, 0.975, 1.0)
    # the light on the slopes is warmer than the sky's (the lamps reach them), so the straw is painted a
    # neutral dark that shows grey-brown, wetter and darker where it pokes through the sheet
    thatch = lerp(lerp(srgb("0a0a0b"), srgb("0a0b0e"), sheet), lerp(srgb("2a2827"), srgb("262a30"), sheet),
                  smooth(strand * 0.7 + 0.15 + 0.1 * grain, 0.3, 0.9))
    thatch = thatch * (1 - 0.6 * butt[..., None]) * (1 - 0.4 * tip[..., None])
    thatch = lerp(thatch, srgb("bcbcc0"), frost)
    # the snow of the clumps is a cold white that shows lilac-grey, the sheet's a blue that shows blue-white
    thick = smooth(q, 0.1, 1.2)
    thin_c = lerp(srgb("d0dae6"), srgb("7cbcec"), sheet)
    thick_c = lerp(srgb("f2f6ff"), srgb("a8e6ff"), sheet)
    c = lerp(thatch, lerp(thin_c, thick_c, np.clip(0.75 * thick + 0.25 * grain, 0, 1)), cover)
    h = (strand * 0.6 + 0.2 - 0.3 * butt) * 0.5 * (1 - cover) + (0.55 + 0.2 * thick) * cover
    save_rgb("roofslope_albedo.png", c)
    # the snow lies in steps on the courses, its upper faces flatter than the roof: its normals are tipped up
    # the slope (+V), so that it takes the light of the sky as the snow on the ground does
    n = normal_from_height(h, 7.0) / 127.5 - 1.0
    n[..., 1] += SNOW_LIFT * np.maximum(cover, frost) * n[..., 2]
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    save_rgb("roofslope_normal.png", (n * 0.5 + 0.5) * 255)
    # bare thatch for the edges and the underside of the roofs: a small tile of dark straw, the strands along V
    n = S // 2
    strand = fbm(n, n, 1.5, 161, lo=6, aniso=(1.0, 0.07))
    fine = fbm(n, n, 1.0, 162, lo=30, aniso=(1.0, 0.12))
    wisp = fbm(n, n, 2.2, 163, lo=2, aniso=(1.0, 0.5))      # bundles that have weathered lighter or darker
    c = lerp(srgb("211a14"), srgb("6a5846"), smooth(strand * 0.6 + fine * 0.4, 0.25, 0.9))
    save_rgb("thatch_albedo.png", c * (0.7 + 0.6 * wisp[..., None]))
    save_rgb("thatch_normal.png", normal_from_height(strand * 0.6 + fine * 0.4, 2.5))


# ---------------------------------------------------------------- bark (fibres run along V)
def bark():
    fib = fbm(S, S, 1.8, 31, lo=4, aniso=(1.0, 0.07))
    plates = cells(S, S, 60, 32)
    plates = np.array(Image.fromarray((plates * 255).astype(np.uint8)).resize((S, S)))
    furrow = smooth(fbm(S, S, 1.4, 33, lo=6, aniso=(1.0, 0.12)), 0.55, 0.75)
    lichen = smooth(fbm(S, S, 2.4, 34, lo=4), 0.68, 0.8)
    c = lerp(srgb("2b2119"), srgb("6a5847"), smooth(fib, 0.2, 0.9))
    c = lerp(c, srgb("17110c"), furrow * 0.8)
    c = lerp(c, srgb("7d8566"), lichen * 0.6)
    h = fib * 0.5 + (1 - furrow) * 0.5
    save_rgb("bark_albedo.png", c)
    save_rgb("bark_normal.png", normal_from_height(h, 7.0))


# ---------------------------------------------------------------- end grain (log ends, one disc per texture)
ENDGRAIN_VERSIONS = 8


def endgrain_version(seed, n):
    """One log end: growth rings around an off-centre pith, darker heartwood, a few drying cracks and
    faint saw marks. Every seed is a different log."""
    rng = np.random.default_rng(1000 + seed)
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5 - n / 2) / (n / 2)
    r = np.sqrt(xx * xx + yy * yy)
    # rings grow around the pith, which is rarely in the middle; they are a little oval and wavy
    px, py = rng.uniform(-0.16, 0.16, 2)
    squash = rng.uniform(0.86, 1.0)
    turn = rng.uniform(0, np.pi)
    ax = (xx - px) * np.cos(turn) + (yy - py) * np.sin(turn)
    ay = -(xx - px) * np.sin(turn) + (yy - py) * np.cos(turn)
    rr = np.sqrt(ax * ax + (ay / squash) ** 2)
    ang = np.arctan2(yy - py, xx - px)
    wob = (fbm(n, n, 2.6, 300 + seed, lo=2) - 0.5) * rng.uniform(0.05, 0.11)
    count = rng.uniform(13, 22)
    late = np.clip(np.sin((rr + wob) * count * 2 * np.pi) * 0.5 + 0.5, 0, 1) ** rng.uniform(1.6, 3.0)   # thin dark latewood
    fine = fbm(n, n, 1.4, 400 + seed, lo=12)
    light = np.array(srgb("b09c82"), float) * rng.uniform(0.9, 1.08)
    dark = np.array(srgb("6f5f4f"), float) * rng.uniform(0.88, 1.05)
    c = lerp(light, dark, late * 0.75 + fine * 0.25)
    # heartwood: the middle of the log is darker and warmer
    heart = 1 - smooth(rr, rng.uniform(0.25, 0.4), rng.uniform(0.5, 0.7))
    c = lerp(c, c * np.array([0.82, 0.72, 0.62]), heart * rng.uniform(0.35, 0.8))
    # weathering: grey patches on some logs
    grey = smooth(fbm(n, n, 2.2, 500 + seed, lo=2), 0.45, 0.8) * rng.uniform(0.0, 0.5)
    c = lerp(c, c.mean(-1, keepdims=True) * np.array([0.98, 1.0, 1.04]), grey)
    # saw marks: faint parallel lines
    saw_dir = rng.uniform(0, np.pi)
    saw = np.sin((xx * np.cos(saw_dir) + yy * np.sin(saw_dir)) * rng.uniform(55, 90) + fbm(n, n, 2.0, 600 + seed, lo=2) * 4)
    c = c * (1 + 0.035 * saw[..., None])
    # drying cracks run from near the pith towards the bark, widest part-way out
    crack = np.zeros((n, n))
    for _ in range(int(rng.choice([0, 1, 1, 2, 2, 3]))):
        a0 = rng.uniform(-np.pi, np.pi)
        reach = rng.uniform(0.45, 0.95)
        start = rng.uniform(0.0, 0.12)
        width = rng.uniform(0.012, 0.03)
        bend = (fbm(n, n, 2.4, int(rng.integers(1, 9999)), lo=2) - 0.5) * 0.5
        d = np.abs(np.angle(np.exp(1j * (ang - a0 - bend * rr)))) * rr           # distance from the crack line
        along = smooth(rr, start, start + 0.08) * (1 - smooth(rr, reach * 0.75, reach))
        w = width * (0.35 + 0.65 * np.sin(np.clip((rr - start) / max(reach - start, 1e-3), 0, 1) * np.pi))
        crack = np.maximum(crack, (1 - smooth(d, w * 0.4, w)) * along)
    c = lerp(c, srgb("241a12"), crack)
    # sapwood stain, bark, and the dark surround that every version shares
    c = lerp(c, srgb("5a3f26"), smooth(r, 0.80, 0.9) * rng.uniform(0.75, 1.0))
    c = lerp(c, srgb("2b2019"), smooth(r, 0.9, 0.95))
    return c


def endgrain():
    save_rgb("endgrain_albedo.png", endgrain_version(0, 512))       # the plain texture: one log end for every log
    for v in range(ENDGRAIN_VERSIONS):                              # the versions tileset.py puts on a sheet
        save_rgb("endgrain_v%d.png" % v, endgrain_version(v, 256))


# ---------------------------------------------------------------- weathered planks (grain along U)
def planks():
    yy, xx = np.mgrid[0:S, 0:S] / S
    boards = 4
    v = (yy * boards) % 1.0
    idx = np.floor(yy * boards).astype(int)
    grain = fbm(S, S, 1.8, 51, lo=3, aniso=(0.06, 1.0))
    seam = smooth(np.minimum(v, 1 - v), 0.0, 0.03)
    tone = np.array([1.0, 0.85, 1.1, 0.92])[idx]
    c = lerp(srgb("3a3129"), srgb("7a6c5c"), smooth(grain, 0.2, 0.95)) * tone[..., None]
    c = c * (0.35 + 0.65 * seam[..., None])
    h = grain * 0.3 + seam * 0.7
    save_rgb("planks_albedo.png", c)
    save_rgb("planks_normal.png", normal_from_height(h, 5.0))


# ---------------------------------------------------------------- granite with moss and lichen
def stone():
    base = fbm(S, S, 2.2, 61, lo=2)
    speck = fbm(S, S, 0.6, 62, lo=120)
    pits = smooth(1 - cells(S, S, 300, 63), 0.9, 0.97)
    moss = smooth(fbm(S, S, 2.4, 64, lo=3), 0.6, 0.75)
    lichen = smooth(fbm(S, S, 1.6, 65, lo=12), 0.74, 0.8)
    c = lerp(srgb("3d3e40"), srgb("8a8b88"), smooth(base * 0.7 + speck * 0.3, 0.2, 0.9))
    c = lerp(c, srgb("222322"), pits * 0.7)
    c = lerp(c, srgb("33421f"), moss * 0.85)
    c = lerp(c, srgb("a3ab8c"), lichen * 0.5)
    h = base * 0.6 + speck * 0.2 - pits * 0.2 + moss * 0.05
    save_rgb("stone_albedo.png", c)
    save_rgb("stone_normal.png", normal_from_height(h, 5.0))
    save_gray("stone_rough.png", 0.85 - moss * 0.1)


# ---------------------------------------------------------------- coarse wool
def wool():
    yy, xx = np.mgrid[0:S, 0:S]
    weave = (np.sin(xx / S * 2 * np.pi * 160) * np.sin(yy / S * 2 * np.pi * 160)) * 0.5 + 0.5
    felt = fbm(S, S, 1.4, 71, lo=8)
    blot = fbm(S, S, 2.6, 72, lo=2)
    c = lerp(srgb("1f1b18"), srgb("4a4239"), smooth(felt * 0.6 + weave * 0.25 + blot * 0.3, 0.2, 0.95))
    h = weave * 0.4 + felt * 0.6
    save_rgb("wool_albedo.png", c)
    save_rgb("wool_normal.png", normal_from_height(h, 3.0))


# ---------------------------------------------------------------- fur trim
def fur():
    """Wolf fur: grey-brown and shaggy, the hairs lying in locks."""
    f = fbm(S, S, 1.0, 81, lo=30, aniso=(1.0, 0.15))
    locks = fbm(S, S, 2.0, 82, lo=5, aniso=(1.0, 0.4))
    c = lerp(srgb("3d3229"), srgb("d2c2ac"), smooth(0.7 * f + 0.3 * locks, 0.36, 0.78))
    save_rgb("fur_albedo.png", c)
    save_rgb("fur_normal.png", normal_from_height(f, 4.0))


def cloak():
    """The wanderer's cloak, unrolled: U runs round the body (the picture goes round twice), V from the
    hem at the bottom to the shoulders. The cloth hangs in folds that are deep at the hem and die out at the
    shoulders; the folds are painted where build_scene.py pleats the cloak (fold in build_character), so
    light and shape agree. A sewn border runs round the cloak a hand's breadth above the hem."""
    yy, xx = np.mgrid[0:S, 0:S]
    u = xx / float(S)
    v = 1.0 - yy / (S - 1.0)                                  # 0 at the hem
    felt = fbm(S, S, 1.4, 71, lo=8)
    blot = fbm(S, S, 2.6, 72, lo=2)
    wander = 0.008 * (fbm(S, S, 2.4, 73, lo=1, hi=6) - 0.5)  # a fold does not hang quite straight
    ph = 2 * np.pi * 6 * (u + wander) + 0.5                   # six folds to the picture, twelve round the body
    fold = 0.72 * np.sin(ph) + 0.22 * np.sin(ph / 2 + 1.9) + 0.18 * np.sin(ph / 3 + 4.0)
    ridge = smooth(fold, -0.75, 0.8)                          # 1 on the back of a fold, which is broad and soft
    depth = 1.0 - 0.55 * smooth(v, 0.25, 1.0)
    light = 1.0 - depth * (1.0 - (0.1 + 0.9 * ridge ** 1.6))
    # dark olive brown, mottled where the felt is worn: the dusk light is blue, so the wool is painted warmer
    # than it shows
    base = lerp(srgb("2a2519"), srgb("7a6a48"), smooth(felt * 0.55 + blot * 0.45, 0.2, 0.9))
    c = base * light[..., None]
    # the border: a band of paler, tighter cloth between two seams, with a row of stitches along its middle
    band = smooth(v, 0.027, 0.031) * (1.0 - smooth(v, 0.043, 0.047))
    seam = np.maximum(1.0 - np.abs(v - 0.026) / 0.003, 1.0 - np.abs(v - 0.048) / 0.003).clip(0, 1)
    stitch = ((u * S) % 16 < 9) * (np.abs(v - 0.037) < 0.0022)
    c = c * (1.0 + 0.45 * band * (0.6 + 0.4 * felt))[..., None] * (1.0 - 0.55 * seam)[..., None]
    c = lerp(c, srgb("a39c7c"), stitch * 0.4 * light)
    save_rgb("cloak_albedo.png", c)
    save_rgb("cloak_normal.png", normal_from_height(0.5 * (fold * depth * 0.25 + 0.5) + 0.3 * felt, 4.0))


# ---------------------------------------------------------------- ice
def ice():
    """Frost on splash ice: pale ice under a crust of white frost that lies in grainy drifts, with the facets
    of small crystals catching the light. The tips of the ice fins and the plates in the pool."""
    cloud = fbm(S, S, 2.4, 91, lo=2)                 # where the frost lies thick
    drift = fbm(S, S, 1.6, 94, lo=6)
    grain = fbm(S, S, 0.8, 93, lo=24)                # the crystals themselves
    cr = cells(S, S, 520, 92)
    facet = 1.0 - smooth(cr, 0.0, 0.55)              # 1 in the middle of a crystal
    frost = smooth(0.55 * cloud + 0.3 * drift + 0.22 * grain + 0.16 * facet, 0.43, 0.63)
    c = lerp(srgb("93aab4"), srgb("f3f6f5"), frost)
    c = c * (0.86 + 0.28 * grain[..., None])
    c = lerp(c, srgb("ffffff"), smooth(facet * grain, 0.42, 0.6) * 0.5)
    save_rgb("ice_albedo.png", c)
    save_rgb("ice_normal.png", normal_from_height(0.4 * cloud + 0.25 * grain + 0.35 * facet, 5.0))


def ice_clear():
    """The body of a fin of splash ice: clear ice, pale as the dusk leaves it, with white veins of trapped air
    running up it and the thin bright lines of the facets and cracks inside it, where the plates it grew from meet.
    The picture is nearly grey: the scene's blue light and the camera's grade give it its colour, and the material
    lets it glow a little, as ice does with the sky behind it."""
    veins = fbm(S, S, 1.5, 96, lo=5, hi=220, aniso=(4.0, 1.0))
    fine = fbm(S, S, 1.0, 98, lo=24, aniso=(3.0, 1.0))
    milk = fbm(S, S, 2.4, 97, lo=2)
    v = smooth(0.7 * veins + 0.3 * fine, 0.55, 0.7)
    # the facets: straight lines where two plates meet, the edges of cells drawn out upwards as the ice grew (the
    # gap between the nearest and the next nearest of a set of points), small plates and a few big ones
    yy, xx = np.mgrid[0:S, 0:S] / S
    lines = np.zeros((S, S))
    for count, seed, width, weight in ((70, 99, 0.010, 1.0), (14, 95, 0.006, 0.7)):
        d1 = np.full((S, S), 9.0)
        d2 = np.full((S, S), 9.0)
        for py, px in np.random.default_rng(seed).uniform(0, 1, (count, 2)):
            dy = np.abs(yy - py)
            dx = np.abs(xx - px)
            d = np.sqrt(2.0 * np.minimum(dx, 1 - dx) ** 2 + 0.5 * np.minimum(dy, 1 - dy) ** 2)
            d2 = np.minimum(d2, np.maximum(d1, d))
            d1 = np.minimum(d1, d)
        lines = np.maximum(lines, weight * (1.0 - smooth(d2 - d1, 0.0, width)))
    c = lerp(srgb("8c9499"), srgb("c9cccf"), smooth(milk, 0.3, 0.8))
    c = lerp(c, srgb("f4f7f6"), v * 0.6)
    c = lerp(c, srgb("ffffff"), lines * 0.6)
    save_rgb("ice_clear_albedo.png", c)


# ---------------------------------------------------------------- white water below the ford (alpha)
def foam():
    """The white water below the ford (alpha), seen from above: four patches, one in each quarter of the picture,
    each fading out to a ragged edge inside its quarter. Top left, the foam pouring out from under the bridge's
    deck in tongues that run down the picture (with the current, towards the eye); top right, the churned water
    below the crib, broken into lumps and ridges of foam; below, two patches of standing waves, rolls lying across
    the current with white on their crests (see build_rapids)."""
    w = S // 2
    yy, xx = np.mgrid[0:w, 0:w]
    u, v = (xx + 0.5) / w, (yy + 0.5) / w
    # nothing at the border of a quarter: the torn edge can reach it, and a patch would then end in a straight cut
    # or pick up its neighbour's foam
    border = smooth(u, 0.0, 0.1) * smooth(1 - u, 0.0, 0.1) * smooth(v, 0.0, 0.1) * smooth(1 - v, 0.0, 0.1)
    out = np.zeros((S, S, 4))
    for col0, row0, seed, look in ((0, 0, 211, "splash"), (1, 0, 221, "churn"), (0, 1, 231, "waves"), (1, 1, 241, "waves")):
        lump = fbm(w, w, 2.4, seed, lo=2, hi=24)
        froth = fbm(w, w, 1.4, seed + 1, lo=10, hi=150)
        ragged = fbm(w, w, 2.0, seed + 3, lo=3, hi=30)
        # a patch is seen small in the hero shot: its foam lies in coarse lumps and ridges, which survive there,
        # and its edge is torn, so that it does not read as a round blot
        edge = smooth(1.0 - np.hypot((u - 0.5) / 0.42, (v - 0.5) / 0.42) - 1.1 * (ragged - 0.5), 0.0, 0.3)
        if look == "splash":
            tongues = fbm(w, w, 1.8, seed + 2, lo=3, hi=60, aniso=(1.0, 0.35))
            body = 0.45 * tongues + 0.3 * lump + 0.25 * froth
            a = 0.9 * smooth(body * (0.35 + 0.65 * edge), 0.3, 0.52) * edge
        elif look == "churn":
            ridge = 1.0 - np.abs(2.0 * fbm(w, w, 2.0, seed + 2, lo=3, hi=14) - 1.0)
            a = (0.04 + 0.9 * smooth(0.35 * lump + 0.5 * ridge + 0.15 * froth, 0.52, 0.66)) * edge
        else:
            rolls = 1.0 - np.abs(2.0 * fbm(w, w, 2.2, seed + 2, lo=2, hi=12, aniso=(0.3, 1.0)) - 1.0)
            # the foam thins out towards the edge into a few last flecks, so the patch has no outline of its own
            thin = 0.55 + 0.2 * (1.0 - edge)
            a = (0.04 + 0.9 * smooth(0.6 * rolls + 0.25 * lump + 0.15 * froth, thin, thin + 0.15)) * edge
        a = a * border
        cell = (slice(row0 * w, (row0 + 1) * w), slice(col0 * w, (col0 + 1) * w))
        out[cell + (slice(0, 3),)] = lerp(srgb("aebdcc"), srgb("f3f5f7"), smooth(a, 0.15, 0.8))
        out[cell + (3,)] = np.clip(a, 0, 1) * 255
    Image.fromarray(out.astype(np.uint8), "RGBA").save(os.path.join(OUT, "rapids_foam.png"))


# ---------------------------------------------------------------- water ripples
def water():
    """Ripples on the river (normal map): short choppy wavelets that run every way. The picture is square and the
    river maps it square (build_water), so no direction is drawn out into streaks. The wavelets are the lines
    where a noise crosses its middle, sharpened into crests, and they ride on a slow swell."""
    swell = fbm(S, S, 3.0, 101, lo=2, hi=12)
    chop = fbm(S, S, 2.0, 102, lo=8, hi=48)
    fine = fbm(S, S, 1.6, 103, lo=40, hi=160)
    crest = 1.0 - np.abs(2.0 * chop - 1.0)
    save_rgb("water_normal.png", normal_from_height(0.3 * swell + 0.55 * crest + 0.15 * fine, 2.0))


# ---------------------------------------------------------------- spruce branch card (alpha)
def needles():
    """A spruce bough seen from above: the branch runs from the trunk (bottom) to its tip (top) and carries
    side twigs, which carry smaller twigs, all of them thick with short needles."""
    w, h = 512, 1024
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(111)
    step = 3.0

    def twig(x, y, ang, length, width, depth):
        steps = max(2, int(length / step))
        bend = rng.uniform(-0.3, 0.3) / steps if depth else 0.0
        pts = [(x, y)]
        angs = [ang]
        for _ in range(steps):
            ang += bend
            x += math.cos(ang) * step
            y += math.sin(ang) * step
            pts.append((x, y))
            angs.append(ang)
        d.line(pts, fill=(44, 33, 25, 255), width=max(1, int(width)))
        nl = (15.0, 12.0, 9.0)[depth]
        for i, ((px, py), a0) in enumerate(zip(pts, angs)):
            t = i / steps
            for side in (-1, 1):
                a = a0 + side * rng.uniform(0.4, 1.05)
                g = rng.uniform(34, 72)
                ln = nl * (1.0 - 0.45 * t) * rng.uniform(0.7, 1.1)
                d.line([(px, py), (px + math.cos(a) * ln, py + math.sin(a) * ln)],
                       fill=(int(g * 0.45), int(g), int(g * 0.62), 255), width=2)
        if depth < 2:
            n = max(2, int(length / (33.0, 15.0)[depth]))
            for i in range(1, n + 1):
                t = min(0.98, max(0.02, (i + rng.uniform(-0.35, 0.35)) / (n + 1)))
                px, py = pts[int(t * steps)]
                a0 = angs[int(t * steps)]
                # the bough is widest a quarter of the way out and narrows to its tip
                env = (0.45 + 0.55 * min(1.0, t / 0.22)) * (1.0 - 0.8 * t) ** 0.8
                for side in (-1, 1):
                    if rng.random() < 0.1:
                        continue
                    a = a0 + side * rng.uniform(0.7, 1.05)
                    ln = length * (0.30, 0.40)[depth] * env * rng.uniform(0.6, 1.1)
                    if ln > 8:
                        twig(px, py, a, ln, max(1.0, width * 0.5), depth + 1)

    twig(w / 2, h - 6, -math.pi / 2, h - 34, 7, 0)
    img = img.filter(ImageFilter.SMOOTH)
    img.save(os.path.join(OUT, "spruce_branch.png"))


# ---------------------------------------------------------------- rune stone carving (serpent knot band)
def runes():
    """The carving mask of the rune stone (white = stone cut away): one serpent whose body runs down the band,
    round a loop at the bottom, back up and round a loop at the top, so that its two halves twist round each
    other in five crossings, over and under in turn. Its body is drawn as on a rune stone: a groove along each
    edge, two fingers wide, and a row of drilled dots down its middle. Where one half passes over the other,
    its grooves and dots run on across the one beneath. The band on the stone is 0.46 m wide and 2.49 m tall
    (STONE_BAND in build_scene.py), and the picture is drawn to that measure."""
    from scipy.spatial import cKDTree
    w, h = 512, 3072
    band_w, band_h = 0.46, 2.49
    a, crossings = 0.145, 5              # how far each half swings out from the middle; how often they cross
    body, groove_w = 0.10, 0.026        # the body's width between its grooves, and a groove's width
    dot_r, dot_step = 0.014, 0.044
    margin = 0.03
    L = (band_h - 2 * margin - 2 * a) / crossings      # from one crossing to the next
    y1 = margin + a                     # where the halves are widest under the top loop
    y2 = y1 + crossings * L
    cx = band_w / 2
    ys = np.linspace(y1, y2, 4000)
    swing = a * np.cos(np.pi * (ys - y1) / L)
    t = np.linspace(0.0, np.pi, 400)
    # the path of the body, top to bottom down one half, round the bottom loop, up the other, round the top loop
    down = np.stack([cx + swing, ys], -1)
    side = np.sign(down[-1, 0] - cx)
    bottom = np.stack([cx + side * a * np.cos(t), y2 + a * np.sin(t)], -1)
    up = np.stack([cx - swing, ys], -1)[::-1]
    top = np.stack([cx - a * np.cos(t), y1 - a * np.sin(t)], -1)
    path = np.concatenate([down, bottom, up, top])
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    yy, xx = np.mgrid[0:h, 0:w]
    px = np.stack([(xx.ravel() + 0.5) * band_w / w, (yy.ravel() + 0.5) * band_h / h], -1)
    d, j = cKDTree(path).query(px)
    # each half on its own, for the crossings: there the half that lies on top keeps its own grooves and dots
    split = len(down) + len(bottom) // 2
    d1, j1 = cKDTree(path[:split]).query(px)
    d2, j2 = cKDTree(path[split:]).query(px)
    j2 = j2 + split
    k = np.clip(np.round((px[:, 1] - y1 - L / 2) / L), 0, crossings - 1)
    near = np.abs(px[:, 1] - (y1 + L / 2 + k * L)) < 0.35 * L
    first_on_top = k % 2 == 0
    d_top, j_top = np.where(first_on_top, d1, d2), np.where(first_on_top, j1, j2)
    d_under = np.where(first_on_top, d2, d1)
    crossing = near & (d_top < body / 2 + 0.7 * groove_w) & (d_under < body / 2 + groove_w)

    def carve(dist, idx):
        groove = 1.0 - smooth(np.abs(dist - body / 2), 0.35 * groove_w, 0.65 * groove_w)
        off = ((along[idx] / dot_step) % 1.0 - 0.5) * dot_step
        dots = 1.0 - smooth(np.sqrt(off * off + dist * dist), 0.6 * dot_r, 1.1 * dot_r)
        return np.maximum(groove, dots)

    both = np.where(crossing, carve(d_top, j_top), carve(d, j)).reshape(h, w).astype(np.float32)
    save_gray("runes_mask.png", both)
    # The same carving for Unity, which draws it with two detail maps instead of moving the stone's surface.
    # The maps clamp at their border, so a thin frame round the band is left uncarved.
    h, w = both.shape
    yy, xx = np.mgrid[0:h, 0:w]
    frame = smooth(np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)).astype(np.float32), 1.0, 9.0)
    cut = both * frame
    # Detail albedo: Unity multiplies the stone's colour by this picture times 4.59 (in linear light), so mid
    # grey leaves the stone as it is and the grooves come out nearly black, as they do in Blender.
    left = (1.0 - 0.96 * cut) / 4.594794
    Image.fromarray(np.round(to_srgb(left)).astype(np.uint8), "L").save(os.path.join(OUT, "runes_detail_albedo.png"))
    # Detail normal: the grooves are drawn as if cut 20 mm deep; this is the slope of one step of the mask over
    # a pixel.
    steep = 0.02 / (band_w / w)
    hgt = -gaussian_filter(cut, 0.8)
    dx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5
    dy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5      # image rows go down; OpenGL +Y up
    nx, ny = -dx * steep, dy * steep
    ln = np.sqrt(nx * nx + ny * ny + 1.0)
    save_rgb("runes_detail_normal.png", (np.stack([nx / ln, ny / ln, 1.0 / ln], -1) * 0.5 + 0.5) * 255)


def runestone():
    """The rune stone's own rock: Astra's granite, four pictures of it to the sheet (one sheet covers 2.2 m of
    the stone), under what a standing stone gathers: dark moss in broad patches, pale lichen in spots, and
    streaks where the rain runs down it."""
    g = np.asarray(Image.open(os.path.join(OUT, "astra_granite_albedo.png")).convert("RGB")).astype(np.float32)
    g = np.tile(g, (2, 2, 1))
    n = g.shape[0]
    moss = smooth(fbm(n, n, 2.2, 211, lo=2), 0.5, 0.68)
    runs = smooth(fbm(n, n, 1.8, 213, lo=4, aniso=(1.0, 0.18)), 0.55, 0.75)
    lichen = smooth(fbm(n, n, 1.2, 214, lo=18), 0.6, 0.68) * smooth(fbm(n, n, 2.4, 215, lo=3), 0.4, 0.6)
    c = g * (1.0 - 0.5 * moss[..., None])
    c = lerp(c, c * np.array([0.7, 0.88, 0.6]), moss * 0.7)
    c = c * (1.0 - 0.3 * runs[..., None])
    c = lerp(c, srgb("c2c4ae"), lichen * 0.6)
    save_rgb("runestone_albedo.png", c)
    nm = np.asarray(Image.open(os.path.join(OUT, "astra_granite_normal.png")).convert("RGB"))
    Image.fromarray(np.tile(nm, (2, 2, 1)), "RGB").save(os.path.join(OUT, "runestone_normal.png"))


def astra_picture(name):
    """A picture painted by the Astra image model, read from the astra folder where it is kept, so a painter can
    build on it before __main__ copies the Astra pictures into the textures folder."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "astra", name)
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)


def stonefrost():
    """The frost on the tops of the stepping stones: the top of one stone in each quarter of the picture, its near
    edge at the bottom of the quarter. A few broad patches, a broken band along the near edge over the nearest fifth
    of the top, and a thin rime over all of it, so the rock between the patches is grey with frost rather than bare.
    The patches are broad because a top is seen almost edge on: finer frost blurs into an even grey there. The alpha
    is how much frost there is; the edges of every quarter are clear, so the border of the skin it lies on never
    shows."""
    n = S // 2
    yy, xx = np.mgrid[0:n, 0:n]
    u, v = xx / (n - 1.0), 1.0 - yy / (n - 1.0)          # v runs from the near edge (0) to the far edge (1)
    rgba = np.zeros((S, S, 4), np.float32)
    for k in range(4):
        patches = fbm(n, n, 3.0, 221 + k, lo=2)
        rim = fbm(n, n, 1.8, 229 + k, lo=6, aniso=(1.0, 0.35))      # broken across the band, from front to back
        grain = fbm(n, n, 1.0, 225 + k, lo=40)
        near = smooth(0.28 - v, 0.0, 0.2)
        cover = np.maximum(smooth(patches, 0.56, 0.63), near * smooth(rim, 0.58, 0.68))
        a = np.maximum(cover * (0.75 + 0.25 * smooth(grain, 0.3, 0.7)), 0.12 * (0.6 + 0.8 * grain))
        a *= smooth(u, 0.0, 0.05) * smooth(1 - u, 0.0, 0.05) * smooth(v, 0.0, 0.03) * smooth(1 - v, 0.0, 0.06)
        col = lerp(srgb("dde2eb"), srgb("f8f9fc"), smooth(cover * grain, 0.1, 0.7))
        r0, c0 = (k // 2) * n, (k % 2) * n
        rgba[r0:r0 + n, c0:c0 + n, :3] = col
        rgba[r0:r0 + n, c0:c0 + n, 3] = a * 255
    Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA").save(os.path.join(OUT, "stone_frost.png"))


def fordstone():
    """The granite of the ford's stepping stones: Astra's granite, a little paler and browner, washed by the river and
    stained by the peat in its water, in broad patches."""
    g = astra_picture("astra_granite_albedo.png")
    stain = fbm(g.shape[0], g.shape[1], 2.2, 241, lo=2)
    c = g * np.array([1.28, 1.2, 1.1]) * (0.7 + 0.6 * stain[..., None])
    save_rgb("fordstone_albedo.png", c)


def bridgelog():
    """The bark of the old bridge's logs with frost along their tops: Astra's bark, laid round a log from its top
    line (U 0) down to its bottom line (U 1) on both sides, V along the log. The frost is a thin dusting in patches,
    most of it on the top line, thinning down the flanks; the underside is bare and darker, wet from the river."""
    bark = astra_picture("astra_bark_albedo.png")
    bark = lerp(bark, np.repeat(bark.mean(-1, keepdims=True), 3, -1), 0.6) * 1.25     # long dead: greyer and paler
    h, w = bark.shape[:2]
    u = np.broadcast_to(np.arange(w)[None, :] / (w - 1.0), (h, w))
    patches = fbm(h, w, 2.0, 231, lo=3, aniso=(1.0, 0.4))       # drawn out along the log
    grain = fbm(h, w, 1.0, 232, lo=30)
    top = 1.0 - smooth(u, 0.05, 0.4)
    frost = top ** 0.7 * (0.45 + 0.55 * smooth(patches, 0.3, 0.6)) * (0.6 + 0.4 * smooth(grain, 0.2, 0.8))
    c = bark * (1.0 - 0.3 * smooth(u, 0.55, 0.9)[..., None])
    c = lerp(c, srgb("dfe3ec"), np.clip(frost, 0.0, 0.95))
    save_rgb("bridgelog_albedo.png", c)


def reflection():
    """A lamp's reflection lying on dark water (alpha): a column of light that the ripples break into dashes.
    The top of the picture is the far end, under the lamp, where it is brightest; it trails away towards the
    bottom, the end nearest the eye. The left half holds a lamp's full column on the calm pool, the right half
    a faint and sparse one, the glints a lamp leaves on the broken river."""
    w, h = 128, 512
    half_w = w // 2
    yy, xx = np.mgrid[0:h, 0:half_w]
    u = (xx + 0.5) / half_w - 0.5
    v = (yy + 0.5) / h
    rgba = np.zeros((h, w, 4))
    rgba[..., :3] = 255.0
    for side, (n, share, gain, seed) in enumerate(((40, 0.78, 1.0, 231), (30, 0.4, 0.45, 232))):
        rng = np.random.default_rng(seed)
        lit = rng.random(n) < share                  # the dashes, one above the other, each with its own width
        half = rng.uniform(0.06, 0.26, n)
        shift = rng.uniform(-0.15, 0.15, n)
        k = np.minimum((v * n).astype(int), n - 1)
        row = np.sin(np.pi * (v * n - k)) ** 0.6    # a dash fades at its upper and lower edge
        env = smooth(v, 0.0, 0.05) * smooth(1 - v, 0.0, 0.2) * (1.0 - 0.25 * v)
        a = np.exp(-(((u - shift[k]) / half[k]) ** 2)) * row * lit[k] * env * gain
        rgba[:, side * half_w:(side + 1) * half_w, 3] = np.clip(a, 0, 1) * 255
    Image.fromarray(rgba.astype(np.uint8), "RGBA").save(os.path.join(OUT, "lamp_reflection.png"))


# ---------------------------------------------------------------- lit window (mullions, warm glass)
def window():
    w, h = 256, 256
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    glow = 1 - np.sqrt((xx - 0.5) ** 2 + (yy - 0.55) ** 2) * 1.2
    c = lerp(srgb("8a3e0c"), srgb("ffcf7a"), np.clip(glow, 0, 1))
    frame = (np.abs(xx - 0.5) < 0.04) | (np.abs(yy - 0.5) < 0.04) | (xx < 0.07) | (xx > 0.93) | (yy < 0.07) | (yy > 0.93)
    c[frame] = srgb("1a120c")
    save_rgb("window_albedo.png", c)


# ---------------------------------------------------------------- sky panorama (equirectangular, used in Blender and as the Unity skybox)
def to_linear(c):
    c = np.clip(c / 255.0, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055) * 255.0


def sky():
    """The dusk sky. The colours are painted as they should look on screen; the camera's grade (grade.py) is
    undone at the end, so the picture comes out as painted once the camera has applied it. The hero render sees
    the low sky through the haze over the far forest (DistanceHaze in build_scene.py), which takes about a
    quarter of the afterglow's light and lays its own blue over it, so the glow is painted hotter and more orange
    than it shows there: its hottest red lies past white before the grade."""
    w, h = 4096, 2048
    yy, xx = np.mgrid[0:h, 0:w]
    lat = (0.5 - yy / h) * np.pi
    lon = (xx / w) * 2 * np.pi - np.pi
    el = np.degrees(lat)
    sun_lon = -0.26
    dl = np.angle(np.exp(1j * (lon - sun_lon)))
    low = np.array(srgb("4f4468"), float)
    mid = np.array(srgb("3c385e"), float)
    # the upper sky is dark blue over the afterglow and a little lighter to the right of it, as far round as the
    # east; from there it darkens again towards the south, so that the picture's two ends, which meet due south,
    # are the same colour
    east = (smooth(lon, -0.09, 0.05) * (1 - smooth(lon, 1.5, 3.0)))[..., None]
    top = lerp(np.array(srgb("283060"), float), np.array(srgb("3a4070"), float), east)
    zen = np.array(srgb("14183a"), float)
    c = lerp(low, mid, smooth(el, 2.0, 6.5))
    c = lerp(c, top, smooth(el, 6.5, 10.0))
    c = lerp(c, zen, smooth(el, 20.0, 60.0))
    # Opposite the afterglow the earth's own shadow lies on the sky: a band of dark slate blue a few degrees high
    # along the horizon, and over it the Belt of Venus, a faint rose band fading up into the night. Both are broad
    # and fade a long way round towards the sun; their top edges wander a little.
    anti = np.angle(np.exp(1j * (lon - sun_lon - np.pi)))         # radians from the point opposite the sun
    across = 1 - smooth(np.abs(anti), 0.8, 1.9)                    # none of it within 70 degrees of the sun
    edge = 5.2 + 0.5 * np.sin(3.0 * lon + 0.7) + 0.3 * np.sin(7.0 * lon + 2.1)
    shadow = across * (1 - smooth(el, edge - 2.0, edge + 1.5))
    belt = across * np.exp(-((el - edge - 5.0) / 4.0) ** 2)
    c = lerp(c, srgb("262a4c"), (shadow * 0.75)[..., None])
    # afterglow: a wide mauve halo, and over it a broad band of fire lying on the far hills, hottest and
    # yellowest down on the ridge. Its top edge sinks away from the sun, and above it the sky goes salmon, then
    # rose into the purple
    halo = np.exp(-(dl / 0.42) ** 2) * np.exp(-np.clip(el - 1.0, 0, None) / 4.0)
    c = lerp(c, srgb("9a5a70"), np.clip(halo * 0.8, 0, 1))
    # higher up the glow only reaches the sky to the left, over the far forest
    high = np.exp(-((lon + 0.44) / 0.17) ** 2) * np.exp(-np.clip(el - 4.0, 0, None) / 4.0) * smooth(el, 4.0, 6.0)
    c = lerp(c, srgb("93607a"), np.clip(high * 0.7, 0, 1))
    # and to the right of the sun, over the mountain's foot, it lights the open sky lavender
    aside = np.exp(-((dl - 0.17) / 0.12) ** 2) * np.exp(-((el - 5.6) / 1.3) ** 2)
    c = lerp(c, srgb("a890b8"), np.clip(aside * 0.6, 0, 1))
    foot = np.exp(-(np.clip(3.0 - el, 0, None) / 2.5) ** 2)       # below the ridge the glow fades to the horizon
    rim = 4.8 - 3.0 * np.abs(dl)                                  # the top of the hottest part, in degrees
    side = np.where(dl > 0, 0.85, 1.0)                            # towards the mountain the glow dies sooner
    band = np.exp(-(dl / (0.2 * side)) ** 2) * np.where(el > rim, np.exp(-((el - rim) / 0.45) ** 2), foot)
    warm = np.exp(-(dl / (0.26 * side)) ** 2) * np.where(el > 5.3, np.exp(-((el - 5.3) / 1.1) ** 2), foot)
    c = lerp(c, srgb("a0604a"), np.clip(warm * 0.8, 0, 1))
    # The band is not even: long streaks of it burn brighter than others, and a few thin dark wisps cross its
    # top. Low down, on the ridge, it burns clearest.
    thin = fbm(h, w, 2.1, 151, lo=5, aniso=(0.07, 1.0))
    wisp = fbm(h, w, 1.8, 153, lo=14, aniso=(0.05, 1.0))
    streak = fbm(h, w, 2.4, 157, lo=4, aniso=(0.06, 1.0))
    bars = smooth(0.7 * thin + 0.3 * wisp, 0.5, 0.62) * smooth(el, 3.2, 4.0)
    fire = np.clip(band * 1.3, 0, 1)
    c = lerp(c, srgb("e07a46"), fire * (1.0 - 0.5 * bars))
    c = lerp(c, srgb("8a4838"), fire * bars * 0.35)              # in front of the fire a wisp is rust, not purple
    hot = np.clip(band * 2.4 - 1.2, 0, 1) * smooth(streak, 0.25, 0.55) * (1.0 - 0.8 * bars)
    c = lerp(c, np.array((274.0, 202.0, 128.0)), hot)

    def ribbon(seed, lo):
        """A line that wanders across the sky: one row of fractal noise, scaled to a spread of one."""
        r = fbm(64, w, 2.2, seed, lo=lo)[32]
        return ((r - r.mean()) / r.std())[None, :]

    # Two long layers of cloud over the glow: plum where its light does not reach them, lit salmon and pink
    # along their undersides, most of all on the left, over the sun. (bottom, thickness in degrees; dark and lit
    # colour; how far up the underside the light reaches; how far right of the sun the layer runs, in radians:
    # the low one ends soon, so the open sky shows there)
    tex = fbm(h, w, 3.0, 163, lo=4, aniso=(0.18, 1.0))
    for seed, base, thick, dark, lit, reach, right in ((161, 6.1, 1.3, "553848", "c4826c", 0.45, 0.2),
                                                       (171, 7.6, 3.2, "2e2440", "e0968e", 1.1, 0.6)):
        depth = el - (base + 0.4 * ribbon(seed, 3) - 2.0 * (tex - 0.5))      # the denser parts hang lower
        body = smooth(depth, -0.5, 0.5) * (1 - smooth(depth - thick * (1 + 0.3 * ribbon(seed + 1, 3)), -0.5, 0.5))
        ends = np.exp(-(dl / np.where(dl > 0, right, 0.6)) ** 2)
        body = body * smooth(tex + 0.1 * ribbon(seed + 2, 6), 0.32, 0.52) * ends
        light = np.exp(-np.clip(depth, 0, None) / reach) * np.exp(-((dl + 0.05) / 0.13) ** 2)
        c = lerp(c, lerp(srgb(dark), srgb(lit), np.clip(light, 0, 1)), body)
    # big clouds over the upper sky: dark banks with lilac gaps, and lit lavender masses on the right
    cl = fbm(h, w, 2.5, 131, lo=3, aniso=(0.28, 1.0))
    cl2 = fbm(h, w, 2.0, 137, lo=10, aniso=(0.2, 1.0))
    cloud = 0.7 * cl + 0.3 * cl2
    cmask = smooth(cloud, 0.38, 0.56) * smooth(el, 7.5, 10.0) * (1 - smooth(el, 40.0, 70.0))
    # the glow's light on the clouds and the clear sky right of it reaches only so high: above the top of the hero
    # shot (13 degrees up) it fades out, so that it stands as no pale column up to the zenith
    bright = smooth(lon, -0.1, 0.06) * (1 - smooth(lon, 0.2, 0.45)) * smooth(el, 9.8, 11.2)
    bright = bright * (1 - smooth(el, 14.0, 22.0))
    cloudcol = lerp(srgb("1c1e46"), srgb("847cb6"), (bright * smooth(cl, 0.42, 0.66))[..., None])   # soft-lit
    cloudcol = lerp(cloudcol, srgb("6a4664"), np.clip(halo * 2.2, 0, 1) * 0.8)
    c = lerp(c, cloudcol, cmask * 0.92)
    # the Belt of Venus is the air's own glow, so it lies over the clouds as well
    c = lerp(c, srgb("7a5274"), (belt * 0.4)[..., None])
    # the clear sky between the banks is a little lighter on the right as well
    c = lerp(c, srgb("585a98"), (bright * (1 - cmask) * smooth(el, 8.0, 11.0) * 0.5)[..., None])
    grade = np.array(WHITE_LEVEL) / (2.0 ** EXPOSURE * SKY_STRENGTH)
    # the glow's red lies past white (see above): it goes into the grade unclipped
    c = to_srgb(to_linear(c) * np.clip(c / 255.0, 1.0, None) ** 2.4 * grade)
    rng = np.random.default_rng(132)
    st = np.zeros((h, w))
    # Stars, sparse as in the reference (with the snowfall in front of them, some sixty specks over the hero
    # shot's sky): the dusk is still light, so most are faint, and the few bright ones are a little bigger. Each
    # is a small soft cross, so that it outlasts the camera's pixel filter, and they show dimly through the thin
    # cloud banks
    n = 6000
    u = rng.random((n, 3))                  # one row a star, so a star keeps its place whatever n is
    sy = (u[:, 0] * int(h * 0.47)).astype(int)
    sx = (u[:, 1] * w).astype(int)
    v = (0.35 + 0.65 * u[:, 2]) ** 3.0
    st[sy, sx] = v
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        st[np.clip(sy + dy, 0, h - 1), (sx + dx) % w] += 0.45 * v
    big = v > 0.8
    st[sy[big] + 1, (sx[big] + 1) % w] += 0.4 * v[big]
    st = st * (1 - cmask * 0.45) * smooth(el, 5.0, 9.0) * (1 - np.clip(halo * 2.0 + high * 1.5, 0, 1))
    st = st * (1 - 0.6 * belt)
    c = c + st[..., None] * 255
    # Below the horizon the sky is never seen but through gaps in the land far off, and in what mirrors catch: there
    # it is the haze over the distant land, the colour the horizon has in each direction, darkening a little and
    # turning towards a dusky violet further down. No dark band can show under the horizon, from however high.
    below = lat < 0
    # the last row above the horizon, column by column, softened along the horizon (round the picture's ends too),
    # so that the streaks of the afterglow do not run on downwards
    horizon = gaussian_filter(np.clip(c[h // 2 - 1], 0, 255), (w / 360.0 * 4.0, 0), mode="wrap")[None, :, :]
    haze = to_srgb(to_linear(np.array(srgb("3e3858"), float)) * grade)
    down = smooth(-el, 0.0, 4.0)[..., None]
    dusk = to_srgb(to_linear(lerp(horizon, haze, down * 0.8)) * (1.0 - 0.2 * smooth(-el, 0.0, 15.0)[..., None]))
    c[below] = dusk[below]
    Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)).save(os.path.join(OUT, "sky_pano.png"))


def moon():
    n = 256
    yy, xx = (np.mgrid[0:n, 0:n] - n / 2) / (n / 2)
    r1 = np.sqrt(xx ** 2 + yy ** 2)
    # a thin crescent, its horns reaching far round: the dark disc is nearly as big as the moon's own
    r2 = np.sqrt((xx - 0.45) ** 2 + (yy + 0.15) ** 2)
    a = smooth(1 - r1, 0.0, 0.06) * smooth(r2, 1.08, 1.14)
    img = np.zeros((n, n, 4))
    img[..., 0] = 255
    img[..., 1] = 244
    img[..., 2] = 220
    img[..., 3] = a * 255
    Image.fromarray(img.astype(np.uint8), "RGBA").save(os.path.join(OUT, "moon.png"))


# ---------------------------------------------------------------- the mountains round the valley
# One picture for the whole ring of mountains of build_scene.py (build_mountains), whose shape mountain_ring.py
# gives by bearing round the middle of the valley: U runs once round the ring from due south, V up the climb as
# the placement frame's eye (the old hero camera) sees it, from the forest's edge (0) to the crest
# (mountain_ring.CREST_V), and above the crest lies the far side. Its shapes keep the sizes they had in the old
# picture painted for the hero shot alone: places across in widths of that shot, heights in its heights
# (mountain_ring.DEG_PER_PICTURE_WIDTH and _HEIGHT), so the high mountains north of the valley look as they did.
MOUNTAIN_W = 8192
MOUNTAIN_EYE_LEVEL = 0.30       # where eye level lies in the hero picture


def mountain():
    """The mountains at dusk all round the valley. A dark fringe of trees runs along the crest. Below it the
    slope is snow between trees: open under the crest and down chutes that follow the fall line, most of all
    under the bright summit north of the valley, and closing up towards a ragged tree line, below which the
    forest is dark. Seen from the village the trees break the snow into short dashes down the slope. The low
    hills under the afterglow carry no snow. The last light comes from the north-west and the scene's own light
    is too even to show it, so it is painted in (mountain_ring.LIGHT). Haze veils the distant range in the
    south. The colours are those of daylight: white snow, blue-grey snow in shade, nearly black forest; the
    material's tint turns them to dusk. The picture repeats across, so the ring has no seam."""
    import mountain_ring as ring
    w, h = MOUNTAIN_W, 1024
    n = int(h * ring.CREST_V)                                   # rows of the climb, crest first
    theta = -180.0 + 360.0 * (np.arange(w) + 0.5) / w
    el_c, el_f, light_col, fringe_col, lean_col, veil_col = np.array([ring.picture_column(t) for t in theta]).T
    span = 360.0 / ring.DEG_PER_PICTURE_WIDTH                   # the ring's length in widths of the hero picture
    fx = (theta / ring.DEG_PER_PICTURE_WIDTH)[None, :]          # place round the ring in those widths
    sky = MOUNTAIN_EYE_LEVEL - (el_c / ring.DEG_PER_PICTURE_HEIGHT)[None, :]     # where the crest would show
    depth = ((el_c - el_f) / ring.DEG_PER_PICTURE_HEIGHT)[None, :]               # crest to forest's edge
    d = (np.arange(n) + 0.5)[:, None] / n * depth               # depth below the crest, picture heights
    cols = np.arange(w)[None, :]
    wide = 2.4 / span               # the old picture spanned 2.4 widths in 4096 columns: its shapes keep their size

    def field(beta, seed, lo, hi, aniso):
        """Noise laid out in picture units, so that a shape keeps its size in the hero shot wherever it lies:
        its 1024 rows span a depth of 0.25 picture heights, its columns run round the ring."""
        f = fbm(1024, w, beta, seed, lo=lo, hi=hi, aniso=(aniso[0], aniso[1] * wide))
        f = (f - f.mean()) / f.std()
        return f[(d * 4096).astype(int) % 1024, cols]

    wander = field(2.5, 312, 4, 40, (1.0, 0.1))                 # chutes bend a little on their way down
    patch = field(2.0, 313, 6, 80, (1.0, 0.15))                 # the outline of the open snow
    jag = field(0.5, 315, 30, 400, (0.02, 0.03))[0:1]           # the ragged foot of the fringe, along the crest
    rag = field(1.0, 316, 10, 200, (1.0, 0.05))                 # the ragged edges of the chutes
    mottle = field(1.5, 317, 8, 160, (1.0, 0.1))                # snow caught in the forest
    snowy = field(2.5, 318, 1, 12, (1.0, 0.1))[0:1]             # stretches of the crest where the chutes run together
    stripe = field(1.0, 319, 6, 120, (1.0, 0.02))               # stripes of denser trees down the slope
    dash = field(1.0, 320, 6, 24, (1.0, 0.025))                 # the trees as the village sees them: dark strokes

    # how deep the snow reaches below the crest: further on the high summit and the lit faces, nothing on the
    # low hills
    light = np.interp(fx + 0.004 * patch.clip(-2, 2), fx[0], light_col, period=span)
    reach = (0.15 * np.clip(0.205 - sky, 0, None) + 0.04) * smooth(sky, 0.194, 0.178) * (0.6 + 0.6 * light)
    fringe = fringe_col[None, :] * (1 + 0.3 * jag.clip(-2, 2))
    under = d - fringe                                          # depth below the foot of the fringe
    tl = np.clip(under / np.maximum(reach, 1e-4), -1, 2)        # 0 at the fringe, 1 at the tree line

    # the chutes: about one every 0.0055 of the hero picture's width, each with its own width, length and
    # brightness, wider where the crest is snowy and on the lit faces, where they run together; on the long
    # left flank of the bright summit they lean a little with the fall line
    rng = np.random.default_rng(311)
    m = int(round(span / 0.0055))
    gap = span / m
    cx = -span / 2 + (np.arange(m) + 0.5) * gap + rng.uniform(-0.45, 0.45, m) * gap
    half = rng.uniform(0.0010, 0.0026, m) * (rng.random(m) > 0.2)    # half width at the top; a fifth are missing
    length = rng.uniform(0.25, 1.15, m)                          # as a share of the snow's reach there
    start = rng.uniform(0.0, 0.004, m)                           # how far below the fringe it begins
    shine = rng.uniform(0.0, 1.0, m)
    xs = fx + lean_col[None, :] * d + 0.0007 * wander
    xs = (xs + span / 2) % span - span / 2                       # round the ring
    ring_cx = np.concatenate([cx[-1:] - span, cx, cx[:1] + span])    # the chutes, with one more at each end
    k = np.clip(np.searchsorted(ring_cx, xs), 1, m + 1)
    k = np.where(np.abs(xs - ring_cx[k - 1]) < np.abs(xs - ring_cx[k]), k - 1, k)
    off = xs - ring_cx[k]
    k = (k - 1) % m
    t = (under - start[k]) / np.maximum(length[k] * reach, 1e-4)  # 0 at the head of its chute, 1 at its foot
    width = half[k] * (0.4 + 0.5 * smooth(snowy, -1.0, 1.0) + 0.6 * smooth(light, 0.5, 1.0))
    width = width * (1 + 0.3 * rag.clip(-2, 2))
    chute = (1 - smooth(np.abs(off) / np.maximum(width, 1e-6), 0.3, 1.0)) * smooth(t, -0.08, 0.0)
    chute = chute * (1 - smooth(t, 0.5, 1.0))

    # how much of the ground between the trees lies open: most under the crest and down the chutes, less on
    # the ribs between them, none past the tree line. Trees stand wherever the strokes run below the level
    # that leaves that share of the ground open.
    gone = 1 - smooth(tl + 0.25 * patch.clip(-2, 2), 0.95, 1.2)
    share = (0.12 + 0.4 * smooth(light, 0.5, 1.0)) * (1 - smooth(tl, 0.0, 1.0))
    share = share + 0.45 * chute * (1 + 0.5 * smooth(light, 0.7, 1.0))
    share = share - 0.35 * smooth(stripe, 0.3, 1.5) + 0.1 * patch.clip(-2, 2)
    share = np.clip(share * gone, 0, 1) * smooth(under, 0.0, 0.0012) * (reach > 0)
    level = ndtri(np.clip(1 - share, 0.005, 0.995))
    snow = smooth(dash, level - 0.4, level + 0.4) * smooth(share, 0.0, 0.05)
    bright = light * (0.55 + 0.45 * shine[k]) * (1 - 0.4 * smooth(tl, 0.0, 1.0)) * (0.8 + 0.2 * chute)

    shade_snow, sun_snow = to_linear(np.array(srgb("79979a"), float)), to_linear(np.array(srgb("f4f4f7"), float))
    dark, dusted = to_linear(np.array(srgb("1c272b"), float)), to_linear(np.array(srgb("3d5357"), float))
    dusting = (0.6 * smooth(mottle, 0.3, 2.2) + 0.4 * smooth(stripe, 0.8, 2.2)) * smooth(under, -0.002, 0.002)
    forest = lerp(dark, dusted, dusting)                         # the fringe on the crest is the darkest
    snow_col = lerp(shade_snow, sun_snow, np.clip(bright, 0, 1))
    slope = lerp(forest, snow_col, snow)
    # the haze between the valley and the distant range: its forest greyer, its snow a little dimmer
    veil = to_linear(np.array(srgb("6d7f88"), float))
    slope = lerp(slope, veil, np.broadcast_to(veil_col[None, :], snow.shape))
    slope = gaussian_filter(slope, (1.5, 0.5, 0), mode=("reflect", "wrap", "reflect"))   # a little soft, as far off

    # the same shapes as relief: faces turned to the light rise to the right, the chutes are grooves and the
    # trees stand up from the snow
    face = light - light.mean(axis=1, keepdims=True)
    big = np.cumsum(face, axis=1) * 0.036
    big = big - big[:, -1:] * (np.arange(w)[None, :] + 1) / w                  # no step where the ring closes
    hgt = big - 0.04 * chute + 0.02 * (1 - snow)
    # the far side, above the crest row: the same slope seen from behind, squeezed into the rows that are left
    rows = np.concatenate([np.linspace(n - 1, 0, h - n).round().astype(int), np.arange(n)])
    save_rgb("mountain_albedo.png", to_srgb(slope[rows]))
    # tipped as much per pixel as the old picture's normals were (normal_from_height scales with the width)
    hgt = hgt[rows]
    gx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5 * 16.0
    gy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5 * 4.0
    ln = np.sqrt(gx * gx + gy * gy + 1.0)
    nrm = np.stack([-gx / ln, gy / ln, 1.0 / ln], -1)
    save_rgb("mountain_normal.png", (nrm * 0.5 + 0.5) * 255)


def snowbranch():
    """Snow clumps that sit on top of the spruce branch cards (same layout as spruce_branch.png)."""
    br = np.array(Image.open(os.path.join(OUT, "spruce_branch.png")))
    a = br[..., 3] / 255.0
    a = np.array(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(4))) / 255.0
    n = fbm(1024, 512, 2.0, 141, lo=6)
    n2 = fbm(1024, 512, 2.2, 143, lo=40)
    m = smooth(a * (0.3 + 0.8 * n + 0.3 * n2), 0.72, 0.9)
    out = np.zeros((1024, 512, 4))
    col = lerp(srgb("b9c6dc"), srgb("f2f5fb"), n)
    out[..., :3] = col
    out[..., 3] = m * 255
    Image.fromarray(out.astype(np.uint8), "RGBA").save(os.path.join(OUT, "spruce_snow.png"))


def frostbranch():
    """The spruce bough under hoar frost (same layout as spruce_branch.png), for the two spruces at the left edge
    of the hero shot. The camera looks up at their boughs from close by, and the reference shows them grey-blue
    with rime, not dark green. The needles keep their shapes and the gaps between them; the rime lies in patches
    and grains over them, so the inner needles and the twigs still show dark through it."""
    br = np.array(Image.open(os.path.join(OUT, "spruce_branch.png"))).astype(float)
    lit = br[..., 1] / 255.0                    # the needles' own light and dark: the lighter ones catch more rime
    n = fbm(1024, 512, 2.0, 151, lo=16)
    n2 = fbm(1024, 512, 1.6, 153, lo=60)
    m = smooth(0.55 * n + 0.45 * n2 + 0.8 * (lit - 0.2), 0.4, 0.62)
    out = np.zeros((1024, 512, 4))
    out[..., :3] = lerp(srgb("1b2629"), srgb("aab7c9"), m)
    out[..., 3] = br[..., 3]
    Image.fromarray(out.astype(np.uint8), "RGBA").save(os.path.join(OUT, "spruce_frost.png"))


# ---------------------------------------------------------------- trodden snow (build_scene.build_paths)
TROD_M = S / 3.0          # pixels per metre: a tile of the trodden snow is 3 m square, as the terrain's snow tile is
# a boot print, as build_scene draws the prints by the ford (print_shape there): half its length and half its
# width in metres, the height of the soft rim of snow it pushes up, and how deep prints trodden into each other
# sink at most
TROD_PRINT = (0.16, 0.075)
TROD_LIP = 0.012
TROD_DEEPEST = 0.09
TROD_TINT = (0.55, 0.64, 0.82)     # the colour packed snow multiplies the snow's own by, where it is packed hardest


def boot_print(hgt, packed, cx, cy, turn, depth, age, size=1.0):
    """Presses one boot print into hgt (heights in metres, summed; see trodden_in) and packed (how hard the snow
    is packed, 0..1), centred at (cx, cy) in pixels, its toe towards the angle turn (radians, 0 = down the rows,
    along v). As by the ford, the print is a smooth bowl, steepest halfway down its walls, inside a low soft rim
    of the snow it pushed aside, which fades out by 1.8 times its size, and its floor is packed most in its
    middle; a boot is a little broader at the toe than at the heel. An old print (age up to 1) is shallower and
    wider, its rim lower and its floor half filled again with loose snow. Wraps round the edges of the tile."""
    n = hgt.shape[0]
    grow = size * (1.0 + 0.25 * age)
    hl, hw = TROD_PRINT[0] * grow * TROD_M, TROD_PRINT[1] * grow * TROD_M
    reach = int(hl * 1.9) + 2
    yy, xx = np.mgrid[-reach:reach + 1, -reach:reach + 1].astype(float)
    yy -= cy - math.floor(cy)
    xx -= cx - math.floor(cx)
    a = yy * math.cos(turn) + xx * math.sin(turn)            # along the foot, toe positive
    b = -yy * math.sin(turn) + xx * math.cos(turn)
    taper = 1.0 + 0.14 * np.clip(a / hl, -1.0, 1.0)
    r = (a / hl) ** 2 + (b / (hw * taper)) ** 2
    inside = np.minimum(r, 1.0)
    q = np.minimum(((np.sqrt(r) - 1.2) / 0.6) ** 2, 1.0)
    h = TROD_LIP * (1.0 - 0.5 * age) * (1.0 - q) ** 2 - depth * (1.0 - 0.4 * age) * (1.0 - inside) ** 2
    floor = np.where(r < 1.0, (1.0 - 0.5 * age) * 0.9 * smooth(r, 1.0, 0.25), 0.0)
    rows = (np.arange(-reach, reach + 1) + int(math.floor(cy))) % n
    cols = (np.arange(-reach, reach + 1) + int(math.floor(cx))) % n
    patch = np.ix_(rows, cols)
    hgt[patch] += h
    packed[patch] = np.maximum(packed[patch], floor)


def trodden_in(h):
    """Where prints are trodden into each other they sink no deeper than about TROD_DEEPEST (as by the ford)."""
    d = np.maximum(-h, 0.0)
    return h + d - d / (1.0 + (d / TROD_DEEPEST) ** 4) ** 0.25


def walk(hgt, packed, rng, x, y, way, steps, age):
    """One walker's prints: steps prints from (x, y) in pixels towards the angle way, each foot a little to its
    side of the line, the stride and the turn of the feet a little uneven."""
    stride = rng.uniform(0.68, 0.8) * TROD_M
    depth = rng.uniform(0.05, 0.075)
    for i in range(steps):
        foot = 1 if i % 2 else -1
        px = x + i * stride * math.sin(way) + foot * 0.1 * TROD_M * math.cos(way) + rng.normal(0, 3)
        py = y + i * stride * math.cos(way) - foot * 0.1 * TROD_M * math.sin(way) + rng.normal(0, 3)
        boot_print(hgt, packed, px % S, py % S, way + foot * math.radians(7) + rng.normal(0, 0.07),
                   depth * rng.uniform(0.85, 1.1), age, rng.uniform(0.92, 1.08))


def trod_base(seed):
    """What the trodden textures start from: the terrain's snow picture (so that their edges meet the snow round
    them) and its normals, and the same snow with its glints softened, as packed snow has none."""
    snow = astra_picture("astra_snow_albedo.png")
    nrm = astra_picture("astra_snow_normal.png") / 127.5 - 1.0
    soft = gaussian_filter(snow, (3.0, 3.0, 0), mode="wrap")
    return snow, nrm, soft


def trod_finish(name, col, hgt, packed, weight, nrm, lift=1.6):
    """Darkens and blues the snow where it is packed (packed, 0..1) and writes the pictures: the albedo, and
    normals from hgt (metres; lift steepens them, as the dusk light is flat) blended into the snow's own normals by
    weight (0 where the snow is fresh)."""
    tint = (np.array(TROD_TINT) - 1.0) * np.clip(packed, 0, 1)[..., None] + 1.0
    mine = normal_from_height(gaussian_filter(hgt, 1.0, mode="wrap"), 256.0 / S * TROD_M * lift)
    mine = mine.astype(float) / 127.5 - 1.0
    n = nrm * (1.0 - weight[..., None]) + mine * weight[..., None]
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    save_rgb(name + "_albedo.png", col * tint)
    save_rgb(name + "_normal.png", (n * 0.5 + 0.5) * 255)


def trodsnow():
    """The trodden snow of a lane, across the tile (u) from one edge of the lane to the other and along it (v) for
    3 m. Down its middle the snow is packed smooth, darker and bluer than fresh snow, with the boot prints of the
    people who walk it, the two runners of a sledge and a few specks of frozen earth; along each edge it is
    churned into soft lumps, and at the very edges it is the fresh snow of the terrain round it."""
    rng = np.random.default_rng(171)
    snow, nrm, soft = trod_base(172)
    yy, xx = np.mgrid[0:S, 0:S] / S
    # the trodden middle wanders from side to side along the lane and widens and narrows (once round the tile)
    ph = rng.uniform(0, 2 * np.pi, 4)
    shift = 0.012 * np.sin(2 * np.pi * yy + ph[0]) + 0.006 * np.sin(4 * np.pi * yy + ph[1])
    swell = 0.03 * np.sin(2 * np.pi * yy + ph[2]) + 0.02 * np.sin(6 * np.pi * yy + ph[3])
    d = np.abs(xx - 0.5 - shift) * 2 + swell
    middle = 1.0 - smooth(d, 0.42, 0.62)
    churn = smooth(d, 0.45, 0.62) * (1.0 - smooth(d, 0.8, 0.94))
    fresh = smooth(d, 0.8, 0.94)
    # soft lumps of kicked-up snow along the edges, some bigger than others, and the slight unevenness of the
    # packed middle (all of it smooth: a mask cut from finer noise would draw a fringe of grit along its edge)
    lumps = gaussian_filter(1.0 - smooth(cells(S, S, 220, 174), 0.0, 0.45), 6.0, mode="wrap")
    lumps = lumps * (0.55 + 0.45 * fbm(S, S, 3.0, 175, lo=2))
    hgt = 0.004 * fbm(S, S, 2.6, 176, lo=6) * middle + 0.03 * lumps * churn
    packed = (0.62 + 0.16 * fbm(S, S, 2.2, 179, lo=3)) * middle + 0.15 * churn * (1.0 - lumps)
    # the runners of sledges, a hand's breadth wide and a little over a metre apart, wandering a little
    v = np.arange(S) / S
    for k, side in enumerate((-1, 1)):
        x0 = 0.5 + side * 0.18 + 0.006 * np.sin(2 * np.pi * v + k) + 0.003 * np.sin(6 * np.pi * v + 2 * k)
        dist = np.abs(xx - x0[:, None]) * S / TROD_M          # metres from the runner's line
        groove = np.exp(-(dist / 0.04) ** 2)
        hgt += (-0.007 * groove + 0.0025 * np.exp(-((dist - 0.065) / 0.025) ** 2)) * middle
        packed = np.maximum(packed, (0.7 + 0.25 * groove) * middle)
    # the people who walk it: tracks of prints along the lane, the older ones shallower and half filled
    prints = np.zeros((S, S))
    floor = np.zeros((S, S))
    for t in range(9):
        x = rng.uniform(0.26, 0.74) * S
        way = 0.0 if rng.random() < 0.5 else math.pi
        steps = int(round(S / (0.74 * TROD_M)))
        walk(prints, floor, rng, x, rng.uniform(0, S), way, steps, rng.uniform(0.0, 1.0))
    hgt += trodden_in(prints) * (1.0 - fresh)
    packed = np.maximum(packed, floor * (1.0 - fresh))
    # specks of frozen earth brought up by boots, in the packed middle
    specks = smooth(fbm(S, S, 1.2, 177, lo=60), 0.84, 0.92) * smooth(fbm(S, S, 2.0, 178, lo=6), 0.6, 0.72) * middle
    col = lerp(snow, soft, 0.75 * middle + 0.4 * churn)
    col = col * (1.0 + 0.04 * lumps[..., None] * churn[..., None])
    col = lerp(col, np.array(srgb("5a4a3c")), specks * 0.6)
    trod_finish("trodsnow", col, hgt, packed * (1.0 - fresh), 1.0 - fresh, nrm)


def trodpatch():
    """The trodden snow of the green, the hall's forecourt and the landing, where people walk every way: packed and
    mottled, churned in soft lumps in places, with boot prints going every which way and frozen earth in it."""
    rng = np.random.default_rng(181)
    snow, nrm, soft = trod_base(182)
    lumpy = gaussian_filter(smooth(fbm(S, S, 3.0, 183, lo=2), 0.55, 0.75), 6.0, mode="wrap")
    lumps = gaussian_filter(1.0 - smooth(cells(S, S, 220, 184), 0.0, 0.45), 6.0, mode="wrap")
    hgt = 0.004 * fbm(S, S, 2.6, 185, lo=6) + 0.03 * lumps * lumpy
    packed = (0.62 + 0.16 * fbm(S, S, 2.2, 188, lo=3)) * (1.0 - 0.55 * lumpy)
    prints = np.zeros((S, S))
    floor = np.zeros((S, S))
    for t in range(13):
        x, y = rng.uniform(0, S, 2)
        walk(prints, floor, rng, x, y, rng.uniform(0, 2 * math.pi), int(rng.integers(3, 7)), rng.uniform(0.25, 1.0))
    hgt += trodden_in(prints)
    packed = np.maximum(packed, floor)
    specks = smooth(fbm(S, S, 1.2, 186, lo=60), 0.82, 0.9) * smooth(fbm(S, S, 2.0, 187, lo=6), 0.55, 0.68)
    col = lerp(snow, soft, 0.75 - 0.35 * lumpy)
    col = lerp(col, np.array(srgb("5a4a3c")), specks * 0.65)
    trod_finish("trodpatch", col, hgt, packed, np.full((S, S), 0.9), nrm)


# ---------------------------------------------------------------- the zone's features: the smithy, stalls, braziers
def cells2(h, w, count, seed=0):
    """Periodic Worley distances to the nearest and the second nearest of count points (F1, F2), in tile widths.
    F2 - F1 is 0 on the line between two cells and largest in a cell's middle."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, (count, 2))
    yy, xx = np.mgrid[0:h, 0:w]
    yy = yy / h
    xx = xx / w
    d1 = np.full((h, w), 9.0)
    d2 = np.full((h, w), 9.0)
    for py, px in pts:
        dy = np.abs(yy - py)
        dy = np.minimum(dy, 1 - dy)
        dx = np.abs(xx - px)
        dx = np.minimum(dx, 1 - dx)
        d = np.sqrt(dx * dx + dy * dy)
        d2 = np.minimum(d2, np.maximum(d1, d))
        d1 = np.minimum(d1, d)
    return d1, d2


def iron():
    """Forged iron: dark grey, hammered all over into shallow dishes whose rims are rubbed brighter, blue-black scale
    from the fire in patches, pits, and rust where the wet lies: in blotches, in the hollows and in streaks running
    down the picture (v), the way it runs down a basket's straps or a door's hinges."""
    d1, d2 = cells2(S, S, 380, 201)
    dish = smooth((d2 - d1) * math.sqrt(380), 0.0, 0.5)     # 0 on the ridge between two blows, 1 in a dish's middle
    grain = fbm(S, S, 1.6, 202, lo=40)
    broad = fbm(S, S, 2.4, 203, lo=2)
    blotch = smooth(fbm(S, S, 2.2, 204, lo=3) * 0.7 + fbm(S, S, 1.4, 205, lo=24) * 0.3, 0.58, 0.74)
    streak = smooth(fbm(S, S, 1.8, 206, lo=3, aniso=(0.12, 1.0)), 0.64, 0.8)
    scale = smooth(fbm(S, S, 2.0, 207, lo=6), 0.45, 0.65)
    pits = smooth(fbm(S, S, 0.6, 208, lo=160), 0.86, 0.93)
    rust = np.clip(blotch + streak * 0.45 + (1.0 - dish) * blotch * 0.3, 0, 1)
    c = lerp(srgb("242427"), srgb("4c4946"), smooth(broad * 0.6 + grain * 0.4, 0.2, 0.9))
    c = lerp(c, srgb("1a1d26"), scale * 0.6)
    c = c * (1.06 - 0.14 * dish[..., None])                  # the rims a little brighter than the dishes' floors
    c = lerp(c, srgb("5a2e17"), rust * 0.75)
    c = lerp(c, srgb("7b4421"), rust * smooth(grain, 0.5, 0.9) * 0.45)
    c = lerp(c, srgb("101011"), pits * 0.8)
    h = -0.3 * dish + grain * 0.12 - pits * 0.25 + rust * 0.12
    save_rgb("iron_albedo.png", c)
    save_rgb("iron_normal.png", normal_from_height(gaussian_filter(h, 1.5, mode="wrap"), 2.5))


def coals():
    """Charcoal: black lumps with dull, glassy facets and cracks (charcoal_*), and the same lumps burning in the forge
    and the braziers (embers_albedo): the gaps between them and the cracks across them glow, yellow-white where the
    fire is hottest and dull red where it dies down, and the lumps themselves glow a deep red in the hottest places.
    The embers' material glows with its own picture, so whatever is not glowing in it stays black."""
    d1, d2 = cells2(S, S, 150, 211)
    edge = (d2 - d1) * math.sqrt(150)               # 0 between two lumps, about 0.5 in a lump's middle
    lump = smooth(edge, 0.0, 0.32)
    crack = smooth(fbm(S, S, 1.4, 213, lo=30), 0.8, 0.86) * smooth(edge, 0.08, 0.2)
    facet = fbm(S, S, 1.6, 214, lo=20)
    h = lump ** 0.7 * 0.8 + facet * 0.15 - crack * 0.25
    shade = fbm(S, S, 2.0, 215, lo=4)
    c = lerp(srgb("0a0a0b"), srgb("2a292b"), smooth(shade, 0.3, 0.9) * lump)
    c = lerp(c, srgb("48484b"), smooth(fbm(S, S, 1.2, 216, lo=40), 0.8, 0.9) * lump * 0.6)   # glassy glints
    c = lerp(c, srgb("050505"), crack * 0.8)
    save_rgb("charcoal_albedo.png", c)
    save_rgb("charcoal_normal.png", normal_from_height(h, 5.0))
    heat = smooth(fbm(S, S, 2.4, 217, lo=2), 0.25, 0.85)
    glow = np.clip((1.0 - smooth(edge, 0.0, 0.13)) * (0.35 + 0.65 * heat) + crack * (0.5 + heat), 0, 1)
    hot = lerp(srgb("5c0e03"), srgb("ff6a12"), heat)
    hot = lerp(hot, srgb("ffd07a"), smooth(heat, 0.7, 1.0) * smooth(glow, 0.6, 1.0))
    e = c * 0.6 * (1.0 - glow[..., None]) + hot * glow[..., None]
    e = lerp(e, srgb("4a0c02"), lump * smooth(heat, 0.55, 0.95) * (1.0 - glow) * 0.8)
    save_rgb("embers_albedo.png", e)


def hide():
    """Hides stretched over the poles of a market stall's roof: tanned, uneven brown, darker where it is oily, with
    wrinkles drawn out along the hide (u), a few pale scars, and across the tile (at v = 0.5) the seam where two
    hides are sewn together with thong, the upper one lapping over the lower."""
    yy, xx = np.mgrid[0:S, 0:S] / S
    broad = fbm(S, S, 2.6, 221, lo=2)
    mottle = fbm(S, S, 1.8, 222, lo=10)
    wrinkle = fbm(S, S, 1.6, 223, lo=6, aniso=(1.0, 0.15))
    fine = fbm(S, S, 1.0, 224, lo=80)
    scars = smooth(fbm(S, S, 1.2, 225, lo=24, aniso=(1.0, 0.3)), 0.86, 0.9)
    oil = smooth(fbm(S, S, 2.4, 226, lo=3), 0.55, 0.8)
    off = yy - 0.5 - 0.012 * np.sin(xx * 2 * np.pi * 2) - 0.006 * np.sin(xx * 2 * np.pi * 5 + 1.0)
    seam = np.abs(off)
    stitch = (np.abs((xx * 48) % 1.0 - 0.5) < 0.16) & (seam < 0.016)
    lap = smooth(off, 0.0, 0.004) * smooth(-off + 0.02, 0.0, 0.004)     # the upper hide's edge, a little proud
    c = lerp(srgb("4a3424"), srgb("a3845f"), smooth(broad * 0.5 + mottle * 0.5, 0.2, 0.9))
    c = lerp(c, srgb("2c1f15"), smooth(wrinkle, 0.58, 0.8) * 0.7)
    c = lerp(c, srgb("bfa27c"), smooth(wrinkle, 0.0, 0.25) * 0.25)
    c = lerp(c, srgb("2e2118"), oil * 0.45)
    c = lerp(c, srgb("b29a7d"), scars * 0.45)
    c = c * (0.92 + 0.12 * fine[..., None])
    c = lerp(c, srgb("1c140d"), smooth(-seam + 0.006, 0.0, 0.006) * 0.8)
    c = np.where(stitch[..., None], np.asarray(srgb("2a1d12"), float), c)
    h = broad * 0.3 + wrinkle * 0.6 + fine * 0.05 + lap * 0.25 - stitch * 0.1 + scars * 0.05
    save_rgb("hide_albedo.png", c)
    save_rgb("hide_normal.png", normal_from_height(gaussian_filter(h, 0.8, mode="wrap"), 9.0))


def wicker():
    """Willow wicker: rows of round weavers along u, each passing in front of one upright stake and behind the
    next, row by row the other way round (16 stakes and 24 rows across the tile). A weaver swells towards the eye
    where it crosses in front of a stake and sinks into shadow where it goes behind one, where the stake shows in
    the gap between the rows. Each row has its own shade of straw-brown, and the rods' grain runs along them."""
    yy, xx = np.mgrid[0:S, 0:S] / S
    rows, stakes = 24, 16
    v = yy * rows
    row = np.floor(v).astype(int)
    fv = v % 1.0
    phase = np.cos(np.pi * (xx * stakes + row % 2))         # +1 in front of a stake, -1 behind one
    front = 0.5 + 0.5 * phase
    width = 0.72 + 0.28 * front                              # the rod looks thicker where it comes forward
    prof = np.sqrt(np.clip(1 - ((2 * fv - 1) / width) ** 2, 0, 1))
    su = (xx * stakes) % 1.0                                 # a stake's middle at su = 0 and 1 (where phase is +-1)
    stake = np.sqrt(np.clip(1 - (np.minimum(su, 1 - su) / 0.22) ** 2, 0, 1)) * (1 - smooth(prof, 0.0, 0.2))
    grain = fbm(S, S, 1.6, 232, lo=20, aniso=(1.0, 0.08))
    tone = np.random.default_rng(231).uniform(0.78, 1.15, rows)[row % rows]
    c = lerp(srgb("4a3a26"), srgb("a88f63"), smooth(grain, 0.2, 0.9)) * tone[..., None]
    c = c * (0.35 + 0.65 * (prof * (0.55 + 0.45 * front)))[..., None]
    c = lerp(c, srgb("120d08"), (1 - smooth(prof, 0.0, 0.35)) * 0.9)
    c = lerp(c, srgb("5e4a31"), stake * 0.8)
    h = prof * (0.35 + 0.65 * front) + stake * 0.4 + grain * 0.05
    save_rgb("wicker_albedo.png", c)
    save_rgb("wicker_normal.png", normal_from_height(gaussian_filter(h, 0.7, mode="wrap"), 6.0))


def rope():
    """Hemp rope of three strands laid in a twist: u runs once round the rope, v along it, and the strands run
    slantwise across the picture, each spun of fibres that slant the other way, dark where one strand meets the
    next."""
    yy, xx = np.mgrid[0:S, 0:S] / S
    s = (xx * 3 + yy * 6) % 1.0
    prof = np.sqrt(np.clip(1 - (2 * s - 1) ** 2, 0, 1))
    spun = 0.5 + 0.5 * np.sin(2 * np.pi * (xx * 3 * 9 - yy * 6 * 4))      # the fibres' twist inside a strand
    fib = fbm(S, S, 1.2, 241, lo=40)
    c = lerp(srgb("5e4b30"), srgb("b8a276"), smooth(fib * 0.4 + spun * 0.3 + prof * 0.4, 0.25, 0.95))
    c = c * (0.35 + 0.65 * prof[..., None])
    h = prof * 0.8 + spun * 0.12 * prof + fib * 0.1
    save_rgb("rope_albedo.png", c)
    save_rgb("rope_normal.png", normal_from_height(h, 5.0))


def smithyfloor():
    """The smithy's floor: earth trodden hard and black with soot, charcoal grit and flakes of scale ground into
    it, grey ash where the forge is raked out, and a few stones showing."""
    broad = fbm(S, S, 2.6, 251, lo=2)
    mid = fbm(S, S, 2.0, 252, lo=10)
    grit = smooth(fbm(S, S, 0.8, 253, lo=150), 0.7, 0.8)
    ash = smooth(fbm(S, S, 2.4, 254, lo=3), 0.62, 0.78)
    d1, d2 = cells2(S, S, 120, 255)
    stones = smooth((d2 - d1) * math.sqrt(120), 0.05, 0.25) * smooth(fbm(S, S, 2.0, 256, lo=4), 0.6, 0.7)
    c = lerp(srgb("17120e"), srgb("3a2e25"), smooth(broad * 0.6 + mid * 0.4, 0.2, 0.85))
    c = lerp(c, srgb("080707"), grit * 0.8)
    c = lerp(c, srgb("57534e"), ash * 0.55)
    c = lerp(c, srgb("4a4642"), stones * 0.8)
    h = broad * 0.25 + mid * 0.25 + stones * 0.45 - grit * 0.05
    save_rgb("smithyfloor_albedo.png", c)
    save_rgb("smithyfloor_normal.png", normal_from_height(h, 4.0))


FEATURE_TEXTURES = (iron, coals, hide, wicker, rope, smithyfloor)


if __name__ == "__main__":
    for fn in (snow, logwall, roofslope, bark, endgrain, planks, stone, wool, cloak, fur, ice, ice_clear, foam, water, needles,
               snowbranch, frostbranch, runes, runestone, fordstone, stonefrost, bridgelog, reflection, window, sky, moon,
               mountain, trodsnow, trodpatch) + FEATURE_TEXTURES:
        fn()
        print("made", fn.__name__)
    # textures painted by the Astra image model (see astra/README.md) override or add to the code-painted set
    import shutil
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "astra")
    for f in sorted(os.listdir(here)) if os.path.isdir(here) else []:
        if f.endswith(".png") and not f.startswith("src_"):
            shutil.copy(os.path.join(here, f), os.path.join(OUT, f))
            print("copied", f)
    # tile sheets: several versions of each tile that fit next to each other (see tileset.py)
    import tileset
    if not tileset.build(OUT):
        sys.exit("a tile sheet failed its check: see the line marked CHECK above")
