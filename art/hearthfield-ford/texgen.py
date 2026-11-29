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
from scipy.ndimage import gaussian_filter, label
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
    """The body of a fin of splash ice: milky ice, pale as the dusk leaves it, with white veins of trapped air
    running up it. The picture is nearly grey: the scene's blue light and the camera's grade give it its
    colour, and the material lets it glow a little, as ice does with the sky behind it."""
    veins = fbm(S, S, 1.5, 96, lo=5, hi=220, aniso=(4.0, 1.0))
    fine = fbm(S, S, 1.0, 98, lo=24, aniso=(3.0, 1.0))
    milk = fbm(S, S, 2.4, 97, lo=2)
    v = smooth(0.7 * veins + 0.3 * fine, 0.55, 0.7)
    c = lerp(srgb("94a9b0"), srgb("d0dcdd"), smooth(milk, 0.3, 0.8))
    c = lerp(c, srgb("f4f7f6"), v * 0.8)
    save_rgb("ice_clear_albedo.png", c)


# ---------------------------------------------------------------- foam on the rapids (alpha)
def foam():
    """The white water of the rapids, seen from above: U runs downstream. Thin streaks of foam trail with
    the current and gather in rafts; the edges of the picture are clear, so the sheet needs no seam."""
    w = h = S
    lines = fbm(h, w, 1.6, 201, lo=4, hi=160, aniso=(1.0, 5.0))          # long along U
    fine = fbm(h, w, 1.2, 202, lo=12, hi=260, aniso=(1.0, 3.0))
    rafts = fbm(h, w, 2.4, 203, lo=2, aniso=(1.0, 2.0))
    streak = smooth(0.62 * lines + 0.38 * fine, 0.52, 0.62)
    a = 0.13 * streak * smooth(rafts, 0.3, 0.6)                # the ripples: faint
    a = np.maximum(a, 0.85 * smooth(0.5 * lines + 0.5 * rafts, 0.63, 0.7))     # the foam itself: sparse and bright
    yy, xx = np.mgrid[0:h, 0:w]
    u, v = xx / (w - 1.0), yy / (h - 1.0)
    a = a * smooth(u, 0.0, 0.14) * smooth(1 - u, 0.0, 0.1) * smooth(v, 0.0, 0.16) * smooth(1 - v, 0.0, 0.16)
    col = lerp(srgb("9fb4cc"), srgb("f2f6fb"), smooth(a, 0.2, 0.9))
    rgba = np.dstack([np.clip(col, 0, 255), np.clip(a, 0, 1) * 255]).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(os.path.join(OUT, "rapids_foam.png"))


# ---------------------------------------------------------------- water ripples
def water():
    a = fbm(S, S, 2.8, 101, lo=3, aniso=(1.0, 0.5))
    b = fbm(S, S, 1.8, 102, lo=20, aniso=(1.0, 0.6))
    save_rgb("water_normal.png", normal_from_height(a * 0.7 + b * 0.3, 2.5))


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
    """The carving mask of the rune stone (white = stone cut away), from the serpent knotwork Astra painted
    (astra/src/knotwork_a.png: white = the serpent, black = the ground). The serpent is drawn by a bold groove
    down each side of its body, two fingers wide, as on a rune stone: a braid of double lines that still reads
    from ten metres away. Nothing else is cut: the stone between the coils stays as it is, and the band has no
    frame. The band on the stone is six times as tall as it is wide: two serpents, the lower one facing the
    other way."""
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "astra", "src", "knotwork_a.png")
    a = np.asarray(Image.open(src).convert("L")).astype(np.float32) / 255
    a[:, :18] = 0.0                                          # the painting's border lines are not carved
    a[:, -18:] = 0.0
    a = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((512, 1536), Image.LANCZOS)).astype(np.float32) / 255
    lab, n = label(a < 0.5)                                  # the dots along the body are small black islands
    sizes = np.bincount(lab.ravel())
    small = np.isin(lab, [i for i in range(1, n + 1) if sizes[i] < 150])
    body = np.where(small, 1.0, a)                           # the serpent without its dots
    edge = gaussian_filter(body, 11.0)
    mask = smooth(1.0 - np.abs(2.0 * edge - 1.0), 0.2, 0.62)
    both = np.vstack([mask, mask[:, ::-1]])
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
    # Detail normal: the band is 0.40 m wide (STONE_BAND in build_scene.py) and the grooves are drawn as if
    # cut 20 mm deep; this is the slope of one step of the mask over a pixel.
    steep = 0.02 / (0.40 / w)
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


def reflection():
    """A lamp's reflection lying on dark water (alpha): a column of light that the ripples break into dashes.
    The top of the picture is the far end, under the lamp, where it is brightest; it trails away towards the
    bottom, the end nearest the eye."""
    w, h = 64, 512
    yy, xx = np.mgrid[0:h, 0:w]
    u = (xx + 0.5) / w - 0.5
    v = (yy + 0.5) / h
    rng = np.random.default_rng(231)
    n = 24                                          # the dashes, one above the other, each with its own width
    lit = rng.random(n) < 0.66
    half = rng.uniform(0.1, 0.34, n)
    shift = rng.uniform(-0.09, 0.09, n)
    k = np.minimum((v * n).astype(int), n - 1)
    row = np.sin(np.pi * (v * n - k)) ** 0.6        # a dash fades at its upper and lower edge
    env = smooth(v, 0.0, 0.08) * smooth(1 - v, 0.0, 0.5)
    a = np.exp(-(((u - shift[k]) / half[k]) ** 2)) * row * lit[k] * env
    rgba = np.dstack([np.full((h, w, 3), 255.0), np.clip(a, 0, 1) * 255]).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(os.path.join(OUT, "lamp_reflection.png"))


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
    undone at the end, so the picture comes out as painted once the camera has applied it."""
    w, h = 4096, 2048
    yy, xx = np.mgrid[0:h, 0:w]
    lat = (0.5 - yy / h) * np.pi
    lon = (xx / w) * 2 * np.pi - np.pi
    el = np.degrees(lat)
    sun_lon = -0.285
    dl = np.angle(np.exp(1j * (lon - sun_lon)))
    low = np.array(srgb("4f4468"), float)
    mid = np.array(srgb("3c385e"), float)
    # the upper sky is dark blue over the afterglow and a little lighter to the right of it
    east = smooth(lon, -0.09, 0.05)[..., None]
    top = lerp(np.array(srgb("222b54"), float), np.array(srgb("3a4070"), float), east)
    zen = np.array(srgb("14183a"), float)
    c = lerp(low, mid, smooth(el, 2.0, 6.5))
    c = lerp(c, top, smooth(el, 6.5, 10.0))
    c = lerp(c, zen, smooth(el, 20.0, 60.0))
    # afterglow: a wide mauve halo, and a narrow orange band lying on the far hills
    halo = np.exp(-(dl / 0.42) ** 2) * np.exp(-np.clip(el - 1.0, 0, None) / 4.0)
    band = np.exp(-(dl / 0.185) ** 2) * np.exp(-((el - 4.7) / np.where(el > 4.7, 0.9, 2.2)) ** 2)
    c = lerp(c, srgb("9a5a70"), np.clip(halo * 0.8, 0, 1))
    # higher up the glow only reaches the sky to the left, over the far forest
    high = np.exp(-((lon + 0.44) / 0.17) ** 2) * np.exp(-np.clip(el - 4.0, 0, None) / 4.0) * smooth(el, 4.0, 6.0)
    c = lerp(c, srgb("93607a"), np.clip(high * 0.7, 0, 1))
    # Long thin clouds lie across the glow. Where they are thin the light comes through, orange low down and
    # rose higher up; where they are thick they are dark bars in front of it.
    thin = fbm(h, w, 2.1, 151, lo=5, aniso=(0.07, 1.0))
    wisp = fbm(h, w, 1.8, 153, lo=14, aniso=(0.05, 1.0))
    bars = smooth(0.7 * thin + 0.3 * wisp, 0.5, 0.62)
    glow = np.clip(band * 1.4, 0, 1) * (1.0 - 0.55 * bars)
    c = lerp(c, srgb("e9824c"), glow)
    c = lerp(c, srgb("fbb878"), np.clip(band * 2.0 - 1.0, 0, 1) * (1.0 - 0.8 * bars))
    # the bars themselves: plum against the glow, lit rose along their lower edge
    under = smooth(np.roll(thin, 3, axis=0) - thin, 0.0, 0.035)          # the cloud's underside
    near = np.clip(halo * 1.8, 0, 1) * smooth(el, 3.2, 4.4) * (1 - smooth(el, 9.0, 11.5))
    c = lerp(c, srgb("5a3f5e"), bars * near * 0.6)
    c = lerp(c, srgb("d98a7a"), bars * under * near * np.clip(1.6 - (el - 4.0) / 3.5, 0, 1) * 0.75)
    # rose streaks higher up on the left, where the last light still reaches
    rose = smooth(0.6 * thin + 0.4 * wisp, 0.44, 0.58) * np.exp(-((lon + 0.34) / 0.11) ** 2) * np.exp(-((el - 7.8) / 1.3) ** 2)
    c = lerp(c, srgb("c98498"), np.clip(rose * 1.15, 0, 1)[..., None] * 0.9)
    # big clouds over the upper sky: dark banks with lilac gaps, lighter on the right
    cl = fbm(h, w, 2.5, 131, lo=3, aniso=(0.28, 1.0))
    cl2 = fbm(h, w, 2.0, 137, lo=10, aniso=(0.2, 1.0))
    cloud = 0.7 * cl + 0.3 * cl2
    cmask = smooth(cloud, 0.42, 0.6) * smooth(el, 7.5, 10.0) * (1 - smooth(el, 40.0, 70.0))
    bright = smooth(lon, -0.1, 0.06) * (1 - smooth(lon, 0.2, 0.45)) * smooth(el, 9.8, 11.2)
    cloudcol = lerp(srgb("2a2c58"), srgb("6a6aa8"), (bright * smooth(cloud, 0.5, 0.72))[..., None])
    cloudcol = lerp(cloudcol, srgb("8a5a78"), np.clip(halo * 2.2, 0, 1) * 0.8)
    c = lerp(c, cloudcol, cmask * 0.9)
    # the clear sky between the banks is a little lighter on the right as well
    c = lerp(c, srgb("585a98"), (bright * (1 - cmask) * smooth(el, 8.0, 11.0) * 0.5)[..., None])
    grade = np.array(WHITE_LEVEL) / (2.0 ** EXPOSURE * SKY_STRENGTH)
    c = to_srgb(to_linear(c) * grade)
    rng = np.random.default_rng(132)
    st = np.zeros((h, w))
    n = 1450                    # few stars: the dusk is still light, and the snowfall is in front of them
    sy = rng.integers(0, int(h * 0.47), n)
    sx = rng.integers(0, w, n)
    st[sy, sx] = rng.uniform(0.3, 1.0, n) ** 3
    st = st * (1 - cmask * 0.8) * smooth(el, 5.5, 10.0) * (1 - np.clip(halo * 2.0 + high * 1.5, 0, 1))
    c = c + st[..., None] * 255
    below = lat < 0
    dark = to_srgb(to_linear(lerp(low, srgb("0b0a12"), smooth(-lat, 0, 0.2))) * grade)
    c[below] = dark[below]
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


# ---------------------------------------------------------------- the mountain behind the village
# One picture for the whole mountain wall of build_scene.py (build_mountains), laid out for the hero camera: U
# runs along the skyline, V up the slope as that camera sees it, from eye level (0) to the crest
# (MOUNTAIN_CREST_V), and above the crest lies the far side. The skyline is build_scene.py's SKYLINE, (place
# across the hero picture, height of the ridge in the picture): keep the two tables and the two crest values
# the same.
MOUNTAIN_SKYLINE = [(-0.7, 0.24), (0.0, 0.232), (0.22, 0.226), (0.30, 0.217), (0.34, 0.206), (0.38, 0.186), (0.44, 0.132),
                    (0.48, 0.107), (0.52, 0.100), (0.56, 0.094), (0.70, 0.07), (0.9, 0.06), (1.7, 0.10)]
MOUNTAIN_CREST_V = 0.875
MOUNTAIN_EYE_LEVEL = 0.30       # where eye level lies in the hero picture
# Two tables by place across the hero picture, read off the reference. How brightly the snow there catches
# the last light: the long left flank, the bright summit, the face beyond it that turns away, and the snow face
# right of the tall spruces. And how far down the dark fringe of trees on the crest reaches (picture heights).
MOUNTAIN_LIGHT = [(0.36, 0.25), (0.40, 0.3), (0.435, 0.4), (0.455, 0.75), (0.465, 0.95), (0.48, 1.0), (0.488, 0.95),
                  (0.50, 0.5), (0.515, 0.4), (0.535, 0.45), (0.545, 0.9), (0.562, 0.85), (0.575, 0.35), (0.62, 0.3)]
MOUNTAIN_FRINGE = [(0.30, 0.010), (0.42, 0.010), (0.45, 0.008), (0.47, 0.005), (0.49, 0.004), (0.505, 0.0035),
                   (0.52, 0.005), (0.545, 0.003), (0.56, 0.004), (0.60, 0.006)]


def table_at(points, x):
    """The value of a table of (place, value) pairs at x, with a soft step from one pair to the next (as
    build_scene.py reads its SKYLINE)."""
    xs, ys = np.array(points).T
    k = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    return ys[k] + (ys[k + 1] - ys[k]) * smooth(x, xs[k], xs[k + 1])


def mountain():
    """The far mountain at dusk, painted for the hero camera. A dark fringe of trees runs along the crest.
    Below it the slope is snow between trees: open under the crest and down chutes that follow the fall line,
    most of all under the bright summit, and closing up towards a ragged tree line, below which the forest is
    dark. Seen from the village the trees break the snow into short dashes down the slope. The low hills on
    the left carry no snow. The last light comes from the left and the scene's own light is too even to show
    it, so it is painted in (MOUNTAIN_LIGHT). The colours are those of daylight: white snow, blue-grey snow in
    shade, nearly black forest; the material's tint turns them to dusk."""
    w, h = 4096, 1024
    n = int(h * MOUNTAIN_CREST_V)                               # rows of the slope the camera sees, crest first
    x0, x1 = MOUNTAIN_SKYLINE[0][0], MOUNTAIN_SKYLINE[-1][0]
    fx = (x0 + (x1 - x0) * (np.arange(w) + 0.5) / w)[None, :]
    sky = table_at(MOUNTAIN_SKYLINE, fx)
    d = (np.arange(n) + 0.5)[:, None] / n * (MOUNTAIN_EYE_LEVEL - sky)     # depth below the crest, picture heights
    cols = np.arange(w)[None, :]

    def field(beta, seed, lo, hi, aniso):
        """Noise laid out in picture units, so that a shape keeps its size in the hero shot wherever it lies:
        its 1024 rows span a depth of 0.25 picture heights, its columns are the picture's."""
        f = fbm(1024, w, beta, seed, lo=lo, hi=hi, aniso=aniso)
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
    light = table_at(MOUNTAIN_LIGHT, fx + 0.004 * patch.clip(-2, 2))
    reach = (0.15 * np.clip(0.205 - sky, 0, None) + 0.04) * smooth(sky, 0.194, 0.178) * (0.6 + 0.6 * light)
    fringe = table_at(MOUNTAIN_FRINGE, fx) * (1 + 0.3 * jag.clip(-2, 2))
    under = d - fringe                                          # depth below the foot of the fringe
    tl = np.clip(under / np.maximum(reach, 1e-4), -1, 2)        # 0 at the fringe, 1 at the tree line

    # the chutes: about one every 0.0055 of the picture's width, each with its own width, length and
    # brightness, wider where the crest is snowy and on the lit faces, where they run together; on the left
    # flank they lean a little with the fall line
    rng = np.random.default_rng(311)
    gap = 0.0055
    cx = np.arange(x0, x1, gap)
    m = len(cx)
    cx = cx + rng.uniform(-0.45, 0.45, m) * gap
    half = rng.uniform(0.0010, 0.0026, m) * (rng.random(m) > 0.2)    # half width at the top; a fifth are missing
    length = rng.uniform(0.25, 1.15, m)                          # as a share of the snow's reach there
    start = rng.uniform(0.0, 0.004, m)                           # how far below the fringe it begins
    shine = rng.uniform(0.0, 1.0, m)
    lean = -0.05 * (1 - smooth(fx, 0.44, 0.48))
    xs = fx + lean * d + 0.0007 * wander
    k = np.clip(np.searchsorted(cx, xs), 1, m - 1)
    k = np.where(np.abs(xs - cx[k - 1]) < np.abs(xs - cx[k]), k - 1, k)
    t = (under - start[k]) / np.maximum(length[k] * reach, 1e-4)  # 0 at the head of its chute, 1 at its foot
    width = half[k] * (0.4 + 0.5 * smooth(snowy, -1.0, 1.0) + 0.6 * smooth(light, 0.5, 1.0))
    width = width * (1 + 0.3 * rag.clip(-2, 2))
    chute = (1 - smooth(np.abs(xs - cx[k]) / np.maximum(width, 1e-6), 0.3, 1.0)) * smooth(t, -0.08, 0.0)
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
    slope = gaussian_filter(lerp(forest, snow_col, snow), (1.5, 0.5, 0))   # a little soft, as the distance makes it

    # the same shapes as relief: faces turned to the light rise to the right, the chutes are grooves and the
    # trees stand up from the snow
    face = light - light.mean(axis=1, keepdims=True)
    big = np.cumsum(face, axis=1) * 0.036
    big = big - big[:, -1:] * (np.arange(w)[None, :] + 1) / w                  # no step where the picture ends
    hgt = big - 0.04 * chute + 0.02 * (1 - snow)
    # the far side, above the crest row: the same slope seen from behind, squeezed into the rows that are left
    rows = np.concatenate([np.linspace(n - 1, 0, h - n).round().astype(int), np.arange(n)])
    save_rgb("mountain_albedo.png", to_srgb(slope[rows]))
    save_rgb("mountain_normal.png", normal_from_height(hgt[rows], 1.0))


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


if __name__ == "__main__":
    for fn in (snow, logwall, roofslope, bark, endgrain, planks, stone, wool, cloak, fur, ice, ice_clear, foam, water, needles,
               snowbranch, runes, runestone, reflection, window, sky, moon, mountain):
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
