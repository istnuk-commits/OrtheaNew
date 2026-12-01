"""The ring of mountains round Hearthfield Ford, by bearing: its shape, shared by build_scene.py, which builds it
(build_mountains, build_far_hills), and texgen.py, which paints its picture (mountain). Plain Python, so that both
can load it: texgen.py runs without Blender.

Everything is laid out by bearing round CENTRE, the middle of the valley, in degrees clockwise from north. To the
north, where the hero shot has always looked, the crest is the skyline that shot shows (SKYLINE, as the
placement frame sees it): high mountains behind the north ridge, and low dark hills under the afterglow. Round the
rest of the ring the ranges are lower, east and west, and a distant range closes the south, beyond Oldroot Edge's
forest, about 1100 m out (the zones that way end 700 m south of CENTRE).

Going out along a bearing, the ring starts at the edge of the terrain's square (SQUARE), runs on from the
valley's outer hills as snow down into a hollow, and from the forest's edge there (forest_edge) climbs to the
crest (crest), then falls away behind it (back). Its picture (texgen.mountain) is laid on the climb: U by bearing,
V by how high the placement frame's eye looks to see a point, from the forest's edge (0) to the crest (CREST_V);
behind the crest V runs on to 1. A distant band of hills (far_hills) stands beyond the ring all round; it shows
only over the low hills under the afterglow."""
import math
import random

CENTRE = (26.0, 18.0)
# the terrain's square: x from, x to, y from, y to (build_scene.py's SKIRT_X and SKIRT_Y run from edge to edge)
SQUARE = (-306.0, 358.0, -314.0, 350.0)
# The placement frame (build_scene.py's PLACE_*): its eye, where the hero camera has always stood, and how it
# looks: turned right of north, pitched down, the lens and the sensor's width (millimetres)
EYE = (0.7, -4.3, 2.7656591024994857)
YAW, PITCH, LENS, SENSOR = 6.0, 9.6, 24.0, 36.0
# The skyline beyond the forest as the hero shot shows it: (place across the picture, height in the picture of
# the ridge). Low dark hills under the afterglow on the left, sinking under the hottest part of the glow, where
# the far hills (FAR_HILLS) show over them, then rising to a snowy shoulder in the middle that runs on behind the
# trees.
SKYLINE = [(-0.7, 0.24), (0.0, 0.232), (0.17, 0.228), (0.25, 0.240), (0.30, 0.232), (0.34, 0.212), (0.38, 0.194),
           (0.46, 0.124), (0.48, 0.107), (0.52, 0.100), (0.56, 0.094), (0.70, 0.07), (0.9, 0.06), (1.7, 0.10)]
# The far hills beyond those, as their crest shows in the hero shot: a thin band over the low hills on the left
# and a round hill under the glow. Only the parts above SKYLINE show.
FAR_HILLS = [(-0.1, 0.224), (0.17, 0.219), (0.20, 0.221), (0.25, 0.213), (0.29, 0.225), (0.36, 0.224)]
# Two tables by place across the hero picture, read off the reference: how brightly the snow there catches the
# last light (the long left flank, the bright summit, the face beyond it that turns away, and the snow face
# right of the tall spruces), and how far down the dark fringe of trees on the crest reaches (picture heights).
LIGHT = [(0.36, 0.25), (0.40, 0.3), (0.435, 0.4), (0.455, 0.75), (0.465, 0.95), (0.48, 1.0), (0.488, 0.95),
         (0.50, 0.5), (0.515, 0.4), (0.535, 0.45), (0.545, 0.9), (0.562, 0.85), (0.575, 0.35), (0.62, 0.3)]
FRINGE = [(0.30, 0.010), (0.42, 0.010), (0.45, 0.008), (0.47, 0.005), (0.49, 0.004), (0.505, 0.0035),
          (0.52, 0.005), (0.545, 0.003), (0.56, 0.004), (0.60, 0.006)]
CREST_V = 0.875                 # V of the crest in the picture
# Near the mountain in the hero picture one picture height spans about this many degrees of elevation, and one
# picture width this many degrees of bearing: the painting keeps the sizes it had there (texgen.mountain)
DEG_PER_PICTURE_HEIGHT = 45.0
DEG_PER_PICTURE_WIDTH = 80.0
HERO_R = 850.0                  # how far out the crest runs where the hero shot sees it
FAR_R = 1180.0                  # the far hills
BACK = 220.0                    # how far the far side runs down behind the crest

# The rest of the ring, out of the hero shot: (bearing, how far out the crest runs, its height). East and west
# the ranges are lower; a low saddle lets the river out to the east; the distant range in the south is the
# highest of them, and the farthest out.
RANGES = [(30, 850, 150), (45, 840, 128), (60, 820, 112), (75, 800, 96), (90, 790, 86), (102, 800, 78),
          (110, 830, 52), (118, 800, 76), (132, 840, 96), (147, 930, 125), (162, 1060, 158), (177, 1100, 172),
          (192, 1100, 164), (207, 1040, 140), (222, 950, 112), (237, 870, 96), (252, 820, 88), (267, 800, 92),
          (282, 800, 80), (297, 820, 62), (310, 840, 40), (325, 850, 30)]
# the bearing of the gorge, where the river leaves the square (358, -102): the hollow there is as low as the river
GORGE_BEARING = math.degrees(math.atan2(358.0 - CENTRE[0], -102.0 - CENTRE[1]))


def smoothstep(a, b, x):
    if a == b:
        return 1.0 if x >= b else 0.0
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def wrap(theta):
    """A bearing in degrees, brought into -180..180."""
    return (theta + 180.0) % 360.0 - 180.0


def soft_table(points, x):
    """The value of a table of (place, value) pairs at x, with a soft step from one pair to the next (as
    build_scene.py has always read SKYLINE)."""
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * smoothstep(x0, x1, x)
    return points[-1][1]


def _waves(seed, kmin, kmax, count):
    rng = random.Random(seed)
    return [(rng.randint(kmin, kmax), rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 1.0)) for _ in range(count)]


def wave(waves, theta):
    """Noise round the ring: a sum of sines that each come round a whole number of times, so it has no seam.
    About 1 either way."""
    t = math.radians(theta)
    s = sum(a * math.sin(k * t + p) for k, p, a in waves)
    return s / math.sqrt(sum(a * a for _, _, a in waves) / 2.0)


CRAGS = _waves(41, 80, 120, 8)          # crags on the crest, 3 to 4.5 degrees apart
CRAGS_FINE = _waves(42, 250, 400, 8)    # and finer ones
PEAKS = _waves(43, 12, 40, 8)           # the peaks and saddles of the ranges out of the hero shot
SPURS = _waves(44, 50, 180, 10)         # spurs and gullies down the slopes
FAR_ROLL = _waves(45, 6, 30, 6)         # the far hills' rise and fall
FACES = _waves(46, 20, 70, 8)           # faces turned to the last light, and away from it


# ---------------------------------------------------------------- the placement frame
def frame_dir(fx, fy):
    """The direction (x, y, z) in which the placement frame looks at (fx, fy) of its picture (as
    build_scene.frame_ray, not normalised)."""
    yaw, pitch = math.radians(YAW), math.radians(PITCH)
    fwd = (math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch))
    right = (math.cos(yaw), -math.sin(yaw), 0.0)
    up = (right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2],
          right[0] * fwd[1] - right[1] * fwd[0])
    a, b = (fx - 0.5) * SENSOR / LENS, (0.5 - fy) * SENSOR * 9 / 16 / LENS
    return tuple(fwd[i] + right[i] * a + up[i] * b for i in range(3))


def bearing_elevation(d):
    """Bearing and elevation in degrees of a direction (x, y, z)."""
    return math.degrees(math.atan2(d[0], d[1])), math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))


def hero_line(fx, line):
    """Bearing and elevation, from EYE, of a line of the hero picture (SKYLINE, FAR_HILLS) at fx."""
    return bearing_elevation(frame_dir(fx, soft_table(line, fx)))


def hero_fx(phi, line):
    """The place across the hero picture where a line of it lies at bearing phi from EYE."""
    lo, hi = -2.5, 3.5
    for _ in range(48):
        m = 0.5 * (lo + hi)
        if hero_line(m, line)[0] < phi:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- places
def at_bearing(theta, r):
    """The point (x, y) r metres out from CENTRE at bearing theta."""
    t = math.radians(theta)
    return CENTRE[0] + r * math.sin(t), CENTRE[1] + r * math.cos(t)


def seen_from_eye(x, y, z):
    """Bearing and elevation (degrees) of a point seen from EYE, and its distance across the ground."""
    dx, dy = x - EYE[0], y - EYE[1]
    flat = math.hypot(dx, dy)
    return math.degrees(math.atan2(dx, dy)), math.degrees(math.atan2(z - EYE[2], flat)), flat


def square_radius(theta):
    """How far out from CENTRE the terrain's square ends at bearing theta."""
    t = math.radians(theta)
    s, c = math.sin(t), math.cos(t)
    x0, x1, y0, y1 = SQUARE
    best = 1e9
    if s > 1e-9:
        best = min(best, (x1 - CENTRE[0]) / s)
    if s < -1e-9:
        best = min(best, (x0 - CENTRE[0]) / s)
    if c > 1e-9:
        best = min(best, (y1 - CENTRE[1]) / c)
    if c < -1e-9:
        best = min(best, (y0 - CENTRE[1]) / c)
    return best


def hero_height(theta, r, line=SKYLINE):
    """The height at which the point r out from CENTRE at bearing theta lies on a line of the hero picture."""
    x, y = at_bearing(theta, r)
    phi, _, flat = seen_from_eye(x, y, 0.0)
    _, el = hero_line(hero_fx(phi, line), line)
    return EYE[2] + flat * math.tan(math.radians(el))


def hero_bearing(fx, r=HERO_R, line=SKYLINE):
    """The bearing round CENTRE of the place r out from it that the hero picture shows at fx on a line."""
    phi = math.radians(hero_line(fx, line)[0])
    ux, uy = math.sin(phi), math.cos(phi)
    ex, ey = EYE[0] - CENTRE[0], EYE[1] - CENTRE[1]
    b = ux * ex + uy * ey
    t = -b + math.sqrt(b * b - (ex * ex + ey * ey - r * r))
    return math.degrees(math.atan2(ex + ux * t, ey + uy * t))


# ---------------------------------------------------------------- the ring
def hero_share(theta):
    """How much of the crest at bearing theta follows the hero shot's skyline: all of it in the north, where that
    shot and the views beside it see the crest, none from beyond the north-east and the north-west."""
    th = wrap(theta)
    return smoothstep(-60.0, -48.0, th) * (1.0 - smoothstep(30.0, 45.0, th))


def _ranges(theta):
    """The crest out of the hero shot (RANGES), softly from one bearing to the next."""
    th = wrap(theta) % 360.0
    pts = [(b - 360.0, r, h) for b, r, h in RANGES[-2:]] + list(RANGES) + [(b + 360.0, r, h) for b, r, h in RANGES[:2]]
    for (b0, r0, h0), (b1, r1, h1) in zip(pts[:-1], pts[1:]):
        if th <= b1:
            t = smoothstep(b0, b1, th)
            return r0 + (r1 - r0) * t, h0 + (h1 - h0) * t
    return pts[-1][1], pts[-1][2]


def crest(theta):
    """How far out from CENTRE the crest runs at bearing theta, and how high it is. Where the hero shot sees it,
    the placement frame sees the crest exactly on SKYLINE, give or take small crags."""
    th = wrap(theta)
    r, h = _ranges(th)
    h += h * (0.06 * wave(PEAKS, th) + 0.016 * wave(CRAGS, th) + 0.008 * wave(CRAGS_FINE, th))
    w = hero_share(th)
    if w > 0.0:
        hh = hero_height(th, HERO_R) + 1.0 * wave(CRAGS, th) + 0.5 * wave(CRAGS_FINE, th)
        r = HERO_R * w + r * (1.0 - w)
        h = hh * w + h * (1.0 - w)
    return r, h


def forest_edge(theta):
    """Where the forest starts at bearing theta, in the hollow beyond the valley's outer hills: (how far out,
    how high). In the hollow north of the lake it lies low, out of sight of the valley; it is as low as the river
    where the gorge runs out east."""
    th = wrap(theta)
    r = square_radius(th) + 90.0 + 15.0 * wave(PEAKS, th + 90.0)
    north = smoothstep(-80.0, -60.0, th) * (1.0 - smoothstep(30.0, 60.0, th))
    z = 3.0 * north + 16.0 * (1.0 - north) + (1.5 * north + 4.0 * (1.0 - north)) * wave(FAR_ROLL, th)
    gorge = 1.0 - smoothstep(4.0, 12.0, abs(wrap(th - GORGE_BEARING)))
    return r, z * (1.0 - gorge) - 1.0 * gorge


def lowland(theta):
    """The share of the way from the forest's edge to the crest that runs nearly flat: the forest of the zones to
    the south (Oldroot Edge and on) lies low, and the distant range rises only beyond them."""
    th = wrap(theta)
    return 0.45 * (1.0 - smoothstep(25.0, 55.0, abs(abs(th) - 180.0)))


def climb(t, flat=0.0):
    """How much of its height the slope has gained a share t of the way from the forest's edge to the crest. It
    steepens towards the crest, so the crest is the highest thing a valley eye sees along the bearing."""
    t = max(0.0, min(1.0, (t - flat) / (1.0 - flat))) if flat > 0.0 else max(0.0, min(1.0, t))
    return 0.5 * t ** 1.5 + 0.5 * t * t * (3 - 2 * t)


def ring_height(theta, r, edge=None, top=None):
    """The height of the ring at bearing theta, r out from CENTRE, from the forest's edge over the crest and down
    the far side. edge and top: forest_edge(theta) and crest(theta), when they are already known."""
    rf, zf = edge or forest_edge(theta)
    rc, hc = top or crest(theta)
    if r <= rc:
        t = (r - rf) / (rc - rf)
        flat = lowland(theta)
        z = zf + (hc - zf) * climb(t, flat)
        # spurs and gullies run down the slope; nothing at the forest's edge or on the crest
        s = max(0.0, min(1.0, (t - flat) / (1.0 - flat)))
        return z + 0.05 * (hc - zf) * wave(SPURS, theta) * 4.0 * s * (1.0 - s)
    t = min(1.0, (r - rc) / BACK)
    return hc - 0.5 * hc * t * t * (3 - 2 * t)


def far_hills(theta):
    """The height of the far hills' crest at bearing theta, FAR_R out. Over the low hills under the afterglow the
    hero shot sees them on FAR_HILLS; elsewhere they roll along lower than the ring's crest, out of sight."""
    th = wrap(theta)
    h = 48.0 + 7.0 * wave(FAR_ROLL, th)
    lo, hi = hero_bearing(-0.1, FAR_R, FAR_HILLS), hero_bearing(0.36, FAR_R, FAR_HILLS)
    w = smoothstep(lo - 6.0, lo, th) * (1.0 - smoothstep(hi, hi + 6.0, th))
    if w > 0.0:
        h = hero_height(th, FAR_R, FAR_HILLS) * w + h * (1.0 - w)
    return h


# ---------------------------------------------------------------- what the picture needs
def _hero_table(table):
    """A table by place across the hero picture turned into one by bearing round CENTRE (where the crest is)."""
    return [(hero_bearing(fx), v) for fx, v in table]


_LIGHT = _hero_table(LIGHT)
_FRINGE = _hero_table(FRINGE)
# the stretch where the snow chutes lean with the fall line, on the long left flank of the bright summit
_LEAN = (hero_bearing(0.44), hero_bearing(0.48))


def picture_column(theta):
    """What the picture needs at bearing theta: the elevations from EYE of the crest and of the forest's edge
    (degrees), how brightly the snow catches the last light, how far down the fringe of trees on the crest reaches
    (picture heights of the hero shot), how far the chutes lean, and how much haze veils the slope (the distant
    range in the south)."""
    th = wrap(theta)
    rc, hc = crest(th)
    rf, zf = forest_edge(th)
    el_c = seen_from_eye(*at_bearing(th, rc), hc)[1]
    el_f = seen_from_eye(*at_bearing(th, rf), zf)[1]
    w = smoothstep(_LIGHT[0][0] - 25.0, _LIGHT[0][0] - 5.0, th)
    w *= 1.0 - smoothstep(_LIGHT[-1][0] + 10.0, _LIGHT[-1][0] + 30.0, th)
    # out of the hero shot the faces turn this way and that, and the high ranges catch more of the glow
    out = 0.40 + 0.14 * wave(FACES, th) + 0.25 * smoothstep(110.0, 160.0, hc)
    light = soft_table(_LIGHT, th) * w + out * (1.0 - w)
    fringe = soft_table(_FRINGE, th) * w + (0.006 + 0.0015 * wave(FACES, th + 40.0)) * (1.0 - w)
    lean = -0.05 * (1.0 - smoothstep(_LEAN[0], _LEAN[1], th)) * smoothstep(-60.0, -45.0, th)
    veil = 0.4 * smoothstep(60.0, 140.0, abs(th))
    return el_c, el_f, light, fringe, lean, veil


def uv_v(theta, r, z, edge=None, top=None):
    """V of the picture at a point of the ring: by how high EYE looks to see it, from the forest's edge (0) to the
    crest (CREST_V); behind the crest it runs on to 1."""
    rf, zf = edge or forest_edge(theta)
    rc, hc = top or crest(theta)
    if r > rc:
        return CREST_V + (1.0 - CREST_V) * min(1.0, (r - rc) / BACK)
    el_c = seen_from_eye(*at_bearing(theta, rc), hc)[1]
    el_f = seen_from_eye(*at_bearing(theta, rf), zf)[1]
    el = seen_from_eye(*at_bearing(theta, r), z)[1]
    return CREST_V * max(0.0, min(1.0, (el - el_f) / max(el_c - el_f, 1e-3)))
