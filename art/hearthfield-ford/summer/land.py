"""Summer changes to the land itself, made before the winter builder lays its ground, so that the ground mesh, the
water, the lanes and every check see the same land.

The bank: the summer target shows a grassy bank in front of the lake, below the landing, with two standing
stones and a lantern post on it; the winter land had the lake's bay there. The bank's water line is where the
target shows it, cast from the summer view's camera onto the water's level; inside it the ground rises gently out
of the water, outside it the lake stays as it was."""
import math

from mathutils import Vector

import build_scene as W
import models

# the bank's water line in the summer target (fx across, fy down), from beyond its left edge to the lane
SHORE = [(-0.9, 0.79), (-0.45, 0.76), (-0.15, 0.735), (0.0, 0.72), (0.06, 0.715), (0.12, 0.70), (0.19, 0.685),
         (0.25, 0.665), (0.30, 0.645), (0.34, 0.625), (0.37, 0.60), (0.385, 0.57), (0.395, 0.545)]
BANK_TOP = 0.4          # metres over the water's level that the bank reaches, BANK_RISE metres in from its edge
BANK_RISE = 5.0
BANK_OUT = 1.5          # metres out from the edge where the bank's foot meets the lake bed
# the lake's far shore at the cottages' feet and its right shore by the lane, as the target shows them; the lake
# reaches from there to the bank's water line, except where a lane or a house needs the ground
FAR_SHORE = [(-0.9, 0.505), (-0.45, 0.50), (-0.2, 0.495), (0.0, 0.492), (0.1, 0.49), (0.2, 0.492), (0.28, 0.50),
             (0.33, 0.515), (0.37, 0.53)]
LAKE_DEPTH = 1.2        # metres below the water's level, LAKE_SLOPE metres in from the shore (deep: it blocks)
LAKE_SLOPE = 3.0
KEEP_LANE = 3.2         # metres either side of a lane's middle that stay dry ground
_LINE = []
_POLY = []
_LAKE = []


def _on_water(fx, fy):
    eye, d = models.view_ray(fx, fy)
    t = (W.WATER_LEVEL - eye.z) / d.z
    return (eye + d * t).xy


def setup():
    line = [_on_water(fx, fy) for fx, fy in SHORE]
    eye, fwd = models.view_ray(0.5, 0.5)
    ahead = Vector((fwd.x, fwd.y)).normalized()
    right = Vector((ahead.y, -ahead.x))
    # the bank: the water line, then back along the lane's side to just before the camera and round its left,
    # keeping clear of the river and the ford behind it
    poly = line + [_on_water(0.62, 1.0), eye.xy + ahead * 2.0, eye.xy - right * 25.0 + ahead * 5.0]
    _LINE[:] = line
    _POLY[:] = poly
    _LAKE[:] = [_on_water(fx, fy) for fx, fy in FAR_SHORE] + line[::-1]
    houses = [(Vector((h["x"], h["y"])), max(h["W"], h["D"]) / 2 + 3.0) for h in W.HOUSES]
    lo = Vector((min(p.x for p in poly) - 6, min(p.y for p in poly) - 6))
    hi = Vector((max(p.x for p in poly) + 6, max(p.y for p in poly) + 6))
    orig = W.ground_height

    def summer_ground(x, y):
        g = orig(x, y)
        g = lake(x, y, g)
        if g >= BANK_TOP + W.WATER_LEVEL or not (lo.x < x < hi.x and lo.y < y < hi.y):
            return g
        d = bank_distance(x, y)
        if d < -BANK_OUT:
            return g
        t = max(0.0, min(1.0, (d + BANK_OUT) / (BANK_RISE + BANK_OUT)))
        t = t * t * (3 - 2 * t)
        return max(g, W.WATER_LEVEL - 0.35 + (BANK_TOP + 0.35) * t)

    llo = Vector((min(p.x for p in _LAKE), min(p.y for p in _LAKE)))
    lhi = Vector((max(p.x for p in _LAKE), max(p.y for p in _LAKE)))

    def lake(x, y, g):
        if not (llo.x < x < lhi.x and llo.y < y < lhi.y) or g < W.WATER_LEVEL - LAKE_DEPTH:
            return g
        p = Vector((x, y))
        if not _inside(p, _LAKE) or models.lane_distance(x, y) < KEEP_LANE or \
                any((p - c).length < r for c, r in houses):
            return g
        d = min(_seg_distance(p, a, b) for a, b in zip(_LAKE, _LAKE[1:] + _LAKE[:1]))
        t = min(1.0, d / LAKE_SLOPE)
        return min(g, W.WATER_LEVEL - 0.05 - (LAKE_DEPTH - 0.05) * t * t * (3 - 2 * t))

    W.ground_height = summer_ground
    print("summer bank: water line from (%.1f, %.1f) to (%.1f, %.1f)" % (line[0].x, line[0].y, line[-1].x, line[-1].y))


def _inside(p, poly):
    c = False
    for a, b in zip(poly, poly[1:] + poly[:1]):
        if (a.y > p.y) != (b.y > p.y) and p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y):
            c = not c
    return c


def _seg_distance(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-9)))
    return (a + ab * t - p).length


def bank_distance(x, y):
    """Metres from the bank's water line, positive on the bank, negative over the lake."""
    p = Vector((x, y))
    best = 1e9
    for a, b in zip(_LINE[:-1], _LINE[1:]):
        ab = b - a
        t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-9)))
        best = min(best, (a + ab * t - p).length)
    return best if _inside(p, _POLY) else -best
