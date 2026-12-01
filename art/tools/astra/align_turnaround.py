"""Line up four turnaround views of a character (front, left, back, right) for Tripo's multiview model.

usage: python3 -I align_turnaround.py dir [name]

Reads <dir>/<name>_tpose_<view>_full.png (name defaults to "wanderer"), scales and shifts each view so the
figure's top, bottom and body axis match the front view, and writes <dir>/<name>_tpose_<view>.png. Astra does
not keep a figure's size between separate pictures (a side view once came out at 74% of the front view's
height), so line them up here instead of asking for redraws. The body axis is the bounding-box centre for the
front and back views and the centre of the feet for the side views.
"""
import sys, numpy as np
from PIL import Image
D = sys.argv[1].rstrip('/') + '/'
NAME = sys.argv[2] if len(sys.argv) > 2 else 'wanderer'
def measure(a):
    bg = np.median(np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)]), 0)
    m = np.abs(a - bg).sum(-1) > 40
    rows = np.where(m.sum(1) > 3)[0]; cols = np.where(m.sum(0) > 3)[0]
    y0, y1 = rows.min(), rows.max(); x0, x1 = cols.min(), cols.max()
    band = m[int(y1 - (y1 - y0) * 0.06):y1 + 1]; fx = np.where(band.sum(0) > 0)[0]
    return bg, y0, y1, x0, x1, (fx.min() + fx.max()) / 2
views = ['front', 'left', 'back', 'right']
ims = {v: np.asarray(Image.open(D + f'{NAME}_tpose_{v}_full.png').convert('RGB')).astype(float) for v in views}
bgF, ty0, ty1, fx0, fx1, ffeet = measure(ims['front'])
TH = ty1 - ty0; N = 1254
for v in views:
    a = ims[v]; bg, y0, y1, x0, x1, feet = measure(a)
    s = TH / (y1 - y0)
    axis = (x0 + x1) / 2 if v in ('front', 'back') else feet
    taxis = (fx0 + fx1) / 2
    im = Image.fromarray(a.clip(0, 255).astype(np.uint8)).resize((round(N * s), round(N * s)), Image.LANCZOS)
    out = Image.new('RGB', (N, N), tuple(int(c) for c in bg))
    ox = round(taxis - axis * s); oy = round(ty0 - y0 * s)
    out.paste(im, (ox, oy))
    out.save(D + f'{NAME}_tpose_{v}.png')
    b = measure(np.asarray(out).astype(float))
    print(v, f'scale {s:.3f}', 'before y', y0, y1, 'axis', round(axis), '-> after y', b[1], b[2], 'x', b[3], b[4])
