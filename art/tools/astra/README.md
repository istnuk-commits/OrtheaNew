# Astra capture tools

Pictures that Astra (ChatGPT in Work mode, in the built-in browser on André's laptop) makes reach the cloud container only as screenshots. These files make that cheap and repeatable; use them instead of writing new ones. Background and pitfalls are in `docs/zone-building-lessons.md`, section 6.

| File | What it does |
|---|---|
| `page_helpers.js` | Puts an overlay canvas on the ChatGPT page and adds `__typeAndSend`, `__wait`, `__isBusy`, `__grab`, `__show`, `__fit` and `__hide` |
| `stitch_tiles.py` | Stitches the zoom captures of one picture back together and reports how well the overlaps agree |
| `align_turnaround.py` | Lines up four turnaround views (front, left, back, right) of a character for Tripo's multiview model |

## One picture, step by step

1. **Measure the capture scale once per session.** A zoom returns its region at the screenshot's own resolution, and the pane size changes between sessions. Draw a numbered grid in a canvas, zoom it, and read off the screenshot frame (800 x 600 on 1 December 2026) and the pane's CSS size (1024 x 768). Put them at the top of `page_helpers.js`.
2. **Install the helpers:** paste `page_helpers.js` into `javascript_tool` once per page load. Opening a new chat with the sidebar's **New chat** button keeps them; loading a URL loses them.
3. **Send:** `window.__typeAndSend('<prompt>')`. Write the prompt as one paragraph, because a new line sends it early.
4. **Wait:** `await window.__wait(34)`, repeated while it returns true (`javascript_tool` times out at 45 seconds).
5. **Keep and preview:** `await window.__grab('key', 450, 450)`, then a zoom of [0, 0, 450, 450] at scale 0.6.
6. **Capture in one `browser_batch`:** for each tile, `window.__show('key', sx, sy)`, a 0.5 second wait, and a zoom of the whole frame; end with `window.__hide()`. With an 800 x 600 frame the tiles start at:
   - 1254 x 1254: (0, 0) (454, 0) (0, 327) (454, 327) (0, 654) (454, 654)
   - 1672 x 941: (0, 0) (436, 0) (872, 0) (0, 341) (436, 341) (872, 341)

   Put the next prompt's `__typeAndSend` first in the same batch, so Astra draws the next picture while this one is captured.
7. **Stitch:** `python3 -I stitch_tiles.py out.png 1254 1254 1.0 <tool-results dir> 0,0,<tile file> 454,0,<tile file> ...`. The tile files are the `mcp-remote-devices-blob-*` images the zooms saved in the session's tool-results folder. If the worst overlap error is over 100, a tile was stale: take it again.

## Object pictures for Tripo

Ask in the same chat as the approved target picture, so the style carries over, one object per prompt, with a fixed preamble:

> Next object on its own, the same way (square, plain light grey background, no other objects, no text, the whole object in a three-quarter view from slightly above eye level, centred, about 75% of the picture height, same hand-painted stylized look, soft even daylight). The object: ...

Then say how the object is built, with sizes in metres. "A jetty section" first came out as a table; "planks across the width on two long beams, four long posts reaching 1.5 m below the deck, diagonal braces" fixed it.

## Turnarounds

Ask for the front view first (T-pose, exactly from the front at chest height, plain background), then the left side, back and right side "with exactly the same pose, size and position". Astra still changes the size between pictures, so save the four stitched views as `<name>_tpose_<view>_full.png` and run `python3 -I align_turnaround.py <dir> [name]`. It writes `<name>_tpose_<view>.png` with the same top, bottom and body axis as the front view.
