# Textures painted by Astra

These textures were generated with the Astra image model (GPT-6.2 Astra in ChatGPT) from short prompts asking for seamless, flat-lit albedo textures. They were then stitched to 1024 px, made seamless with an offset crossfade, and given a normal map derived from their luminance.

`texgen.py` copies every `astra_*.png` here into the texture folder after it paints the code-made textures, so these override or add to that set. Files starting with `src_` are untouched sources and are not copied.

## Several versions of every tile

One tile repeated over a snowfield or a wall shows: the same boot prints or the same knot come round every few metres. So the materials in the table below no longer repeat their `astra_*` texture. `tileset.py` cuts several versions of each tile out of the paintings in `src/` and puts them on a **tile sheet** (`tiles_<name>_albedo.png` and `tiles_<name>_normal.png` in the texture folder). All versions of a sheet share one thin border, so any version fits against any other, and every tile cell of a surface shows a different one.

| Painting in `src/` | Gives |
|---|---|
| `snow_*.png` | 4 snow versions each (its four quarters) |
| `granite_*.png`, `bark_*.png` | 4 versions each (two paintings of each: 8 versions) |
| `logwall_*.png` | one long version per log course (6 in each of the two paintings), plus mirrored copies while the sheet has room |

To add versions, save another 1024 x 1024 painting of the same kind in `src/` as the next letter (`snow_c.png`, `logwall_b.png`), then run `python3 texgen.py textures` and `export_unity.py`. Nothing else needs changing: the sheet grows and `tilesets.json` tells Blender and Unity its new layout. A sheet holds at most 16 versions, and `tileset.py` prints a line when it has to leave some out. `python3 tileset.py <folder> --check <folder>` writes test pictures of the mixed tiles and prints how well the borders fit.

The `astra_*` textures stay as the plain version: a few materials still use them directly (the rune stone), `tileset.py` matches the versions to their colour, and `build_scene.py --plain-tiles` renders with them for comparison.

## The serpent on the rune stone

The carving is no longer painted: `runes()` in `texgen.py` draws it. It is one serpent whose body runs down the band, round a loop at the bottom, back up and round a loop at the top, so its two halves twist round each other in five crossings, over and under in turn, as on the reference's stone. Its body has a groove along each edge and a row of drilled dots down its middle, and where one half passes over the other, its grooves and dots run on across the one beneath. Blender cuts the carving into the stone with `runes_mask.png`; Unity draws it with `runes_detail_albedo.png` and `runes_detail_normal.png`.

`src/knotwork_a.png`, a height map of a carved serpent band painted by Astra, was the first carving: two separate knots with a gap between them, which the judges asked to replace with one continuous serpent. Nothing reads it now; it is kept for reference.

The paintings in `src/` were put together from four screen captures each (three for the serpent band). A few pixels are missing where the captures meet (the middle column and row), which `tileset.py` keeps away from the tile borders.

## The plain textures

| File | Prompt subject | Used by |
|---|---|---|
| `astra_log_*` | one course of a weathered log-cabin wall, turned so the grain runs along the log | `TarredLog` (house walls) |
| `astra_granite_*` | Nordic granite with moss and lichen | `Stone`, `RuneStone`, `WetStone`, `WallStone` |
| `astra_snow_*` | trampled snow with drifts and boot prints | `Snow`, `SnowVillage`, `SnowCap` |
| `astra_bark_*` | rough spruce bark | `Bark` (bridge logs, posts), `Firewood` |
| `astra_roofsnow_*` | the snow layer of a snowy shingle roof | `RoofThatch` (house roofs) |
| `src_roof_eave.png` | the snowy roof eave the roof snow was cut from | not used directly |
| `src_logwall_*` | the full log-wall image the log course was cut from | not used directly |
