# Textures painted by Astra

These textures were generated with the Astra image model (GPT-6.2 Astra in ChatGPT) from short prompts asking for seamless, flat-lit albedo textures. They were then stitched to 1024 px, made seamless with an offset crossfade, and given a normal map derived from their luminance.

`texgen.py` copies every `astra_*.png` here into the texture folder after it paints the code-made textures, so these override or add to that set. Files starting with `src_` are untouched sources and are not copied.

| File | Prompt subject | Used by |
|---|---|---|
| `astra_log_*` | one course of a weathered log-cabin wall, turned so the grain runs along the log | `TarredLog` (house walls) |
| `astra_granite_*` | Nordic granite with moss and lichen | `Stone`, `RuneStone`, `WetStone` |
| `astra_snow_*` | trampled snow with drifts and boot prints | `Snow`, `SnowVillage`, `SnowCap` |
| `astra_bark_*` | rough spruce bark | `Bark` (bridge logs, posts), `Firewood` |
| `astra_roofsnow_*` | the snow layer of a snowy shingle roof | `RoofThatch` (house roofs) |
| `src_roof_eave.png` | the snowy roof eave the roof snow was cut from | not used directly |
| `src_logwall_*` | the full log-wall image the log course was cut from | not used directly |
