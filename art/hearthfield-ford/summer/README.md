# Hearthfield Ford in summer

The summer look of zone 1 (style sheet and target pictures: `/mnt/project-files/hearthfield-ford/art-direction/`),
built on the winter builder's land: `build_summer.py` imports `build_scene.py` without running it and uses its
ground, water, lanes, blockers, mountains and named views, so the summer zone keeps the same map, walk checks and
cameras. What is seen is summer: textures painted by `paint.py`, the Tripo models of the village, broadleaf trees,
a meadow of tufts and wild flowers, a summer sky and sun.

```
# the Tripo models (FBX) live on the claude/tripo-models branch, in summer/
git fetch origin claude/tripo-models && mkdir -p ../tripo && git archive FETCH_HEAD summer | tar -x -C ../tripo

python summer/paint.py                    # paints summer/textures/ (deterministic, about 10 s)
python summer/build_summer.py --models ../tripo/summer --render s.png --res 960 --samples 32
python summer/build_summer.py --models ../tripo/summer --save summer.blend
```

Run from `art/hearthfield-ford/` after `python texgen.py` (the summer builder still reads a few winter textures:
bark, granite, the water's ripples). `--view` takes any view of `views.json`; `summer_approach` (the default) is
viewpoint B, the camera of the summer target picture, fitted to where that picture shows the inn and cottages.

| module | what it does |
|---|---|
| `land.py` | summer changes to the land, made before the ground is built: the grassy bank below the landing and the lake reaching the cottages' feet (deep, so it blocks like the rest of the zone's water) |
| `materials.py` | summer materials, which take over the winter builder's material slots (grass, earth, rock, water, mountains) |
| `models.py` | the Tripo models at their real sizes, the houses on the winter plots, the props where the target shows them, kept clear of the lanes |
| `trees.py` | broadleaf trees: clustered leaf puffs with leaf cards, the winter forest plan thinned to farmland north of the river, a wood on the north-east hill, and the big trees the target shows |
| `meadow.py` | grass tufts, daisies, lupins, buttercups and reeds on cut-out cards, scattered from a fixed seed over the village meadows |
| `world.py` | the sky, the sun, the haze and the render settings |
| `paint.py` | every summer texture |

Placements read from the target picture go through `models.on_ground(fx, fy)`, the ground point that viewpoint B sees
at that spot of the picture. They land in the world, so every other view and the game see the same village.
