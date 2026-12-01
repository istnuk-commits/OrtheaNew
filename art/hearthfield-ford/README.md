# Hearthfield Ford (art source)

The ford below Hearthfield at winter dusk, built entirely with code in Blender: geometry with `bmesh`, textures with NumPy.

```
pip install bpy==5.3.* numpy pillow scipy   # Blender 5.3 as a Python module (Python 3.13)
python texgen.py                        # paints textures/ and builds the tile sheets (deterministic)
python build_scene.py --textures textures --render out.png --res 960 --samples 32
python build_scene.py --textures textures --save hearthfield_ford.blend   # open in Blender
python build_scene.py --views village_approach,far_south --render probe_{name}.png --res 640 --samples 16
python render_views.py --blend hearthfield_ford.blend --set probes_full --zone zone.json --sheet --out probes
python walkcheck.py --blend hearthfield_ford.blend --trees --out walk   # walks the zone with the game's capsule
python tricount.py --blend hearthfield_ford.blend --set probes_full --out tricount.json   # what each view costs in Unity
python check_tiles.py                   # checks that Blender and Unity show the same tile versions
python check_shader.py                  # compiles and runs the Unity tile shader without Unity (see the file for what it needs)
python export_unity.py                  # writes meshes, textures and layout into the Unity client
```

Snow, log walls, log ends, bark, granite and roof snow mix several versions of their tile, so no stretch of them repeats. `tileset.py` builds the tile sheets (`python tileset.py <folder> --check <folder>` also writes test pictures), `tilevariants.py` decides which version goes where, and `astra/README.md` says how to add versions. `build_scene.py --plain-tiles` repeats one tile everywhere, for comparison.

`export_unity.py` hands Unity the lamps as well as the models. For the lantern it measures in the Blender scene how much light each lamp gives on whatever it shines on, and writes that into the Unity lights: a strength, a range and, for each spot light, a cookie picture (`cookie_<lamp>.png`) that shapes its beam. So the pool of light on the snow is the same in both. What Blender's light linking says (the lantern does not light its own iron or the wanderer) goes along too. It also renders the hero view by the ambient light alone and measures how much of Unity's ambient each material really gets (the inside of a spruce about a fifth, open snow about three quarters), which Unity uses as the material's occlusion. `exr.py` reads that render.

A ring of mountains closes the view all round the valley beyond the terrain's edge, its crest 800 to 1100 m out: high to the north, as the hero view has always shown them, lower east and west, and a distant range in the south beyond Oldroot Edge. `mountain_ring.py` gives its shape by bearing, and both `build_mountains` (which builds it in 24 pieces, `Mountains_00` to `Mountains_23`) and `texgen.mountain` (which paints one picture for the whole ring, seamless round it) read it. The moon stands at infinity: it keeps its bearing and elevation (`MOON_AZ`, `MOON_EL`) from every view, by following the render camera in Blender and the sky dome in Unity, and the moonlight comes from it. Each thatched roof slope is one picture too, from its ridge to its eave (`texgen.roofslope`). The chimney smoke is a volume in the Blender scene only.

`grade.py` holds the camera grade (exposure, white point, bloom) that the scene, the sky painter and the export share.

`--view NAME` renders from one of the named cameras in `views.json` (by default its regression view, the old hero shot), and `--views a,b,c` builds the scene once and renders it from each, with `--render` holding `{name}`. A plan view looks straight down, orthographic; a view that names a player stands the wanderer there; the falling snow is built round whichever camera renders. `--plan` still renders the old top-down plan for layout work. Much of the scene is placed where the reference shot shows it, through the hero camera as it stood then: that camera is frozen in `build_scene.py` as the placement frame (`PLACE_*`, `frame_point`, `to_frame`), apart from the render camera, so moving the camera never moves the world. The other placements live there too (`HOUSES`, `RIVER`, `place_forest`).

`render_views.py`, `walkcheck.py` and `tricount.py` work on a scene saved with `--save`, so it is built only once. `render_views.py` renders named views or a set of them (the probes look at the area from every side), draws the zone of `zone.json` over the plans and makes a contact sheet; `walkcheck.py` tries walking the zone with the game's character controller against what gets a collider in Unity, from the spawn along the routes of `zone.json`, and writes a map and a walk mask in server coordinates; `tricount.py` counts the triangles and draw calls each view would cost in Unity against the laptop's budget. A view is set up by the same code in `views_common.py` (`Stage`) whether `build_scene.py` or `render_views.py` renders it: the camera, the wanderer and the snow stand in the same places. A height `gN` in `views.json` is N metres above what one stands on there (the ground, or a stone, the deck, a step: never a roof, and never the water). A game view gives only its player and preset: its camera stands where the game's follow camera would (`SpeedTest.cs`), behind and above the walker, and comes in towards the player where a sphere cast back from the player's head hits something that has a collider in Unity (`views_common.game_camera`). The falling snow hangs at fixed places in the world, as densely everywhere, and every camera gets the flakes it sees from 1.5 to 30 m out.

Every build ends with a ground-fit report: whether each piece of the Props and Village collections (the bridge's logs and posts, the stones, the rocks, the houses) rests on the ground, the river bed or another piece, or floats above them or sinks into them. `--fit-report PATH` writes it as JSON and `--strict` exits with an error if it finds a misfit; it only reports, and moves nothing.

![Hearthfield Ford, final Cycles render](../../docs/images/hearthfield-ford.jpg)

The look was iterated against a reference image with an independent critic scoring each render. See `docs/hearthfield-ford-showcase.md` for how to view it in Unity.
