# Hearthfield Ford (art source)

The ford below Hearthfield at winter dusk, built entirely with code in Blender: geometry with `bmesh`, textures with NumPy.

```
pip install bpy==5.3.* numpy pillow scipy   # Blender 5.3 as a Python module (Python 3.13)
python texgen.py                        # paints textures/ and builds the tile sheets (deterministic)
python build_scene.py --textures textures --render out.png --res 960 --samples 32
python build_scene.py --textures textures --save hearthfield_ford.blend   # open in Blender
python check_tiles.py                   # checks that Blender and Unity show the same tile versions
python check_shader.py                  # compiles and runs the Unity tile shader without Unity (see the file for what it needs)
python export_unity.py                  # writes meshes, textures and layout into the Unity client
```

Snow, log walls, log ends, bark, granite and roof snow mix several versions of their tile, so no stretch of them repeats. `tileset.py` builds the tile sheets (`python tileset.py <folder> --check <folder>` also writes test pictures), `tilevariants.py` decides which version goes where, and `astra/README.md` says how to add versions. `build_scene.py --plain-tiles` repeats one tile everywhere, for comparison.

`export_unity.py` hands Unity the lamps as well as the models. For the lantern it measures in the Blender scene how much light each lamp gives on whatever it shines on, and writes that into the Unity lights: a strength, a range and, for each spot light, a cookie picture (`cookie_<lamp>.png`) that shapes its beam. So the pool of light on the snow is the same in both. What Blender's light linking says (the lantern does not light its own iron or the wanderer) goes along too. It also renders the hero view by the ambient light alone and measures how much of Unity's ambient each material really gets (the inside of a spruce about a fifth, open snow about three quarters), which Unity uses as the material's occlusion. `exr.py` reads that render.

The far mountain is one picture painted for the hero view (`texgen.mountain`, laid on by `build_mountains`), and so is each thatched roof slope, from its ridge to its eave (`texgen.roofslope`). The chimney smoke is a volume in the Blender scene only.

`grade.py` holds the camera grade (exposure, white point, bloom) that the scene, the sky painter and the export share.

`--plan` renders a top-down plan for layout work. The camera, the reference framing and every placement live in `build_scene.py` (`cam_place`, `HOUSES`, `RIVER`, `place_forest`).

![Hearthfield Ford, final Cycles render](../../docs/images/hearthfield-ford.jpg)

The look was iterated against a reference image with an independent critic scoring each render. See `docs/hearthfield-ford-showcase.md` for how to view it in Unity.
