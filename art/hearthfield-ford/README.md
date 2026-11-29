# Hearthfield Ford (art source)

The ford below Hearthfield at winter dusk, built entirely with code in Blender: geometry with `bmesh`, textures with NumPy.

```
pip install bpy==5.3.* numpy pillow     # Blender 5.3 as a Python module (Python 3.13)
python texgen.py                        # paints textures/ (deterministic)
python build_scene.py --textures textures --render out.png --res 960 --samples 32
python build_scene.py --textures textures --save hearthfield_ford.blend   # open in Blender
python export_unity.py                  # writes meshes, textures and layout into the Unity client
```

`--plan` renders a top-down plan for layout work. The camera, the reference framing and every placement live in `build_scene.py` (`cam_place`, `HOUSES`, `RIVER`, `place_forest`).

![Hearthfield Ford, final Cycles render](../../docs/images/hearthfield-ford.jpg)

The look was iterated against a reference image with an independent critic scoring each render. See `docs/hearthfield-ford-showcase.md` for how to view it in Unity.
