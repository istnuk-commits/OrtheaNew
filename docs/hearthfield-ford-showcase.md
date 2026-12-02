# Seeing the Hearthfield Ford showcase (Windows, no experience needed)

The showcase is one finished-looking place: the ford below Hearthfield at winter dusk. It has the carved rune stone with its lantern, the woodpile, the river with stepping stones, ice and a broken log bridge, and the log village with dragon-head gables under the spruce forest. Every model was built in Blender and exported into the Unity project.

It is art only. There is no combat, no server and nothing to save. The normal game (the **Host a world** menu) is unchanged.

If you have already followed [getting-started.md](getting-started.md) once, you have Unity installed and you can start at step 2.

## 1. Install Unity 6

Follow steps 1 to 3 of [getting-started.md](getting-started.md): install Unity Hub and Unity 6, get the `client` folder, and add it in Unity Hub. Use the copy of the project that contains this showcase. On GitHub that is the branch named in the pull request.

## 2. Open the project

1. In Unity Hub, click the project to open it.
2. **The first open after this update takes longer than usual, about 5 to 10 minutes.** Unity imports about 80 MB of textures and models.
3. Unity may show a small window saying it is switching the project to **Linear colour space**. That's expected. Let it finish.
4. When importing is done, Unity builds the showcase scene by itself and opens it. You will see the village in the **Scene** view.

If the scene did not open by itself, use the menu bar at the top of Unity: **Orthea → Open Hearthfield Ford scene**.

**After an update:** when you get a newer version of the project, Unity asks "The models and textures of Hearthfield Ford have been updated since this scene was built. Rebuild the scene now?" Click **Rebuild** and wait about a minute. If you clicked **Not now**, use **Orthea → Build Hearthfield Ford scene** when you are ready.

## 3. Press Play

1. Click the **▶ Play** button at the top centre of the Unity window.
2. Click once inside the **Game** view so it gets your keyboard and mouse.
3. Controls:
   - **W A S D** or the arrow keys walk. Hold **Left Shift** to run.
   - Hold the **right mouse button** and move the mouse to look around.
   - The **mouse wheel** zooms in and out.
4. Press **▶ Play** again to stop.

The first frame shows the same view as the reference shot: the wanderer looking across the ford towards the village.

## 4. Make it look its best

- In the **Game** view, set the size dropdown (top left of the Game view, usually "Free Aspect") to **16:9** or **Full HD (1920x1080)**.
- Click **Maximize On Play** (top right of the Game view), so the picture fills the Unity window when you press Play.
- If it runs slowly on a laptop, open **Edit → Project Settings → Quality** and choose a lower level such as **Medium**.

## 5. Save a picture

**Orthea → Capture Hearthfield Ford hero shot** saves the reference view as a picture and shows the file in Explorer. The picture is `Captures/hearthfield_ford.png` inside the `client` folder. It works while the game is playing, which is best because the water, the snow and the smoke are moving then, and it also works when the game is stopped. If something looks wrong, send Claude this picture.

## If something goes wrong

- **The Orthea menu is missing:** there is a script error. Open **Window → General → Console**, copy the first red line and send it to Claude.
- **Everything is pink:** a shader failed to load. Use **Orthea → Build Hearthfield Ford scene** once. If it stays pink, send Claude the first red line from the Console.
- **Walls, snow or bark look stretched or smeared after an update:** the scene was built from the older files. Use **Orthea → Build Hearthfield Ford scene** once.
- **The picture looks washed out or too bright:** check **Edit → Project Settings → Player → Other Settings → Color Space**. It should say **Linear**.
- **The river is missing or looks like flat blue glass:** the river uses Crest water (in `Assets/Crest`). If the Console shows red lines that mention Crest, send Claude the first one. To go back to the plain river for now, delete the **Crest River** object in the Hierarchy and enable the **RiverWater** object's Mesh Renderer.
- **You want to start fresh:** delete `Assets/Orthea/Areas/HearthfieldFord/HearthfieldFord.unity` in the Project window, then use **Orthea → Build Hearthfield Ford scene**.

## How it is made (for developers)

- `art/hearthfield-ford/texgen.py` paints every texture with code (snow, logs, bark, stone, ice, spruce, runes, the dusk sky).
- `art/hearthfield-ford/build_scene.py` builds the whole place in Blender and can render it with Cycles.
- `art/hearthfield-ford/export_unity.py` writes the meshes (`.omesh`), textures and `hearthfield_ford.json` into `client/Assets/Orthea/Areas/HearthfieldFord/`.
- The lamps are measured in Blender and handed to Unity as they are. The lantern is one point light inside its glass, which casts shadows; in Blender its light fades out between 6 and 10 m, and Unity's light, which ends at its range, is fitted to that. Each lit window throws its light through the pane with a spot light that gets a **cookie** (`Textures/cookie_*.png`), a picture of how far its light gets in each direction before it meets something, so the pool of light on the snow lies under the window, where the Blender render has it, from every side.
- Some textures (log walls, granite, snow, bark, snowy roofs) were painted by the Astra image model; see `art/hearthfield-ford/astra/README.md`. The serpent carved into the rune stone is drawn by code (`runes()` in `texgen.py`).
- Snow, log walls, log ends, bark, granite and roof snow do not repeat one picture. `art/hearthfield-ford/tileset.py` builds **tile sheets**: several versions of each tile that fit against each other in any order, because they all share one thin border. Every tile cell then shows one of the versions. `tilevariants.py` decides which, and Blender (a node group) and Unity (`Shaders/TileVariants.shader`) follow it exactly, so both show the same version in the same place. `check_tiles.py` checks that they agree. To add versions, put another painting in `astra/src/` and run `texgen.py` and `export_unity.py` again.
- If the tile shader cannot be used on a computer, the builder says so in the Console and uses the Standard shader with the same sheets. The versions then come round in a fixed order.
- The river surface is [Crest](https://github.com/wave-harmonic/crest) 4.23 for the built-in render pipeline (MIT licence), copied into `client/Assets/Crest`. `Editor/CrestRiver.cs` sets it up: Crest normally draws an endless sea, so it clips the water to the river mesh, keeps the waves small and points them downstream, and adds a depth cache so the shallows and shore foam read correctly.
- In Unity, `Editor/OMeshImporter.cs` imports the meshes, and `Editor/HearthfieldFordBuilder.cs` builds the scene: materials, lights, fog, sky dome, snowfall, the mist over the river and the pool, chimney smoke, the camera and its post effects.
- The Unity picture follows the Blender render's own numbers. Unity's lights take linear strengths (`GraphicsSettings.lightsUseLinearIntensity`), as Blender's do. `Scripts/OrtheaPostFX.cs` applies Blender's exposure, white point and glare (the glow is the average of its blur levels, as in Blender's Glare node). `Scripts/OrtheaHaze.cs` lays the Blender haze over everything solid, because under deferred shading Unity's own fog leaves solid things untouched; Unity's fog, which the builder gives the haze's colour and mean thickness, still covers the water, the mist and the snowfall. The haze is one volume over the whole valley that lies on the land: it is thickest just above the ground or the water and gone 36 m higher, and it is thicker over and near the water than inland. A map (`Textures/haze_map.bytes`, which the builder turns into `HazeMap.asset`) holds, for each spot of the valley, the height the haze lies on and how thick it is there, so the haze is the same seen from every side.
- Layers: 8, 10, 11 and 12 carry Blender's light linking (which lamp lights what; under deferred shading a lamp can leave out at most four layers). 9 is Crest's clip mesh, which no camera draws. 13 is the sky the camera sees, and 14 is a dimmer copy of it, which only the reflection probe sees: in the Blender world, mirrors see the sky at 0.3 of its strength.
- The ambient light reaches into the trees, under the eaves and into the folds of the cloak far less than onto open snow, and Unity's ambient does not know that. `export_unity.py` renders the views the game's cameras stand for (the old hero shot, the main views and the core probes, `AMBIENT_SHARE_VIEWS`) by the ambient alone and measures, for each material, the share of Unity's ambient that it gets in Blender over all of them (`ambient_share` in `hearthfield_ford.json`). The builder gives it to the material as its occlusion, which Unity applies to the ambient light and the reflections.
- `Editor/HearthfieldFordCapture.cs` renders the showcase camera from the reference pose to a PNG. With Unity's command-line tool and an open editor, `unity command script eval "return Orthea.Areas.Editor.HearthfieldFordCapture.Capture();"` takes the picture, so the Unity scene can be laid next to the Blender render and the reference.
- `Scripts/AreaShowcase.cs` is the walk-around controller. The scene's root object is named **Orthea Showcase**, which tells the normal client to stay out of it.
- The showcase uses Unity's built-in render pipeline, like the rest of the project today. Moving to URP later only needs new materials and post effects. The meshes and textures stay the same.
