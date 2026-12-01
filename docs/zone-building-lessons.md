# Building a zone: lessons from Hearthfield Ford

Written on 1 December 2026, after viewpoint A of Hearthfield Ford reached 8.0 and the art direction was reset. Read this before starting or restyling any zone. Each point says what to do; the reason follows in brief.

Numbers to keep in mind: viewpoint A took **50 dream-loop rounds** to go from 2.3 to 8.0 (round 10: 3.8, round 20: 5.2, round 30: 6.0, round 40: 6.9, round 46: 7.0, round 48: 7.7, round 50: 8.0). After round 20 a round gained about 0.1 on average. Then the look itself turned out not to be the one the design document asks for.

## 1. Lock the look first (the most expensive lesson)

- **Read the design document's art direction before making any target picture.** The source is chapter 29, "Art direction and visual prototypes", plus "How the inspirations guide this world" near the top. The document is `MMORPG_Design_Document.md` in the project's shared folder (`/mnt/project-files/`). Find the chapters through its headings (`grep -n "^#"`) and read only those lines; the whole file is 2.2 MB.
- Hearthfield Ford's targets drifted to a dark, realistic, painted look. André wants a **stylized, cartoonish look in the spirit of Warcraft, WildStar and Journey, in a Nordic folklore way**. Fifty rounds, the Astra textures and nine Tripo models were all made for the wrong look.
- Before round 1, write a half-page **style sheet** (shapes and proportions, palette, how textures are painted, lighting, what to avoid), make **one target picture and one or two sample props**, and get André's approval on a decision card.
- Put the style sheet's key words into every image prompt and into the judge prompt, so neither drifts.
- When André's wording in chat and the document differ, quote the document back to them and ask which wins, once.
- **Look at the document's own concept pictures, not only its text.** They were made in Codex on 18 and 21 September 2026 and live on André's laptop in `C:\Users\istnu\.codex\generated_images\01a0a40c-40f0-7773-8d4c-e7d71f03c3ff\` without their names; copies under the document's names are in `C:\Users\istnu\Desktop\tripo-hearthfield\concept-reference\`. The document's Hearthfield is a warm summer farming village. The Nordic folklore look is kept for the northern continent.
- **Carvings and ornaments from image models look AI-generated** (André, about generated dragon and serpent knotwork). Ask for fewer, simpler motifs with clean, even lines, or design the motif ourselves and paint it into the texture.

## 2. Dream loop: spend rounds where they pay

- **Bring in image-model textures and image-to-3D models in the first three rounds.** Code-painted textures (`texgen.py`) held the materials score at 1.0 to 1.6 out of 3 for 45 rounds; Astra's textures lifted it from 1.6 to 1.9 by the next judged round. The dream-loop skill says the same.
- Fix composition (camera, layout, scale) before anything else. It is the cheapest score and everything else is judged against it.
- Prefer fewer, larger rounds: take the judge's top five to seven fixes, do them all, render once.
- **Stop rule:** if three rounds together gain less than 0.15, stop tuning numbers and change the approach (a new asset source, new textures, a new model).
- `build_scene.py` is about 10,000 lines. Every agent that opens it pays for that. For the next zone, split the builder by area (terrain, water, village, forest, lighting, props), and in the meantime read it with `grep -n` and line ranges.
- Parallel agents in worktrees all editing that one file meant a merge-and-repair step at the end of every phase. Split files remove most of that work.
- Between judged rounds, look at changes with the render-region option at low samples; render the full judged frame only once per round.
- Round agents in parallel worktrees ran 50 minutes or more, and work was lost when a round was stopped. Give each agent one area and ask it to commit checkpoints.

## 3. Judges

- A loop judge (target, current and previous verdict) plus a blind judge (target and current only) worked. At viewpoint B's baseline the blind score was 0.3 under the loop score, which is a useful check on drift.
- Keep the judge prompt fixed for a whole loop. Changing it moves the scale.
- Ask for a short, numbered fix list with sizes and colours. Long verdicts are read again in every following round.
- Judge the same camera and resolution every round.

## 4. Build for play, not for one picture

- A hero shot can be faked (backdrops, objects only where the camera looks). André then asked for a place you can walk round, seen from several viewpoints. **Start every zone with a map** (André's rule, 1 December 2026): a rough top-down sketch at true scale, with a metre grid and the player's height (1.8 m) marked, showing edges, entrances, paths and their widths, building footprints, water, slopes, landmarks and where the player arrives. Then make the target pictures.
- Mark every viewpoint on the map as a pin and a direction, with distances to the main landmarks. You then see which parts of the zone no picture covers, and the pictures and the built zone agree on how far apart things are, which is where they usually drift.
- **Take the asset list from the map, not from the pictures.** Hearthfield's Tripo list came from one picture, so the backs of buildings, the paths out of the village and the shoreline were never on it. Split the list into unique pieces and repeated props, each with a rough count and a real size (a barrel about 0.9 m, a door about 2.2 m). The count tells you how many Tripo models to make.
- Tripo's models come out at arbitrary scale: scale each one to the size on the list when importing, not by eye, and keep one human-sized reference (the wanderer) in every zone scene to check new models against.
- Keep the map a labelled sketch; polishing it slows the work without telling you more. Keep the map, asset list and viewpoints together in the zone's folder, and update them when a picture or model changes something.
- Gather the gameplay numbers in one set of questions at the start. The question doc for the bigger map worked: André answered in minutes (walking speed 5 m/s, at least 8 minutes to walk across, open forest edge, steps, viewpoint C at 250 m).
- Keep the cheap checks every round: walk check (`walkcheck.py`), triangle counts (`tricount.py`), probes from the viewpoints.

## 5. Blender to Unity

- Making Unity match the realistic Blender render took eight "in Unity" commits (haze, glow, ambient share, lamps, light-linking layers). Realistic light is expensive to carry across renderers.
- A stylized look with the colour and light painted into the textures, simple lighting and few post effects is much cheaper to match, and it is what the design document asks for.
- Check the look in Unity early (**Orthea → Capture Hearthfield Ford hero shot** on André's laptop), not only in Blender.

## 6. Astra (ChatGPT in the built-in browser)

- Good for target pictures, textures and object pictures. Each image is costly, because it reaches the container only as screenshots.
- **Get the prompt right the first time:** one subject, plain flat background, the whole object or figure at about 75% of the height with margins, square 1024 or 1254 px, no text, in the approved style. Each framing fix costs a whole new image.
- **Use the tools in `art/tools/astra/`** (page helpers, tile stitcher, turnaround aligner, with a step list). Rewriting them cost tokens in every session until 1 December.
- Capture recipe: hide the overlay canvas before typing, send, poll for a *visible* stop button, then draw the finished image into the canvas at 1:1 and take all six zoom tiles in **one** `browser_batch` call. Wait half a second between drawing a tile and zooming it: once a zoom returned the previous tile. The stitcher reports the worst overlap error; over 100 means a stale tile.
- Send the next prompt as the first action of the capture batch, so Astra draws while the last picture is captured. On 1 December, ten object pictures and four turnaround views took about 40 minutes this way.
- **Object pictures:** one object per prompt, in the same chat as the approved target picture, with the fixed preamble in the tools README. Describe how the object is built, with sizes: the first jetty section came out as a table.
- **Turnaround views come out at different sizes** (a side view at 74% of the front view's height). Line them up with `align_turnaround.py` instead of asking for redraws.
- **Measure the capture scale at the start of every session**, because the browser pane's size changes. A zoom returns its region at the screenshot's own resolution ("not magnified"), so draw a numbered grid first, then give the overlay canvas the screenshot frame's size in canvas pixels; one canvas pixel is then one captured pixel. With the 800x600 frame of 1 December (pane 1024x768 CSS pixels at 1.25): six 800x600 tiles cover 1672x941 (x 0, 436, 872; y 0, 341) and six cover 1254x1254 (x 0, 454; y 0, 327, 654). Stitch with K = 1.0.
- To give Astra a picture from the container (a render to refine), upload it to Canva with the Canva tools (`www.canva.com` is allowed), then in the browser page load Canva's image URL into a canvas and hand it to ChatGPT's file input with a `DataTransfer`. The browser runs on the laptop, so Canva's media hosts work there even though the container cannot reach them. Use the file input nearest the *visible* composer; the page holds several.
- Pictures Astra made earlier need no upload, even for a new chat: they sit in the page as `blob:` images (alt text "Generated image"). Draw one into a canvas, keep the blob, open the new chat with the sidebar's **New chat** button (it keeps the page's script state, unlike loading a URL) and attach the blob.
- **Start a new chat for a new look.** A long chat full of old pictures can pull new ones back towards them. Images were made in **Work** mode (model "GPT-6.2 Astra Light"); Chat mode offers a different model.
- Send with the **Send** button found by `find` (it moves as the message grows). The page also keeps a hidden Stop button after a reply, so check that the stop button is visible before treating Astra as busy.
- Type each prompt as one paragraph: a new line sends the message early.
- To preview a whole picture cheaply, draw it scaled to fit inside the measured frame (800x450 for a wide picture) and zoom that region. Drawing a preview bigger than the frame silently cuts off its right and bottom edges (this once caused a needless redraw).
- "Policy check temporarily unavailable" means retry.
- Never read or mention the titles of André's other ChatGPT chats.

## 7. Canva

- Canva can generate images, but the container cannot fetch the results: `media.canva.com` and `export-download.canva.com` are blocked by this environment's network settings. If André allows those two hosts, Canva becomes a far cheaper image route than screen captures from Astra.
- **Moving pictures from the laptop:** `create-upload-url` gives a single-use link that expires after about 30 minutes. The laptop session sends one raw-bytes POST per file with Windows' `curl.exe` and gets back a `mediaId`. Then `create-design` ("a single full-bleed image... using the referenced image only", format "Presentation (16:9)"), `export-design` as PNG, and load the export URL in the browser.
- `create-design` sometimes returns a blank white page. Check the export's pixels in the browser before using it, and run `create-design` again if it is blank (the second try worked).
- Square "Instagram Post" designs failed to export twice ("Not allowed to access design"), while 16:9 presentations exported fine. `get-assets` shows a 200-pixel thumbnail of an upload, which is enough to check what it is.

## 8. Tripo (image to 3D, on André's laptop)

- Tripo's tools run on the laptop. The container cannot reach Tripo's servers, so finished models reach the repository by the laptop pushing them to the side branch `claude/tripo-models` (approved by André; never forced).
- **Tripo's GLB export always uses meshopt compression**, which the container's Blender (pip `bpy`) cannot read. Export binary FBX with embedded textures instead.
- Settings used: HD v3.1, PBR, detailed 4K textures with delight, face limits of 6,000 for small props, 8,000 for larger ones, 15,000 for the woodpile and 30,000 for a character. About 3 minutes a model. Extreme 8K textures only made files bigger. The tools show no credit balance; André's Tripo account page has it.
- Input pictures: the object alone, centred, whole, on a plain background, in the approved style.
- Characters: four T-pose views (front, left, back, right) with identical framing, then `tripo_multiview_to_model`. The wanderer came out facing the X axis, so turn the model 90° on import. Rig only after the model is approved.

## 9. André's laptop

- The laptop session sees none of this thread. Brief it with everything: paths, limits, what not to touch, push rules. While it runs, the folder tools are off.
- Brief the laptop in batches while the pictures are being drawn. Each new brief reaches the running session ("queue it after the earlier batches"), so Tripo makes models while Astra draws the next pictures. Commit each batch of input pictures to the working branch; the laptop fetches them read-only and takes them out with `git archive`.
- Standing limits: write only in `C:\Users\istnu\Desktop\tripo-hearthfield`; `OrtheaNew-current` is read and fetch only; never touch the old `OrtheaNew` copy or save a Unity scene; push only to approved side branches, never forced.

## 10. Token checklist for the next zone

1. Map at true scale with the viewpoints and the asset list (counts and sizes), and the gameplay numbers agreed in one set of questions.
2. Style sheet, target picture and sample props approved by André before round 1.
3. Image-model textures and Tripo models from the first rounds.
4. Fixed judge prompt, short numbered verdicts, the same camera every round.
5. Low-sample region renders between judged frames.
6. Large files read by `grep -n` and line ranges, never whole.
7. Browser captures batched into one call per image, with the tools in `art/tools/astra/`.
8. A different approach after three flat rounds.
