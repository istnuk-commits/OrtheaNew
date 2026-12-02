# Summer pieces painted by Astra, for image-to-3D models

Each picture shows one piece of Hearthfield Ford's summer look on a plain light grey background. Astra (GPT-6.2 Astra Light in ChatGPT, Work mode) painted them in the same chat as the approved target picture, so they keep its look. The target and the style sheet are in the project's shared folder, `hearthfield-ford/art-direction/`.

They are the inputs for Tripo's image-to-3D models, made on André's laptop. The finished FBX files go to the side branch `claude/tripo-models` under `summer/`, not to this branch.

Sizes come from `art/hearthfield-ford/assets.md`. Tripo's models come out at an arbitrary scale: scale each one to its size here when importing, never by eye.

| Picture | Piece | Real size (m) | Tripo face limit |
|---|---|---|---|
| `inn.png` | two-storey inn with a covered porch and steps | main block 9.7 x 10.4, 9 tall | 30,000 |
| `cottage.png` | cottage (today's BackHouse and PoolHouse plots) | 6 x 8 to 10.5, 6 tall | 20,000 |
| `fisher_cottage.png` | small fisher's cottage (PoolHut and Croft plots) | 5.3 x 6, 5.2 tall | 15,000 |
| `handcart.png` | handcart | 2.2 x 1.1, wheels 0.9 across | 8,000 |
| `lantern_post.png` | lantern post with a hanging iron lantern | 2.6 tall, lantern at 2.2 | 6,000 |
| `standing_stone.png` | plain mossy standing stone (two at the arrival, nine at the Stone Ring) | 1.6 to 2.2 tall | 6,000 |
| `jetty_section.png` | jetty section (planks across, posts reaching into the water) | 2 long, 1.2 wide | 6,000 |
| `woodpile.png` | woodpile shelter with a thatched roof | 2.8 x 1.2, 2.2 tall | 15,000 |
| `chopping_block.png` | chopping block with an axe and split logs | 0.5 across, 0.5 tall | 8,000 |
| `barrel.png` | barrel | 0.9 tall, 0.6 across | 6,000 |
| `wall_section.png` | dry-stone wall section, ends cut flat for joining | 2 long, 0.9 tall, 0.6 thick | 8,000 |
| `fence_section.png` | post-and-rail fence section | 2 long, 1.1 tall | 6,000 |
| `wanderer_tpose_front.png`, `_left.png`, `_back.png`, `_right.png` | the wanderer (player character) in a T-pose from four sides, for Tripo's multiview model and for rigging | 1.8 tall | 30,000 |

Each picture was put together from six screen captures of a 1254 x 1254 original.

The four T-pose views share one framing: each was scaled and shifted so the top of his hair is at y = 37 and his boot soles at y = 1200 (1,163 px from hair to soles), with his body axis in the same place. `left` shows his left side, so he faces the left edge of the picture; `right` shows his right side. The walking staff from the target picture is left out, so it can be a separate prop. The un-aligned originals are in the project's shared folder.
