# Objects painted by Astra, for image-to-3D models

Each picture shows one object of viewpoint B's target picture (`.dream-loop/b/target.png` is a paint-over of the
main view, village_approach) on a plain grey background, painted by Astra (GPT-6.2 Astra in ChatGPT) from that
target so the object keeps its look there. They are the inputs for Tripo's image-to-3D models. The finished GLB
files are kept on the side branch `claude/tripo-models`, not on this branch.

| Picture | Object in the village |
|---|---|
| `dragon_board.png` | a crossed, carved bargeboard of the hall gable, ending in a dragon head |
| `lantern.png` | the hexagonal iron lantern of the lamp posts and brackets |
| `runestone_tall.png`, `runestone_short.png` | the two rune stones on the lake shore |
| `sledge.png` | the sled in the woodshed yard |
| `chopping_block.png` | the chopping stump with its axe and chips |
| `woodpile.png` | the woodpile between two posts |
| `barrel.png` | the barrels by the house walls |
| `wanderer.png` | the wanderer standing on the path, in his natural pose |
| `wanderer_tpose_front.png`, `_left.png`, `_back.png`, `_right.png` | the wanderer in a T-pose from four sides, for Tripo's multiview model and for rigging |

The pictures were each put together from four screen captures of the 1254 x 1254 originals, scaled to 1000 x 1000.

The four T-pose views share one framing: each is the same 772 x 772 window cut from a 1254 x 1254 original, so the
figure has the same size and height in all four (head to boot soles about 700 px). `left` is seen from his left side,
so he faces the left edge; `right` is the mirror. In the side views the sword hangs straighter than in the front and
back views; Tripo takes the front and back as the stronger evidence.
