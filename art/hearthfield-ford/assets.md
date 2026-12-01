# Hearthfield Ford: asset list (summer look)

Draft of 1 December 2026, made under the map-first rule in `CLAUDE.md`. The look is the summer target in `/mnt/project-files/hearthfield-ford/art-direction/summer/`, waiting for André's approval. The zone map is `/mnt/project-files/hearthfield-ford/map/` (draft-map.png, draft-design.md, draft-layers.json); this list comes from that map and from today's built core, not from the pictures.

How to use it:

- Sizes are real metres. Footprints of buildings are today's built footprints (measured from the exported meshes), so the summer buildings drop into the same plots without moving paths, doors or colliders.
- Scale every image-to-3D model to the size here when importing. Never scale by eye.
- The wanderer (1.8 m) stays in every zone scene as the size check.
- Counts are rough. Update this file when the map or a picture changes something.

## 1. Summer changes to the zone map

The places, routes and edges of the draft map stay. What changes is what they are made of:

| Map area | Winter draft | Summer version |
|---|---|---|
| Whole zone | snow, ice, spruce | green grass, wild flowers, mixed oak, birch, ash and pine; dark old pines only towards Oldroot Edge in the south |
| Village (Hearthfield) | log hall, longhouse, rune stone | thatched half-timbered cottages and a two-storey inn; plain mossy standing stones with no carvings |
| The Moss (north-west) | frozen fen | open summer fen: cotton grass, bog pools, peat cuttings; the esker road stays |
| Hearthfield Benches (north-east) | farms under snow | wheat and barley fields, orchards, hay meadows, a scarecrow, sheep at the Shieling |
| Millbeck (east) | farm and mill | the design document's mill with a waterwheel, fields round it |
| Ice Ford and Ice Ford Post | crossing on ice | a shallow summer ford with stepping stones; the name is André's to choose |
| Frozen Falls, Bride's Veil | ice falls | waterfalls |
| South road and tracks | sled road, sledge tracks | cart road and cart tracks |

Walking speed is now 5 m/s (André's answer), not the draft's 6 m/s. The crossings become 11.6 minutes west to east and 12.8 minutes north to south, still over the 8-minute minimum.

## 2. Viewpoints and what they cover

| Viewpoint | Where (art metres) | Sees |
|---|---|---|
| B (summer target) | eye (12.2, 21.0, 3.9), looking to (17.5, 50.0), 24 mm | lake, jetty, standing stones, lantern, path, cottages, inn, woodpile, cart, gardens |
| Hero (A) | eye (0.7, -4.3, 2.8) | ford, damaged bridge, village bank |
| C | 250 m over Beacon Knoll, looking north-north-west | village, ford, the Moss, farms from above |

Not covered by any summer picture yet: smithy, market stalls, watch tower, well, guard yard, storehouse, damaged bridge, outer post, mill. Each needs a sample picture in the summer style before it is modelled.

## 3. Village buildings (unique pieces)

| Piece | Replaces today's | Footprint (m) | Height (m) | Count | Models |
|---|---|---|---|---|---|
| Inn: two storeys, thatched, stone base, covered porch, steps | Hall and HallWing | L-shaped: 9.7 x 10.4 main block, 6.2 x 10.5 wing at a right angle | 9 | 1 | 1 |
| Long cottage | LongHouse | 6.5 x 12.8 | 6.5 | 1 | 1 |
| Cottage (the sample prop) | BackHouse, PoolHouse | 6 x 8 to 10.5 | 6 | 2 | 1 |
| Small cottage or fisher's hut | PoolHut, Croft | 5.3 x 6 | 5.2 | 2 | 1 |
| Barn or storehouse | StoreHouse | 7.6 x 6.6 | 5.5 | 1 | 1 |
| Smithy: open forge shelter under thatch | Smithy | 6.6 x 7 | 6 | 1 | 1 |
| Watch tower, timber | WatchTower | 4.2 x 3.3 | 9 | 1 | 1 |
| Well with a small roof | Well | 3.2 x 3.2 | 4 | 1 | 1 |
| Market stall with cloth awning | Stall x3 | 3.5 x 3.5 | 3.1 | 3 | 1, awning colours vary |
| Damaged ford bridge, stone and timber | BrokenBridge | 9.4 x 10.5 | 4 | 1 | 1 |
| Outer post shelter | OuterShelter | 3.7 x 3.7 | 3 | 1 | 1 |
| Guard yard | BarracksYard | 8.2 x 8.5 | 3.6 | 1 | built from fence and gate pieces |
| Mill with waterwheel (Millbeck, outside the core) | new | about 10 x 7, wheel 4 m across | 8 | 1 | 1 |

## 4. Repeated props

| Prop | Size (m) | Count | Models |
|---|---|---|---|
| Lantern post with iron lantern | 2.6 tall, lamp at 2.2 | 10 | 1 |
| Standing stone, plain and mossy | 1.6 to 2.2 tall | 2 at the arrival, 9 at the Stone Ring | 2 |
| Jetty section | 2 long, 1.2 wide | 8 | 1 |
| Woodpile under a small thatched roof | 2.8 x 1.2, 2.2 tall | 2 | 1 |
| Chopping block with axe | 0.5 across, 0.5 tall | 2 | 1 |
| Handcart (the sample prop) | 2.2 x 1.1, wheels 0.9 | 2 | 1 |
| Barrel | 0.9 tall, 0.6 across | 12 | 1 |
| Crate | 0.6 | 10 | 1 |
| Flower pot | 0.4 | 12 | 1 |
| Dry-stone wall section | 2 long, 0.9 tall, 0.6 thick | 60 | 2 (straight, end) |
| Post-and-rail fence section | 2 long, 1.1 tall | 60 | 1 |
| Vegetable bed | 2 x 1 | 8 | 1 |
| Bench | 1.6 long | 4 | 1 |
| Signpost | 2.4 tall | 4 | 1 |
| Hay bale | 1.2 x 0.8 | 10 | 1 |
| Scarecrow | 2 tall | 2 | 1 |
| Smithy set: anvil, forge, bellows, quench trough, tool rack | anvil 0.8, trough 1.2 long | 1 each | 5 |
| Market goods: apple baskets, cloth bolts, pots | 0.3 to 0.6 | 15 | 3 |

## 5. Nature

Trees are not image-to-3D models (too many triangles for 100,000 trees). They stay procedural, with painted bark and leaf cards in the summer palette and LODs as today.

| Kind | Size (m) | Where |
|---|---|---|
| Oak | 12 to 16 tall, crown 10 to 12 | village, meadows |
| Apple | 4 to 5 tall | orchards on the Benches, cottage gardens |
| Birch and ash | 10 to 14 tall | valley sides |
| Old pine | 18 to 25 tall | towards Oldroot Edge |
| Bushes | 1 to 1.5 | everywhere, about 100 in the core |
| Reeds and cattails | 1.2 to 1.6 | lake and river edges |
| Sunflowers | 1.8 | cottage gardens, 6 clumps |
| Wheat and barley | 1 tall | fields on the Benches and at Millbeck |

## 6. Characters

| Who | Height (m) | Models |
|---|---|---|
| Wanderer (player, size reference) | 1.8 | 1, four T-pose views |
| Villagers: woman with basket, man with crate, farmer with scythe, smith | 1.65 to 1.8 | 3 or 4 |

## 7. First round of models

Viewpoint B and the walkable core need about 12 buildings, 25 props and 4 characters: roughly 40 Tripo models at about 3 minutes each, two hours of laptop time. Buildings and props that no summer picture shows yet get a sample picture first.
