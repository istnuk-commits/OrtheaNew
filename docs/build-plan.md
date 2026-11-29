# New Orthea: build plan for the first playable

*Agreed with André on 28 November 2026 (see section 6) · based on "MMORPG Systems Design", consolidated edition 49*

## In short

- **Engine:** Unity 6 for the client. The server is a separate headless .NET program built on a shared C# simulation core, with PostgreSQL storing the persistent world. The Unity engine does not run the world itself.
- **First playable:** "The Frozen Ford". It has four connected zones, humans, Trolls and Skeletons, one gather, smelt, forge and repair chain, one storm that creates an opportunity on its own, and one creature that remembers you. Two rival clans compete for what the storm uncovers. It is built for 2 to 16 players at once.
- **Before anyone writes code:** André needs to make six decisions (see the last section). The two biggest are how large one world is meant to be and how the "dark Nordic fairytale" mood fits with the art direction in the document, which is currently bright.

---

## 1. What the design document asks of the technology

The document describes a large world, but the parts that drive the engineering are few and clear:

1. **One authoritative shared world that keeps running.** Every occupied zone and its direct neighbours run a full simulation. Zones nobody is in keep changing through a simpler regional model (ch. 28 "Bounded simulation", ch. 30).
2. **Persistence comes first.** Creatures, deposits, items and their histories must never be duplicated or lost when a zone wakes up, goes to sleep or a server crashes (ch. 30 "Lost or duplicated rewards").
3. **Readable action combat.** Attacks have preparation, commitment, contact and recovery, plus stamina and balance, and the server is meant to run at about 20 to 30 updates per second (ch. 10, ch. 30).
4. **Generated content stored as data.** Generated events, delves and weather are saved as committed specifications with a generator version. They are not re-rolled from a seed (ch. 30 "Generator updates").
5. **PC, stylized art, long views.** Vistas up to 34 km wide in the Great Descent (ch. 29, ch. 30).

Points 1, 2 and 4 matter far more than which renderer we use. **The world simulation has to live outside the game engine**, as an ordinary server program that owns the truth. The client only shows it.

## 2. Engine and networking recommendation

### Recommendation

| Layer | Choice | Why |
|---|---|---|
| Client | **Unity 6, URP**, PC first | André is happy with Unity. URP suits the stylized, painted look. C# is shared with the server, there is a large asset ecosystem, and iteration is quick for a small team. |
| Simulation core | **Plain C# library (.NET 8+) with no Unity dependency** | The same rules code runs on the server (authoritative) and in the client (prediction and UI previews). It can be tested headlessly with fixed seeds, which is what ch. 30's correctness tests require. |
| Game server | **Headless .NET process**, one per realm at first, divided into modules as ch. 30 recommends | It controls zone activation, cohorts, scheduled regional work and the authority versioning described in the document. We can split it across machines later, once measurements show a need. |
| Transport | UDP with reliable and unreliable channels (for example LiteNetLib), with our own snapshot and interest system | Interest management (who is allowed to see what) is part of the game's rules, because scrying, concealment and hidden loot depend on it. Owning that layer is simpler than bending a general-purpose netcode package to fit. |
| Persistence | **PostgreSQL**. Transactions cover every consequential change, such as harvests, trades, kills, claims and evolutions. Zone state is snapshotted in between. | This gives the "durable identities, atomic state changes, retry-safe operations" the document asks for. It is boring and dependable. |
| Background jobs | Run in the server process at first, with a job table in Postgres | Generation, regional simulation ticks and scheduled consequences. |

### Why not the alternatives

- **Unity Netcode for GameObjects or Entities as the server.** These are built for sessions where the engine is the simulation. Orthea needs a persistent world with sleeping zones, cohorts and durable transactions, and that would mean fighting the framework.
- **Unreal Engine 5 with dedicated servers.** The document cites UE5's World Partition, large-world coordinates and Replication Graph, and those are real strengths for the 34 km vistas. However, running every creature in every active zone as engine actors is heavy, C++ slows a small team down, and we would still need a separate persistence and regional-simulation layer. Unreal is worth reconsidering only if the team gains strong Unreal developers and the vistas become the main risk.
- **Godot.** It is fine for the client, but its large-world streaming and asset ecosystem are weaker for this scope. It has no advantage over Unity here.
- **SpacetimeDB** (a database and server in one, with C# modules and a Unity SDK, used by BitCraft) is a serious option for the persistence and world layer. It deserves a one-week spike in Milestone 0, compared against the Postgres design, before we commit. The concern is fast-ticking action combat inside it.

### Known technical risks, and how the first playable addresses them

- **Large coordinates in Unity.** Each zone uses local coordinates and the client uses a floating origin. That is enough for the slice. The 34 km Descent test comes later (Milestone 5).
- **Whole-zone activation cost.** It is cheap with four zones. The plan keeps the rule exactly as the document states it, so we measure its real cost early and don't discover it late.

## 3. The first playable: "The Frozen Ford"

**Goal:** a group of friends can log in and see that the world is shared, that it changes by itself, that it remembers them, and that cooperating or competing over what it produces is fun. Everything else in the document waits.

### The place

Four connected zones, which is the minimum ch. 30 asks for to test activation by neighbouring zones. They are a small, scaled-down cut of the Hearthfield and Oldroot Verge start areas:

1. **Hearthfield Ford.** A human-only village whose guards attack monsters, with a public smithy, a damaged bridge and NPC traders. Sanctuary (no PvP), but the guards still defend it.
2. **Oldroot Edge.** A dark forest where monster players begin, with a Troll origin site, a Skeleton barrow and a monster-only trading post whose guards attack humans. Level 1.
3. **Blackmere.** A cold lake with a fish cohort and reed beds. Level 2.
4. **The Rimeback Ridge.** Iron deposits, and the place where storms strike. **Free-for-all, the clan contest zone.** A deeper hollow inside it drops one carried item on death, to test loot levels.

Adjacency in a straight line (1–2–3–4) lets us prove that being present in zone 1 wakes zones 1 and 2 but not 3, and that zone 4 still changes while nobody is nearby.

### What the player can do

| System | First playable scope | Left out |
|---|---|---|
| Characters | Humans, **Trolls** and **Skeletons** (both can take professions; trolls and draugr-like dead fit the Nordic tone). 140 or 180 regular points and basic racial weaknesses. | The other 10 races and all evolutions |
| Combat | Two weapon families with different contact profiles, sword (slash or pierce) and hammer (impact). Stamina, block, balance and stagger. | Magic, techniques beyond 3 to 4 per weapon, aerial and underwater combat |
| Crafting loop | Mine ore, smelt a bloom, forge a blade or tool, use it, wear it down, repair it. Material quality varies by batch. Two professions: Mining and Smithing. | The other 17 professions, enchanting and alchemy |
| Co-op | Parties, shared kills, shared loot under one simple loot mode, and a two-person smelting job | Commissions, contracts, expeditions |
| **Rival clans** | Create a clan that can mix humans and monsters, invite members and name ranks. Clanmates cannot harm each other. Clans can **stake a claim on a storm-exposed seam** on the Ridge for a limited time. Rival clans can contest it with open PvP and no loot loss. The claim is marked on the ground and recorded. | Land ownership, sieges, clan wars outside the Ridge |
| Emergent world | **One storm family.** It builds over the Ridge, strikes, and exposes a temporary infused seam with better ore. Lake fish and Ridge wolves are cohorts that grow, migrate and get depleted whether or not anyone is watching. | Rifts, Fading Delves, other weather |
| Remembering enemy | **One exceptional creature**, a Ridge troll-wolf or a draugr-like Marrow Stalker. It survives fights, gains scars and preferences, remembers who wounded it, and grows stronger in the regional simulation. | General creature evolution |
| Persistence | Everything survives a server restart. Logging out leaves your body in the world for 30 seconds, which is a proposed placeholder rule. | The full logout and recovery specification |
| Art | Greybox everywhere, plus **one finished mood scene** (the ford at dusk in winter) to agree on the dark Nordic fairytale look | Final art |

### What counts as done

- Four players can play a 45-minute session: mine, forge, fight the remembered creature together, and contest a storm seam against a rival clan.
- After a server restart nothing is lost or duplicated. That covers fish counts, ore, items and the creature's scars.
- When players come back after the server has run for 24 hours without them, the lake, the wolves and the creature have visibly changed, and the change has an explanation.
- Measured server time per tick and network bytes per player for 16 bots, as the first real numbers.

## 4. Milestones after the first playable

Each stage maps to the document's own prototype sequence (ch. 30, stages 1 to 7). The durations assume **one or two developers working with AI assistance**. They are guesses until the team is known.

| # | Milestone | What it proves | Rough size |
|---|---|---|---|
| 0 | **Technical spike.** Server, client and database skeleton, synchronised movement, four greybox zones, activation, restart. SpacetimeDB compared against Postgres. | The architecture holds | 3–4 weeks |
| 1 | **The Frozen Ford** (the first playable above) | The core fantasy is fun | 2–3 months |
| 2 | **Living watershed.** Longer unattended runs, regional encounter resolution, failure and restart tests, bots | Stages 1 and 4 of the document | 1–2 months |
| 3 | **First temporary adventure.** One Fading Delve and one sealed rift, with complete closure | Stage 3 (stage 2, the glyph subset, is dropped) | 2–3 months |
| 4 | **Breadth.** Magic spheres and spellcasting, 2 to 3 more races with first evolutions, 4 to 6 more professions, companions, player buildings | The development order in ch. 28 | 4–6 months |
| 5 | **Scale and vista.** Load tests at 25, 50, 100 and 200 players plus the world-coverage test; a 34 km Descent vista | Stages 5 and 6 | 2 months |
| 6 | **Closed alpha.** The Merevale continent, sustained economy and operations tooling | Stage 7 | open |

## 5. Gaps and contradictions in the design document that affect building

1. **Tone does not match the brief.** The project calls for a *dark Nordic fairytale*. The document's art direction cites Guild Wars 2, Sea of Thieves, World of Warcraft, Palia and Journey, which are bright and approachable, and the word "Nordic" or any folklore reference appears nowhere in its 15,000 lines. Names such as Hearthfield and Merevale read as generic English fantasy. This needs a decision before any art is made.
2. **Rival clans are not designed.** "Guild" appears only in passing, for heraldry, courtyards and a line saying that guild wars cannot override regional PvP levels, and there is no clan system. Player conflict in the document is organised around **human versus monster categories** and six regional PvP levels, while factions are NPC organisations. The first playable proposes a minimal clan claim and contest, but the real rules (membership, territory, war declarations, how clans relate to the human and monster divide) still have to be written.
3. **Logout and disconnection are undefined.** The document marks this as its own top priority. Combat, zone activation and PvP all depend on it. The first playable uses a placeholder rule.
4. **No three-dimensional zone adjacency register exists.** The rules for which neighbours wake depend on it. The first playable defines its own four-zone graph.
5. **No targets for population, hardware or budget.** Ch. 30 says this openly. The architecture differs a great deal between 100 players per world and 10,000.
6. **Mandated cost scaling.** The document requires budgeting for all 257 zones running fully at once. That is a legitimate design choice, but it makes server cost grow with how spread out players are, not how many there are. It deserves a deliberate yes once Milestone 5 measures it.
7. **The numbers are placeholders.** Attribute curves, technique costs, prices and timings are explicitly illustrative. We will use placeholder values in the slice and tune them through play.
8. **Size of the specification compared with the team.** The document has 257 zones, 19 professions and 12 races with 14 forms each. Without a large team, the plan has to grow outward from one region, which matches what the document itself recommends.

## 6. Decisions (answered by André, 28 November 2026)

1. **World size:** at least **300 concurrent players per continent**. The plan is one server process per continent to start, with load tests in Milestone 5 at 300 or more players spread over the continent's zones.
2. **Tone:** the art direction is **re-anchored to a dark Nordic fairytale look**. That means winter light, deep forests, trolls and the restless dead, in the spirit of Scandinavian folk illustration, while keeping the readability rules from ch. 29. Place names will get a Nordic pass. The first mood scene in the first playable is where the look gets agreed.
3. **Clans:** clans and guilds **can mix humans and monsters**. Cities stay segregated: monsters are attacked by the guards in human-only cities, and humans are attacked in monster-only settlements.
4. **Six PvP levels for zones**, from safest to most dangerous:
   - **Sanctuary:** no PvP at all.
   - **Human versus monster:** only cross-category combat.
   - **Civic law:** every pairing can fight, but unlawful attacks by one human on another carry penalties with the named local authority, such as lost reputation. Attacking a monster carries no penalty. This is the document's Level 2, used on established roads and around production centres.
   - **Free-for-all:** anyone can attack anyone, and nothing drops.
   - **Some loot drop:** one carried item drops on death.
   - **Heavy loot drop:** more items drop on death. The document's limit is two.
   
   This matches the document's six levels, 0 to 5. André confirmed that Level 2, civic law, stays.
5. **First races:** **Trolls and Skeletons**. The other ten come later.
6. **Team and time:** the work is done by Claude and other AI models, and time is not a constraint. The durations in section 4 are only relative sizes.
7. **Engine:** a Unity client with a separate C# server, as recommended.
8. **No ancient glyphs (decided 29 November 2026).** The ancient glyph system is removed from the game: no 3,500-glyph vocabulary, no rare player-found inscriptions that trigger events, and no Ancient Runology skill. Do not build anything from the design document's glyph chapters (ch. 20 "Ancient runes and event discovery", "Rare glyph discoveries and Descent depth", "Investigating and testing ancient glyphs", ch. 30 "Make the glyph language executable and bounded"), and ignore glyph references in other chapters. Events, delves, rifts and creature changes still happen, through their ordinary chance and cause rules. The background generator builds content from **hidden internal recipes** that players never see. Nothing in the game is called a glyph (André, 29 November 2026).

### Rules this implies (my proposals, open to change)

- Clanmates never harm each other, even where their human and monster categories would otherwise allow it.
- In human-versus-monster zones, a mixed clan's human and monster members fight together against outsiders of the other category.
- Being in a clan never gets a monster into a human-only city, or a human into a monster-only settlement.

## 7. Next steps

1. André creates an empty GitHub repository (for example `new-orthea`) and tells Claude.
2. Milestone 0, the technical spike: shared C# simulation core, headless server, PostgreSQL schema, four greybox zones with activation and restart, and a Unity client project that connects and moves.
3. Unity builds and play tests run on André's computer, because Unity can't run in Claude's cloud workspace. The server and the simulation tests can run in either place.
