# Server cost test

This is test 1 from the feasibility report ("Making the huge world feasible"): what do today's rules cost when zones are full size (4 km × 4 km, 16 km²) and full of creatures? The tool only measures. It changes no game rules.

- Tool: `server/tools/Orthea.Bench`
- Results of the full run that this page quotes: [server-cost-test-results.md](server-cost-test-results.md) (4-core cloud machine, Xeon 2.1 GHz, .NET 8, one thread for the simulation, as in the realm server's tick loop)

## How to run it

```
cd server
dotnet build -c Release tools/Orthea.Bench
dotnet run -c Release --no-build --project tools/Orthea.Bench -- full --out results.md
```

`full` takes about 8 minutes; `quick` takes about 1.5 minutes and runs fewer rows. Building the bench also rebuilds `Orthea.Sim` and `Orthea.Protocol` into `client/Assets/Plugins/Orthea/`. Those DLL bytes differ between machines, so if the sources did not change, restore them with `git checkout -- client/Assets/Plugins/Orthea/` before committing.

What it does:

1. One awake zone at 0 to 400 creatures per km², 5 or 20 bot players.
2. A player's wake set: six awake zones (own zone and five neighbours), including the cost of waking them and putting them back to sleep.
3. A continent: 64 zones held awake with 300 bots (players cannot leave the Frozen Ford strip yet, so holds stand in for players spread over the land). Bots only walking, then half of them attacking, then one zone falling asleep and waking, and one save converted to text with the server's own JSON options.
4. Snapshots through the real `RealmHost` to real LiteNetLib clients on the same machine; then the same players with 60 more zones awake out of sight; then one client behind a relay that delays every datagram by half a round trip each way.
5. All 257 zones asleep under the hourly cohort model.
6. Processor cores for all the surface land, using the measured cost per creature step.

In results 1 to 3, each timed row is the one run, out of three, whose mean step was in the middle. The network rows (results 4) and the sleeping world (results 5) are single runs, and so are single events such as one zone falling asleep. Bytes, entity counts and allocations are exact and repeat from run to run; the number of full garbage collections does not. Step times vary by 10 to 25% between runs on a shared cloud machine, and a difference between two timings varies more: a repeat of the full run on the same machine, which may have been busier, gave 48.8 instead of 24.8 ms for the attack search at 200 per km² and 0.61 instead of 1.06 ms per player for the 64-zone snapshots (results 4b). Bot attacks are spread over the 0.8 s cooldown, as real players' would be. Creature densities count the whole 16 km² of each zone; the feasibility report counts land only, so 100 per km² here is about 125 to 160 per km² of land.

## What we learned

### 1. Today's creatures are cheap to step

One creature step (wandering, as every creature does today) costs about **0.13 µs** in one zone and **0.14 to 0.18 µs** on a 64-zone continent (results 1 and 3a). All the surface land at 50 to 200 creatures per km² of land therefore needs **0.3 to 2 processor cores** if every zone is awake, against about 26 to 130 cores at the feasibility report's guessed 10 µs (results 6). About half of today's cost is avoidable overhead: the garbage described under "Garbage every step" below, and four lookups by text key per creature (the awake check at `WorldSimulation.cs:108`, the zone twice and the species at 204-205). In the review, a copy without the garbage measured about 0.14 µs against 0.20 µs at 200 per km², and a lean loop doing the same arithmetic 0.07 to 0.09 µs.

The report set its own test for question 3 (look at a resting creature only when its plan ends or something comes within its senses, if the world ends up exactly the same): "If today's simple rule turns out cheap enough, the many-clocks idea is not needed." For today's wandering creatures it is cheap enough. The question stays open until creatures with senses and plans exist and can be measured, and until a monthly budget says what cheap enough is.

Two notes for when senses are written:

- **Senses need a spatial index first.** Today's only sense, the exceptional creature's search for a player within 25 m (`WorldSimulation.cs:211-215`), looks through every character. When the review gave it to every creature, 3,200 creatures with 300 players cost about 1.9 µs per creature step against 0.36 µs for wandering in the same test. Written that way, senses would make question 3 look needed for the wrong reason.
- **A continent can use more than one core.** In today's step an ordinary creature reads only itself, its zone and randomness keyed to itself, and writes only its own position, so ordinary creatures can be stepped in parallel, zone by zone. Players and exceptional creatures would stay on one thread: an exceptional creature that kills a player respawns them, which changes which zones are awake (`WorldSimulation.cs:225`, `243-252`) and adds and removes creatures in the shared list. The build plan says one server process per continent, which does not limit it to one thread.

### 2. Sending the world to players is the first wall

Every player gets a full snapshot 10 times a second with every creature in their own zone and its neighbours (`RealmHost.BroadcastSnapshots`). A creature costs about 34 bytes, half of it text (id and species name).

| Creatures per km² | Visible zones | Snapshot (KiB) | Per player |
| ---: | ---: | ---: | ---: |
| 25 | 6 | 79 | 0.8 MB/s (6.5 Mbit/s) |
| 50 | 6 | 159 | 1.6 MB/s (13 Mbit/s) |
| 200 | 6 | 646 | 6.6 MB/s (53 Mbit/s) |

An inner zone on a six-neighbour map shows seven zones, so a player there gets about 17% more. The number of neighbours is not capped: a player is sent every zone the map declares as a neighbour (`RealmHost.cs:61`). Five separate limits follow:

- **Distance.** A snapshot bigger than one packet goes over LiteNetLib's reliable ordered channel in about 1 KB pieces, and only 64 pieces may be in flight per player. Throughput therefore falls as the round trip grows: about 600 KB/s at 100 ms. Through the delay relay (results 4c), at 50 per km² only 87% of snapshots arrived at a 30 ms round trip and 37% at 100 ms, and the player's newest picture was 1.5 s and 7 s old after 10 seconds, still growing. At 25 per km² and 100 ms, 73% arrived and the view was 3 s behind. So at a 100 ms round trip today's sending keeps up only to about **15 to 20 creatures per km²** in view, and at 30 ms to about 40. At 200 per km² even clients on the same machine got only 63% (results 4a). The relay only delays, with no loss, jitter or bandwidth limit, so these are best cases: on a real link a lost piece is resent and holds up everything behind it.
- **Server time.** Building snapshots costs about 0.6 ms per player per step at 50 per km² with six zones (results 4a). Each snapshot also scans every awake creature on the server, not just the visible ones (`RealmHost.cs:81`), so with 64 zones awake it was about 1.1 ms per player per step in this run (results 4b, 0.32 against 1.06 ms, for players in a corner zone who see four zones). For 300 players on a 64-zone continent at 50 per km² that is about **320 ms per step**; the repeat run gave 180 ms, and the review measured about 340 ms for players who see six zones. That is four to seven times the 50 ms budget, and it all lands on every other step, because snapshots go at 10 Hz, so those steps carry twice that.
- **The send thread.** LiteNetLib queues the pieces on the calling thread but sends them on its own single logic thread, which the bench does not time. A rough check in the review put it at about 0.9 ms per 159 KiB snapshot on loopback, so for 300 players at 50 per km² that one thread would need nearly 3 s every second. Spreading the tick over cores does not lift this limit.
- **Upload.** 300 players at 1.6 MB/s each is about **490 MB/s, or 3.9 Gbit/s** of payload (about 4 Gbit/s with packet headers, and about 4.7 Gbit/s if players see seven zones).
- **Privacy.** Every snapshot lists every awake zone on the server (`RealmHost.cs:71`), which tells a player where other players are. `docs/architecture.md` says hidden zones are never sent.

Delta compression (planned, `docs/architecture.md`) helps less than one would hope today: about 60% of creatures are moving at any moment, so most entities change in every snapshot. What would help most: build each player's snapshot from the creatures of their visible zones only (an index per zone); send far creatures less often and near ones first (priority); keep big snapshots off the reliable ordered channel so an old picture never holds up a new one; send ids and species as numbers; and stop listing awake zones the player cannot see.

Sending less is a code fix the design already asks for, not a design change. The design document separates activation from what is sent: "The client still renders and receives only relevant, permitted information. Whole-zone server activity does not reveal every creature, resource or inscription to everyone" ("What fully active means"), and "Maintain relevance lists rather than checking every object against every player repeatedly" ("Network only useful and permitted information"). Sending the own zone and its neighbours in full is how the spike implements "Players receive only what they may see" (`docs/architecture.md`). What a player may perceive, and how far, is a game rule; where the design leaves that open, it is André's decision.

### 3. Three pieces of placeholder code that slow a full continent

All three run on the tick thread. Putting a zone to sleep and saving freeze the whole continent while they run; the attack search instead adds a steady load to every step.

| | 25 per km² | 50 | 100 | 200 |
| --- | ---: | ---: | ---: | ---: |
| One zone that woke last falls asleep | 33 ms | 169 ms | 673 ms | 2.6 s |
| One zone that woke early falls asleep | 3 ms | 10 ms | 37 ms | 229 ms |
| Converting the save to text (size) | 32 ms (5.8 MB) | 68 ms (11.5 MB) | 156 ms (23 MB) | 269 ms (46 MB) |
| Attack search, 150 attacking players (added per step) | 2.7 ms | 5.0 ms | 11.2 ms | 24.8 ms |

- **A zone falling asleep.** `PopulationService.Demote` removes each returning creature with `List.Remove` (`PopulationService.cs:44`), which searches the list of every awake creature, so the cost is (creatures in that zone) × (all creatures awake). Zones that fall asleep usually woke recently, and their creatures sit at the end of the list, which is the slow case. One crossing on a six-neighbour map can put up to three zones to sleep in the same step; the review measured 2.2 s for such a crossing at 100 per km². Fix: remove them in one pass (`RemoveAll`) and look cohorts up by zone instead of scanning all of them (`CohortFor`, the second quadratic term), with a test that totals are kept. The review measured the one-pass removal at about 20 ms for one zone at 200 per km², and about 10 ms with the cohort lookup fixed as well (12 ms for a three-zone crossing at 100 per km²).
- **Saving.** `GameServer` saves every 10 s on the tick thread (`GameServer.cs:38`), converting the whole world, every awake creature included, to one JSON text and then writing it. The table times only the conversion, so the stall is longer. On load the saved individuals are folded back into counts anyway, so saving the counts plus what has changed, away from the tick thread, would remove the stall and shrink the writes. That is new saving code, not a small patch.
- **Attack search.** `WorldSimulation.TryAttack` looks through every creature and every character on the server for each attack (`WorldSimulation.cs:152-160`). With attacks spread over the cooldown this is a steady cost, not a spike, but at 200 per km² it takes the continent from 74% to 123% of the budget (results 3a and 3b). Fix: look only at the attacker's zone, or a grid of nearby cells.

### 4. Things that grow

- **Work that grows with uptime and sign-ups, not players online.** Every snapshot filters the whole event history (`RealmHost.cs:93`), and nothing trims it. Each snapshot finds the player by scanning every stored character (`WorldSimulation.Find`, called at `RealmHost.cs:57`), and every step and attack scans all characters. A fresh 12-second bench cannot see this, and it is not small. In the review, the 257-zone test world built up about 8,600 history events in one real day, and the news filter then cost about 30 to 50 ms per step for 300 players; with 20,000 stored characters, finding 300 players cost about 37 ms per step. Either alone takes most of the 50 ms budget. Fix: keep news per zone and trim it, and look characters up by id.
- **Restart.** The review loaded saves with 51,200 and 102,400 creatures in 0.26 s and 0.5 s, plus 0.5 s and 1.6 s to fold the creatures back into counts. Totals were kept. The fold uses the same `List.Remove` pattern as a zone falling asleep, so it grows with the square of the saved creatures: a repeat at 204,800 took 0.7 s plus 5.2 s. Saving counts instead of individuals removes it.
- **Garbage every step.** Each step allocates about 52 bytes per awake creature: the list of awake creatures built every step (`WorldSimulation.cs:108`, about 20 bytes) and a closure object that `StepCreature` creates for every creature because the hunting lambda for exceptional creatures captures `creature` and `zone` (about 32 bytes). On a continent at 200 per km² that is about 10.8 MB (10,507 KiB) per step and 13 full collections in 200 steps; the steps that start one take 56 ms on average against 36 ms (results 3a). Fix: reuse one list, and move the hunt into its own method.
- **Memory per creature.** About 270 bytes per awake creature, of which about 110 bytes are an empty scar list and an empty grudge dictionary every ordinary creature carries. A continent at 200 per km² holds 54 MB of creatures; the whole process peaked at about 0.5 GB in the review. Memory is not a limit.

### 5. What is cheap

- **The sleeping world.** All 257 zones asleep: one game hour of the hourly model costs about 3.3 to 3.6 ms, and an ordinary step with nothing awake 0.02 to 0.03 ms (results 5). At one game hour per real minute this is nothing.
- **Waking.** Six zones at 200 per km² wake in about 2 ms; one zone on a continent in under 1 ms (results 2 and 3c).

## What this test does not tell us

- **The monthly bill.** It measures processor time and today's sending, not money. The bill is likely set by upload traffic once the snapshot fixes exist, and by database writes from saving, unless creatures with senses and plans turn out dear. Both need the new snapshots and saving tested over real connections.
- **Real creature behaviour.** Today's creatures only wander. Creatures with senses and plans will cost more per step, and that number, with a monthly budget, decides question 3.
- **Real players moving about.** All bots stay in the Frozen Ford strip, so holds stand in for players spread over a continent. How often zones fall asleep (crossings, logouts after the 30 s body rule, deaths) is not measured, only what it costs.
- **Real connections.** All network rows ran on one machine. The far player sat behind a relay that only delays, and the other clients shared the server's four cores. Loss, jitter and a real network card are not measured.
- **Continent size.** The 64 zones are an assumption (a quarter of the 257). A larger continent on one process scales the per-step costs up in proportion.
