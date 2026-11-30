# Server cost test results

Machine: 4 logical processors, Intel(R) Xeon(R) Processor @ 2.10GHz, .NET 8.0.34, workstation GC, full run, 2026-11-29 18:32 UTC.
A zone is 4 km x 4 km (16 km²). The simulation runs 20 steps a second, so one step may take at most 50 ms.

How to read the numbers:

- Creatures per km² here count the whole 16 km² of every zone, water included. The feasibility report counts land only (2,600 to 3,300 km² of the 4,112 km² in 257 zones), so 100 per km² here is about 125 to 160 per km² of land.
- Counts, bytes, entities and memory allocated are exact and repeat from run to run. Step times vary by about 10 to 25% between runs on a shared cloud machine. Worst steps and single events (one zone falling asleep) are single samples and show only the order of size.
- Where a table says "run with the median mean step of 3", each row is the one run, out of 3, whose mean step was in the middle. Its other columns come from that same run.
- Bot players attack every 0.8 s with their cooldowns out of step with each other, as real players would be.

## 1. One awake zone, every creature stepped 20 times a second

Bot players stand in the zone and half of them attack. Each row is the run with the median mean step of 3, each run 600 steps.

| Creatures per km² | Creatures awake | Players | Mean step (ms) | 95th percentile (ms) | Worst step (ms) | Share of the 50 ms budget | Memory allocated per step (KB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 5 | 0.001 | 0.002 | 0.03 | 0.0% | 1 |
| 25 | 400 | 5 | 0.047 | 0.066 | 0.13 | 0.1% | 22 |
| 50 | 800 | 5 | 0.095 | 0.117 | 1.15 | 0.2% | 42 |
| 100 | 1,600 | 5 | 0.202 | 0.302 | 0.57 | 0.4% | 83 |
| 200 | 3,200 | 5 | 0.444 | 0.650 | 2.57 | 0.9% | 165 |
| 400 | 6,400 | 5 | 0.818 | 0.870 | 22.83 | 1.6% | 329 |
| 0 | 0 | 20 | 0.002 | 0.003 | 0.02 | 0.0% | 2 |
| 25 | 400 | 20 | 0.049 | 0.066 | 0.17 | 0.1% | 23 |
| 50 | 800 | 20 | 0.094 | 0.114 | 0.19 | 0.2% | 43 |
| 100 | 1,600 | 20 | 0.211 | 0.302 | 0.43 | 0.4% | 84 |
| 200 | 3,200 | 20 | 0.456 | 0.572 | 2.38 | 0.9% | 166 |
| 400 | 6,400 | 20 | 0.833 | 1.199 | 1.52 | 1.7% | 330 |

**Cost of one creature step in one zone:** about **0.13 µs** (straight-line fit of mean step time against creatures awake, 5 players, R² = 0.997). The feasibility report's sum guessed 10 µs.

## 2. A player's wake set: the zone and five neighbours awake

Today a player wakes their own zone and every neighbour. With five neighbours that is six full-size zones, 96 km². Each row is the run with the median mean step of 3.

| Creatures per km² | Creatures awake | Players | Mean step (ms) | 95th percentile (ms) | Worst step (ms) | Share of the 50 ms budget | Waking the six zones (ms) | Putting them back to sleep (ms) | Memory per awake creature (bytes) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 4,800 | 5 | 0.61 | 0.67 | 10.1 | 1% | 1 | 3 | 265 |
| 100 | 9,600 | 5 | 1.43 | 2.25 | 6.2 | 3% | 1 | 11 | 270 |
| 200 | 19,200 | 5 | 2.98 | 4.97 | 10.1 | 6% | 2 | 39 | 274 |

## 3. A continent with 300 players: 64 zones awake

The build plan starts with one server process per continent and at least 300 players on it. Spread out, they keep nearly every zone awake. Here 64 full-size zones (a quarter of the world) are held awake and 300 bot players walk in one of them, because players cannot yet leave the starting area. Each row is the run with the median mean step of 3, each run 200 steps.

### 3a. The bots only walk

A step that starts a full garbage collection is counted separately: the simulation rebuilds a list of every awake creature each step, and on a continent those lists are large enough to start full collections.

| Creatures per km² | Creatures awake | Mean step (ms) | Median step (ms) | 95th percentile (ms) | Worst step (ms) | Share of the 50 ms budget | Cost per creature step (µs) | Steps that started a full collection | Their mean (ms) | Mean of the other steps (ms) | Memory allocated per step (KB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 25,600 | 3.9 | 3.6 | 5.5 | 13 | 8% | 0.15 | 2 of 200 | 7.8 | 3.9 | 1,323 |
| 50 | 51,200 | 7.4 | 6.9 | 8.4 | 43 | 15% | 0.14 | 2 of 200 | 27.3 | 7.2 | 2,635 |
| 100 | 102,400 | 15.6 | 14.7 | 20.7 | 33 | 31% | 0.15 | 2 of 200 | 26.8 | 15.5 | 5,259 |
| 200 | 204,800 | 36.9 | 34.2 | 50.0 | 121 | 74% | 0.18 | 13 of 200 | 56.5 | 35.5 | 10,507 |

### 3b. Half the bots also attack

Each attack today looks through every creature on the continent for the nearest one in reach. The difference from 3a is the cost of that search with 150 players attacking.

| Creatures per km² | Mean step (ms) | Median step (ms) | 95th percentile (ms) | Worst step (ms) | Share of the 50 ms budget | Added by the attack search (ms per step) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 6.6 | 6.3 | 7.9 | 23 | 13% | 2.7 |
| 50 | 12.4 | 11.8 | 13.7 | 38 | 25% | 5.0 |
| 100 | 26.8 | 25.2 | 36.7 | 53 | 54% | 11.2 |
| 200 | 61.7 | 54.1 | 113.2 | 143 | 123% | 24.8 |

### 3c. Waking, sleeping and saving on the continent

One zone falls asleep, or wakes, while the other 63 stay awake, as happens when a player's crossing leaves a zone with no reason to stay awake. The time depends on where that zone's creatures sit in the list of all awake creatures, so two zones are shown: one that woke early and one that woke last. The realm server also saves the whole world as text every 10 seconds on the same thread; the last two columns time only the conversion to text, not the write.

| Creatures per km² | One zone that woke last falls asleep (ms) | One zone that woke early falls asleep (ms) | One zone wakes (ms) | Memory for the awake creatures (MB) | Saved world as text (MB) | Converting it to text (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 33 | 3 | 0.2 | 7 | 5.8 | 32 |
| 50 | 169 | 10 | 0.2 | 13 | 11.5 | 68 |
| 100 | 673 | 37 | 0.3 | 27 | 23.0 | 156 |
| 200 | 2645 | 229 | 0.9 | 54 | 46.0 | 269 |

## 4. Sending the world to players over the network (RealmHost, real UDP clients on this machine)

Today each player gets a full snapshot 10 times a second with every creature in their own zone and its neighbours. The clients run on the same machine. "Real time kept" is below 100% when the test loop could not keep up with 20 steps a second; then fewer snapshots fell due and the arrival column is not comparable.

### 4a. Six awake zones, all visible to the players

| Creatures per km² | Clients | Entities per snapshot | Snapshot size (KB) | Sent per player (KB/s) | Mean server step incl. snapshots (ms) | Of which snapshots (ms) | Snapshots that arrived | Real time kept |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 5 | 2,405 | 78.9 | 789 | 2.64 | 2.19 | 99% | 100% |
| 25 | 20 | 2,420 | 79.5 | 795 | 6.17 | 5.56 | 100% | 100% |
| 50 | 5 | 4,805 | 158.6 | 1,586 | 3.97 | 3.09 | 99% | 100% |
| 50 | 20 | 4,820 | 159.2 | 1,592 | 12.79 | 11.81 | 99% | 100% |
| 200 | 5 | 19,205 | 645.7 | 6,457 | 15.34 | 9.93 | 63% | 100% |
| 200 | 20 | 19,220 | 646.3 | 6,463 | 48.30 | 44.06 | 100% | 55% |

### 4b. The same players, with the rest of a continent awake

Players in a corner zone see four zones. Both rows send them the same creatures; in the second, 60 more zones are awake out of their sight. Today each player's snapshot looks through every awake creature, so its cost grows with the whole continent.

| Creatures per km² | Clients | Zones awake | Entities per snapshot | Of which snapshots (ms per step) | Per player (ms per step) | Real time kept |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 20 | 4 | 3,220 | 6.35 | 0.32 | 100% |
| 50 | 20 | 64 | 3,220 | 21.25 | 1.06 | 100% |

### 4c. One player at an ordinary internet distance

One client connects through a relay on this machine that holds every packet back by half the round trip in each direction. A snapshot too big for one packet goes as about one-kilobyte pieces over the library's reliable channel, and only a fixed number of pieces may be on their way at once, so a longer round trip lets fewer through each second. The last column is how old the newest snapshot the player had was at the end of the run; if it keeps growing, the player falls ever further behind.

| Creatures per km² | Round trip (ms) | Snapshot size (KB) | Sent (KB/s) | Snapshots that arrived | Age of the newest snapshot after 10 s (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 0 | 78.7 | 787 | 99% | 100 |
| 25 | 100 | 78.7 | 787 | 73% | 3,000 |
| 50 | 0 | 158.4 | 1,584 | 99% | 100 |
| 50 | 30 | 158.4 | 1,584 | 87% | 1,500 |
| 50 | 100 | 158.4 | 1,584 | 37% | 7,000 |

## 5. The whole world asleep: the hourly model for 257 zones

All 257 zones asleep, each with herds, shoals and packs as counts. One game hour is one regional step for every zone. At the default game speed one game hour passes every 60 real seconds.

| Creatures per km² (as counts) | Cohorts | Time per game hour (ms) | Ordinary step with nothing awake (ms) |
| ---: | ---: | ---: | ---: |
| 50 | 771 | 3.27 | 0.023 |
| 200 | 771 | 3.56 | 0.032 |

## 6. Wandering creatures on all the surface land

Processor cores needed to step every creature on 2,600 to 3,300 km² of land 20 times a second, if nearly every zone is awake. Cores = creatures × 20 × cost per creature step. Two measured costs are used: one zone (0.13 µs), and a whole continent of 64 zones at 100 per km² (0.15 µs, from 3a), which is dearer because the creatures no longer fit in the processor's caches and because of the garbage the step makes. Snapshots, network, saving and real creature behaviour come on top.

| Creatures per km² of land | Land (km²) | Creatures | Cores at the one-zone cost | Cores at the continent cost | Cores at the report's guessed 10 µs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 2,600 | 130,000 | 0.3 | 0.4 | 26 |
| 50 | 3,300 | 165,000 | 0.4 | 0.5 | 33 |
| 100 | 2,600 | 260,000 | 0.7 | 0.8 | 52 |
| 100 | 3,300 | 330,000 | 0.9 | 1.0 | 66 |
| 200 | 2,600 | 520,000 | 1.4 | 1.6 | 104 |
| 200 | 3,300 | 660,000 | 1.7 | 2.0 | 132 |

