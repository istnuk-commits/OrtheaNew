# Architecture (Milestone 0)

These are the design document's requirements (ch. 28 and ch. 30) and where each one lives in the code.

| Requirement | Where | How |
|---|---|---|
| Every occupied zone and its direct neighbours run in full, never recursively. Remote targets and holds count as well. Every activation reason is tracked. | `Orthea.Sim/World/ActivationSet.cs` | Recomputes one shared set from body, remote and hold sources, and raises activate and deactivate events |
| An explicit adjacency register | `Orthea.Sim/World/ZoneGraph.cs` | Declared `Connect(a, b)`. Never inferred from geometry. |
| Populations never multiply or vanish when representation changes (80 fish, 5 caught, 75 return) | `Orthea.Sim/Population/PopulationService.cs` | Promote turns a cohort into individuals. Demote returns survivors to the cohort. |
| Unvisited zones keep changing, and the result is independent of processing cadence | `Orthea.Sim/Population/RegionalSimulation.cs` | One-hour steps keyed by step index, processed step by step across zones. Randomness is a pure hash of (seed, subject, step, salt). |
| Exceptional creatures keep their identity and history at every level of detail | `Creature.Exceptional`, `RegionalSimulation.ExceptionalStep` | Old Grimmfang hunts, grows, migrates, gains scars and remembers who hurt him |
| The server is the authority, and a stale process cannot spend what its replacement owns | `Orthea.Server/Persistence/*` | `AcquireAuthority()` increments a version. Every save checks it inside the transaction. |
| Six PvP levels, segregated settlements, mixed clans | `Orthea.Sim/Rules/Pvp.cs` | `PvpRules.CanAttack`, `GuardsHostileTo` |
| Players receive only what they may see | `GameServer.BroadcastSnapshots` | Their own zone and its neighbours. Hidden zones are never sent. |
| Placeholder logout | `WorldSimulation.Disconnect` | The body stays 30 s, keeps its zones active, and returns on reconnect |

## Known limits of the spike

These are deliberate, and the first playable addresses them:

- A checkpoint is the whole world as one JSONB row, saved every 10 s. In the first playable, consequential operations such as harvests, trades, claims and kills move to their own transactions.
- Snapshots carry the full state at 10 Hz. When one is too big for a single packet it falls back to reliable fragmented delivery. Delta compression and priority come next.
- Populations do not grow while their zone is fully active, and migrations into active zones are not yet handled.
- An exceptional creature can be processed twice in one regional step if it migrates into a zone processed later that step. The result is still deterministic.
- The client uses Unity primitives, IMGUI and the built-in render pipeline so it opens with zero setup. URP and the dark Nordic mood scene are part of the first playable.
- There are no clans yet, beyond the `ClanId` used by the PvP rules. There are no storms, crafting or loot drops.
