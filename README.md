# New Orthea

An emergent, generative multiplayer RPG with a dark Nordic fairytale feeling. The world is shared and persistent. It keeps changing while nobody watches, it remembers what players do, and clans that mix humans and monsters compete over what it produces.

The plan is in [docs/build-plan.md](docs/build-plan.md). The architecture is described in [docs/architecture.md](docs/architecture.md).

**Current stage: Milestone 0, the technical spike.** This is a skeleton that proves the architecture. It is not yet a game.

## What's here

| Folder | What it is |
|---|---|
| `server/src/Orthea.Sim` | Shared game rules: zones, activation, populations, PvP levels, movement. It has no Unity or network dependencies, and the same DLL runs on the server and in the client. |
| `server/src/Orthea.Protocol` | Network messages, sent over LiteNetLib UDP |
| `server/src/Orthea.Server` | The headless realm server: 20 Hz simulation, interest management and fenced persistence |
| `server/tools/Orthea.Probe` | A headless test client |
| `server/tests` | xUnit tests for the rules in the design document |
| `client/` | The Unity 6 project |

## Play it on your computer

All you need is Unity. A beginner's step-by-step guide for Windows is in [docs/getting-started.md](docs/getting-started.md).

To walk around the finished-looking **Hearthfield Ford** art showcase, see [docs/hearthfield-ford-showcase.md](docs/hearthfield-ford-showcase.md).

Short version: open the `client` folder in Unity Hub with Unity 6, press Play, then choose **Host a world on this computer and play**. The client runs the realm itself and saves it between sessions.

Things to try:
- Walk east (D) from Hearthfield Ford. Watch the list of fully simulated zones change. It should always be your zone and its direct neighbours, and never further.
- Play a Troll and walk into Hearthfield Ford. The village guards attack you.
- As a human, attack another human in Blackmere. Your civic offences go up.
- Stop Play and press it again. Everything is where it was, including fish counts and Old Grimmfang's scars.

## Run the dedicated server (developers)

You need the [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0).

```
cd server
dotnet build                                  # also refreshes the DLLs in the Unity project
dotnet run --project src/Orthea.Server        # saves JSON in server/data
```

To use PostgreSQL instead, run `docker compose up -d` and set `ORTHEA_DB="Host=localhost;Username=orthea;Password=orthea;Database=orthea"`. In the Unity menu, choose **Join the server at the address above**. Set `ORTHEA_TIMESCALE=1` (one game hour per real second) to watch the fish, the deer and Old Grimmfang change with no one there.

## Tests

```
cd server
dotnet test                       # JSON store
ORTHEA_TEST_DB="Host=localhost;Username=orthea;Password=orthea;Database=orthea" dotnet test   # adds PostgreSQL
```

Load check with 16 bots: `dotnet run --project src/Orthea.Server -- --bots 16`. The server prints its worst tick time and the bandwidth it sends every 10 seconds.
