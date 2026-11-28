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

## Run it on your computer

You need the [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0) and Unity 6 (installed through Unity Hub).

1. **Build the shared code.** This also copies the DLLs into the Unity project.
   ```
   cd server
   dotnet build
   ```
2. **Start the server.** By default it saves the world as JSON in `server/data`.
   ```
   dotnet run --project src/Orthea.Server
   ```
   To use PostgreSQL instead, run `docker compose up -d` in the repository root and set
   `ORTHEA_DB="Host=localhost;Username=orthea;Password=orthea;Database=orthea"` before starting.
3. **Open the client.** In Unity Hub choose Add, then "Add project from disk", and pick the `client` folder. Open it with any Unity 6 version. Open any scene, even an empty one, and press Play. Choose a name and a race, then press **Enter the world**.
4. Move with WASD and attack with Space. Start a second Play window (a build or a second machine) to see another player.

Things to try:
- Walk east from Hearthfield Ford. Watch the list of fully simulated zones change. It should always be your zone and its direct neighbours, and never further.
- Play a Troll and walk into Hearthfield Ford. The village guards attack you.
- As a human, attack another human in Blackmere. Your civic offences go up.
- Stop the server with Ctrl+C and start it again. Everything is where it was, including fish counts and Old Grimmfang's scars.
- Set `ORTHEA_TIMESCALE=1` (one game hour per real second) and leave the server running. The fish, the deer and Old Grimmfang keep changing with no one there.

## Tests

```
cd server
dotnet test                       # JSON store
ORTHEA_TEST_DB="Host=localhost;Username=orthea;Password=orthea;Database=orthea" dotnet test   # adds PostgreSQL
```

Load check with 16 bots: `dotnet run --project src/Orthea.Server -- --bots 16`. The server prints its worst tick time and the bandwidth it sends every 10 seconds.
