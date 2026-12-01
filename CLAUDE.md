# Working on New Orthea

This file is for AI developers on this project. André owns the game, and the design source is the "MMORPG Systems Design" document. Treat the agreed plan in `docs/build-plan.md` as the scope, and keep to the current milestone.

## Rules

- **The server is the only authority.** Game rules go in `server/src/Orthea.Sim`, which stays netstandard2.1 and C# 9 with no Unity or network references, so Unity can load the same DLL. The client only predicts and presents.
- **Never multiply or lose world state.** Any change that touches populations, items, deposits or creatures needs a test showing that totals are preserved across activation, deactivation and restart.
- **No cadence-dependent randomness.** Use `DeterministicRandom` keyed by (seed, subject, step, salt). Never use `System.Random` in simulation code.
- **Tests come with rules.** Add an xUnit test in `server/tests` for every rule taken from the design document, and name the chapter in a comment.
- After changing `Orthea.Sim` or `Orthea.Protocol`, run `dotnet build` in `server/` and **commit the refreshed DLLs** in `client/Assets/Plugins/Orthea/`. They are committed on purpose, so André can open the Unity project without installing .NET. CI fails if they are stale. The builds are deterministic.
- Network hosting logic lives in `Orthea.Protocol/RealmHost.cs`, which is shared by the dedicated server and the Unity "host a world" mode. Don't duplicate it in either one.
- Unity cannot run in cloud sessions. Client changes are checked by compiling against the `UnityEngine.Modules` reference assemblies, and André plays them on their own computer.
- **Map every zone first.** Before any target picture or model, make a rough top-down map at true scale (a metre grid with the player's 1.8 m height marked): edges, entrances, paths and their widths, building footprints, water, slopes, landmarks and where the player arrives. Mark each viewpoint on it as a pin and a direction. Take the asset list from the map, not from the pictures: unique pieces and repeated props, each with a rough count and a real size, and scale image-to-3D models to those sizes on import. Keep the map, asset list and viewpoints together in the zone's folder and update them when something changes. A labelled sketch is enough.
- Before building or restyling a zone's art, read `docs/zone-building-lessons.md`: lock the look with André first, then use image-model textures and image-to-3D models from the first rounds.

## Commands

```
cd server && dotnet build && dotnet test
dotnet run --project src/Orthea.Server              # realm server (JSON store)
dotnet run --project tools/Orthea.Probe -- 127.0.0.1 20 Name 0 1   # headless client walking east
```
