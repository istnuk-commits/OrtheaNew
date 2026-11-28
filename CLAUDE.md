# Working on New Orthea

This file is for AI developers on this project. André owns the game, and the design source is the "MMORPG Systems Design" document. Treat the agreed plan in `docs/build-plan.md` as the scope, and keep to the current milestone.

## Rules

- **The server is the only authority.** Game rules go in `server/src/Orthea.Sim`, which stays netstandard2.1 and C# 9 with no Unity or network references, so Unity can load the same DLL. The client only predicts and presents.
- **Never multiply or lose world state.** Any change that touches populations, items, deposits or creatures needs a test showing that totals are preserved across activation, deactivation and restart.
- **No cadence-dependent randomness.** Use `DeterministicRandom` keyed by (seed, subject, step, salt). Never use `System.Random` in simulation code.
- **Tests come with rules.** Add an xUnit test in `server/tests` for every rule taken from the design document, and name the chapter in a comment.
- After changing `Orthea.Sim` or `Orthea.Protocol`, run `dotnet build` in `server/`. It refreshes `client/Assets/Plugins/Orthea/`, which is git-ignored.
- Unity cannot run in cloud sessions. Client changes are checked by compiling against the `UnityEngine.Modules` reference assemblies, and André plays them on their own computer.

## Commands

```
cd server && dotnet build && dotnet test
dotnet run --project src/Orthea.Server              # realm server (JSON store)
dotnet run --project tools/Orthea.Probe -- 127.0.0.1 20 Name 0 1   # headless client walking east
```
