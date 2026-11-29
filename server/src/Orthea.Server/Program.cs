using Orthea.Protocol;
using Orthea.Server.Persistence;
using Orthea.Sim;
using Orthea.Sim.Content;

// Orthea realm server.
//   ORTHEA_DB       PostgreSQL connection string. Without it, the world is saved as JSON under ORTHEA_DATA.
//   ORTHEA_DATA     Folder for the JSON store (default ./data).
//   ORTHEA_PORT     UDP port (default 9050).
//   ORTHEA_TIMESCALE  Game hours per real second (default 1/60: one game hour per real minute).
//   --bots N        Add N wandering test players, for load measurements.

int port = int.TryParse(Environment.GetEnvironmentVariable("ORTHEA_PORT"), out var p) ? p : ProtocolInfo.DefaultPort;
double timescale = double.TryParse(Environment.GetEnvironmentVariable("ORTHEA_TIMESCALE"), System.Globalization.CultureInfo.InvariantCulture, out var ts) ? ts : 1.0 / 60.0;
string? db = Environment.GetEnvironmentVariable("ORTHEA_DB");
int bots = args.SkipWhile(a => a != "--bots").Skip(1).Select(a => int.TryParse(a, out var n) ? n : 0).FirstOrDefault();

using IWorldStore store = string.IsNullOrWhiteSpace(db)
    ? new FileWorldStore(Environment.GetEnvironmentVariable("ORTHEA_DATA") ?? "data")
    : new PostgresWorldStore(db);
Console.WriteLine($"[orthea] store: {(string.IsNullOrWhiteSpace(db) ? "JSON file" : "PostgreSQL")}");

long authority = store.AcquireAuthority();
var state = store.Load();
if (state == null)
{
    state = FrozenFord.CreateWorld(seed: (ulong)Random.Shared.NextInt64());
    Console.WriteLine("[orthea] created a new world: The Frozen Ford");
}
else
{
    Console.WriteLine($"[orthea] loaded world at tick {state.Tick}, day {state.WorldHours / 24:0.00}");
}

var sim = new WorldSimulation(FrozenFord.CreateGraph(), state, timescale);
if (bots > 0) Orthea.Server.Bots.Add(sim, bots);

using var cts = new CancellationTokenSource();
// Ctrl+C and SIGTERM both stop the loop and write a final checkpoint before exiting.
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };
using var sigterm = System.Runtime.InteropServices.PosixSignalRegistration.Create(
    System.Runtime.InteropServices.PosixSignal.SIGTERM, ctx => { ctx.Cancel = true; cts.Cancel(); });

new Orthea.Server.GameServer(sim, store, authority, TimeSpan.FromSeconds(10)).Run(port, cts.Token);
