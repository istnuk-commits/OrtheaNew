using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Runtime;
using System.Text;
using System.Text.Json;
using LiteNetLib;
using LiteNetLib.Utils;
using Orthea.Protocol;
using Orthea.Sim;
using Orthea.Sim.World;

// Server cost test (feasibility report, test 1): what do today's rules cost on full-size zones?
//
// Today's rule: in an awake zone every creature is an individual and is stepped 20 times a second.
// Today's creatures only wander, so every creature figure here is a lowest figure for that rule.
// This tool only measures. It changes no game rules, and the results are written up in docs/server-cost-test.md.
//
// Usage (from server/):
//   dotnet run -c Release --project tools/Orthea.Bench -- [quick|full] [--out results.md]
//
// The simulation runs on one thread, like the realm server's tick loop, so the step times are for one processor core.

var culture = CultureInfo.InvariantCulture;
CultureInfo.DefaultThreadCurrentCulture = culture;
Thread.CurrentThread.CurrentCulture = culture;

bool quick = args.Contains("quick");
string? outPath = args.SkipWhile(a => a != "--out").Skip(1).FirstOrDefault();
var report = new Report();
int repeats = quick ? 1 : 3;

report.Line("# Server cost test results");
report.Line();
report.Line($"Machine: {Environment.ProcessorCount} logical processors, {Probe.CpuModel()}, .NET {Environment.Version}, " +
            $"{(GCSettings.IsServerGC ? "server" : "workstation")} GC, {(quick ? "quick" : "full")} run, {DateTime.UtcNow:yyyy-MM-dd HH:mm} UTC.");
report.Line($"A zone is {TestWorld.Side / 1000:0} km x {TestWorld.Side / 1000:0} km ({TestWorld.AreaKm2:0} km²). The simulation runs {WorldSimulation.TicksPerSecond} steps a second, so one step may take at most {1000.0 / WorldSimulation.TicksPerSecond:0} ms.");
report.Line();
report.Line("How to read the numbers:");
report.Line();
report.Line("- Creatures per km² here count the whole 16 km² of every zone, water included. The feasibility report counts land only (2,600 to 3,300 km² of the 4,112 km² in 257 zones), so 100 per km² here is about 125 to 160 per km² of land.");
report.Line("- Counts, bytes, entities and memory allocated are exact and repeat from run to run. Step times vary by about 10 to 25% between runs on a shared cloud machine. Worst steps and single events (one zone falling asleep) are single samples and show only the order of size.");
report.Line($"- Where a table says \"run with the median mean step of {repeats}\", each row is the one run, out of {repeats}, whose mean step was in the middle. Its other columns come from that same run.");
report.Line("- Bot players attack every 0.8 s with their cooldowns out of step with each other, as real players would be.");
report.Line();

// Warm the JIT well past tiered compilation's delay so the first measured row is not penalised.
Scenarios.WarmUp(quick ? 1.5 : 4);

// ---- 1. One full-size zone, today's rule ---------------------------------------------------
int[] densities = quick ? new[] { 0, 50, 200 } : new[] { 0, 25, 50, 100, 200, 400 };
int measuredTicks = quick ? 200 : 600;   // 600 steps = 30 seconds of play
int warmupTicks = quick ? 60 : 200;

report.Line("## 1. One awake zone, every creature stepped 20 times a second");
report.Line();
report.Line($"Bot players stand in the zone and half of them attack. Each row is the run with the median mean step of {repeats}, each run {measuredTicks} steps.");
report.Line();
report.Line("| Creatures per km² | Creatures awake | Players | Mean step (ms) | 95th percentile (ms) | Worst step (ms) | Share of the 50 ms budget | Memory allocated per step (KB) |");
report.Line("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
var single = new Dictionary<(int density, int players), AwakeResult>();
foreach (int players in new[] { 5, 20 })
    foreach (int d in densities)
    {
        var r = Scenarios.Median(repeats, () => Scenarios.RunAwake(d, zonesAwake: 1, players, warmupTicks, measuredTicks));
        single[(d, players)] = r;
        report.Line($"| {d} | {r.CreaturesAwake:N0} | {players} | {r.MeanMs:0.000} | {r.P95Ms:0.000} | {r.MaxMs:0.00} | {r.MeanMs / 50 * 100:0.0}% | {r.AllocKbPerStep:0} |");
        Console.Error.WriteLine($"  single zone d={d} p={players}: {r.MeanMs:0.000} ms");
    }
report.Line();

var fit = Stats.Fit(densities.Where(d => d > 0).Select(d => ((double)single[(d, 5)].CreaturesAwake, single[(d, 5)].MeanMs)).ToList());
double usSingle = fit.slope * 1000.0;
report.Line($"**Cost of one creature step in one zone:** about **{usSingle:0.00} µs** (straight-line fit of mean step time against creatures awake, 5 players, R² = {fit.r2:0.000}). The feasibility report's sum guessed 10 µs.");
report.Line();

// ---- 2. A player's whole wake set ------------------------------------------------------------
report.Line("## 2. A player's wake set: the zone and five neighbours awake");
report.Line();
report.Line($"Today a player wakes their own zone and every neighbour. With five neighbours that is six full-size zones, 96 km². Each row is the run with the median mean step of {repeats}.");
report.Line();
report.Line("| Creatures per km² | Creatures awake | Players | Mean step (ms) | 95th percentile (ms) | Worst step (ms) | Share of the 50 ms budget | Waking the six zones (ms) | Putting them back to sleep (ms) | Memory per awake creature (bytes) |");
report.Line("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
foreach (int d in quick ? new[] { 50, 200 } : new[] { 50, 100, 200 })
{
    var r = Scenarios.Median(repeats, () => Scenarios.RunAwake(d, zonesAwake: 6, players: 5, warmupTicks, measuredTicks, measureSleep: true));
    report.Line($"| {d} | {r.CreaturesAwake:N0} | 5 | {r.MeanMs:0.00} | {r.P95Ms:0.00} | {r.MaxMs:0.0} | {r.MeanMs / 50 * 100:0}% | {r.WakeMs:0} | {r.SleepMs:0} | {r.BytesPerCreature:0} |");
    Console.Error.WriteLine($"  wake set d={d}: {r.MeanMs:0.00} ms, wake {r.WakeMs:0} ms, sleep {r.SleepMs:0} ms");
}
report.Line();

// ---- 3. A continent ----------------------------------------------------------------------------------
int[] continentDensities = quick ? new[] { 50 } : new[] { 25, 50, 100, 200 };
int contTicks = quick ? 60 : 200, contWarm = quick ? 20 : 60;
report.Line("## 3. A continent with 300 players: 64 zones awake");
report.Line();
report.Line("The build plan starts with one server process per continent and at least 300 players on it. Spread out, they keep nearly every zone awake. Here 64 full-size zones (a quarter of the world) are held awake and 300 bot players walk in one of them, because players cannot yet leave the starting area. " +
            $"Each row is the run with the median mean step of {repeats}, each run {contTicks} steps.");
report.Line();
report.Line("### 3a. The bots only walk");
report.Line();
report.Line("A step that starts a full garbage collection is counted separately: the simulation rebuilds a list of every awake creature each step, and on a continent those lists are large enough to start full collections.");
report.Line();
report.Line("| Creatures per km² | Creatures awake | Mean step (ms) | Median step (ms) | 95th percentile (ms) | Worst step (ms) | Share of the 50 ms budget | Cost per creature step (µs) | Steps that started a full collection | Their mean (ms) | Mean of the other steps (ms) | Memory allocated per step (KB) |");
report.Line("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
var walk = new Dictionary<int, ContinentResult>();
foreach (int d in continentDensities)
{
    var c = Scenarios.Median(repeats, () => Scenarios.RunContinent(d, zones: 64, players: 300, contWarm, contTicks, attack: false, measureSave: true));
    walk[d] = c;
    report.Line($"| {d} | {c.CreaturesAwake:N0} | {c.MeanMs:0.0} | {c.MedianMs:0.0} | {c.P95Ms:0.0} | {c.MaxMs:0} | {c.MeanMs / 50 * 100:0}% | {c.MeanMs * 1000 / c.CreaturesAwake:0.00} | {c.GcSteps} of {contTicks} | {c.GcStepMeanMs:0.0} | {c.OtherStepMeanMs:0.0} | {c.AllocKbPerStep:N0} |");
    Console.Error.WriteLine($"  continent walking d={d}: {c.MeanMs:0.0} ms (median {c.MedianMs:0.0}, p95 {c.P95Ms:0.0}), gc steps {c.GcSteps} at {c.GcStepMeanMs:0.0} ms");
}
report.Line();

report.Line("### 3b. Half the bots also attack");
report.Line();
report.Line("Each attack today looks through every creature on the continent for the nearest one in reach. The difference from 3a is the cost of that search with 150 players attacking.");
report.Line();
report.Line("| Creatures per km² | Mean step (ms) | Median step (ms) | 95th percentile (ms) | Worst step (ms) | Share of the 50 ms budget | Added by the attack search (ms per step) |");
report.Line("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
foreach (int d in continentDensities)
{
    var c = Scenarios.Median(repeats, () => Scenarios.RunContinent(d, zones: 64, players: 300, contWarm, contTicks, attack: true, measureSave: false));
    report.Line($"| {d} | {c.MeanMs:0.0} | {c.MedianMs:0.0} | {c.P95Ms:0.0} | {c.MaxMs:0} | {c.MeanMs / 50 * 100:0}% | {c.MeanMs - walk[d].MeanMs:0.0} |");
    Console.Error.WriteLine($"  continent attacking d={d}: {c.MeanMs:0.0} ms (median {c.MedianMs:0.0}, p95 {c.P95Ms:0.0})");
}
report.Line();

report.Line("### 3c. Waking, sleeping and saving on the continent");
report.Line();
report.Line("One zone falls asleep, or wakes, while the other 63 stay awake, as happens when a player's crossing leaves a zone with no reason to stay awake. The time depends on where that zone's creatures sit in the list of all awake creatures, so two zones are shown: one that woke early and one that woke last. " +
            "The realm server also saves the whole world as text every 10 seconds on the same thread; the last two columns time only the conversion to text, not the write.");
report.Line();
report.Line("| Creatures per km² | One zone that woke last falls asleep (ms) | One zone that woke early falls asleep (ms) | One zone wakes (ms) | Memory for the awake creatures (MB) | Saved world as text (MB) | Converting it to text (ms) |");
report.Line("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
foreach (int d in continentDensities)
{
    var c = walk[d];
    report.Line($"| {d} | {c.SleepLastMs:0} | {c.SleepEarlyMs:0} | {c.WakeMs:0.0} | {c.MemoryMb:0} | {c.SaveMb:0.0} | {c.SaveMs:0} |");
}
report.Line();

// ---- 4. Snapshots to real network clients ------------------------------------------------------
report.Line("## 4. Sending the world to players over the network (RealmHost, real UDP clients on this machine)");
report.Line();
report.Line("Today each player gets a full snapshot 10 times a second with every creature in their own zone and its neighbours. The clients run on the same machine. \"Real time kept\" is below 100% when the test loop could not keep up with 20 steps a second; then fewer snapshots fell due and the arrival column is not comparable.");
report.Line();
report.Line("### 4a. Six awake zones, all visible to the players");
report.Line();
report.Line("| Creatures per km² | Clients | Entities per snapshot | Snapshot size (KB) | Sent per player (KB/s) | Mean server step incl. snapshots (ms) | Of which snapshots (ms) | Snapshots that arrived | Real time kept |");
report.Line("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
int port = 19150;
foreach (int d in quick ? new[] { 50 } : new[] { 25, 50, 200 })
    foreach (int clients in quick ? new[] { 5 } : new[] { 5, 20 })
    {
        var n = Scenarios.RunNetwork(d, clients, seconds: quick ? 6 : 12, port: port++, zones: 6, continent: false);
        report.Line($"| {d} | {clients} | {n.EntitiesPerSnapshot:N0} | {n.SnapshotKb:0.0} | {n.KbPerPlayerPerSecond:N0} | {n.MeanTickMs:0.00} | {n.MeanSnapshotMs:0.00} | {n.DeliveredShare:0%} | {n.RealTimeShare:0%} |");
        Console.Error.WriteLine($"  network d={d} clients={clients}: {n.SnapshotKb:0.0} KB snapshots, {n.MeanTickMs:0.00} ms");
    }
report.Line();

report.Line("### 4b. The same players, with the rest of a continent awake");
report.Line();
report.Line("Players in a corner zone see four zones. Both rows send them the same creatures; in the second, 60 more zones are awake out of their sight. Today each player's snapshot looks through every awake creature, so its cost grows with the whole continent.");
report.Line();
report.Line("| Creatures per km² | Clients | Zones awake | Entities per snapshot | Of which snapshots (ms per step) | Per player (ms per step) | Real time kept |");
report.Line("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
foreach (var (zones, continent) in new[] { (4, false), (64, true) })
{
    int clients = quick ? 5 : 20;
    var n = Scenarios.RunNetwork(50, clients, seconds: quick ? 6 : 12, port: port++, zones: zones, continent: continent);
    report.Line($"| 50 | {clients} | {zones} | {n.EntitiesPerSnapshot:N0} | {n.MeanSnapshotMs:0.00} | {n.MeanSnapshotMs / clients:0.00} | {n.RealTimeShare:0%} |");
    Console.Error.WriteLine($"  network scan zones={zones}: {n.MeanSnapshotMs:0.00} ms snapshots");
}
report.Line();

report.Line("### 4c. One player at an ordinary internet distance");
report.Line();
report.Line("One client connects through a relay on this machine that holds every packet back by half the round trip in each direction. A snapshot too big for one packet goes as about one-kilobyte pieces over the library's reliable channel, and only a fixed number of pieces may be on their way at once, so a longer round trip lets fewer through each second. The last column is how old the newest snapshot the player had was at the end of the run; if it keeps growing, the player falls ever further behind.");
report.Line();
report.Line("| Creatures per km² | Round trip (ms) | Snapshot size (KB) | Sent (KB/s) | Snapshots that arrived | Age of the newest snapshot after 10 s (ms) |");
report.Line("| ---: | ---: | ---: | ---: | ---: | ---: |");
int lport = 19300;
foreach (var (d, rtt) in quick ? new[] { (50, 0), (50, 100) } : new[] { (25, 0), (25, 100), (50, 0), (50, 30), (50, 100) })
{
    var l = Scenarios.RunLatency(d, rtt, seconds: 10, port: lport, relayPort: lport + 50);
    lport++;
    report.Line($"| {d} | {rtt} | {l.SnapshotKb:0.0} | {l.SentKbPerSecond:N0} | {l.DeliveredShare:0%} | {l.NewestAgeMs:N0} |");
    Console.Error.WriteLine($"  latency d={d} rtt={rtt}: {l.DeliveredShare:0%} arrived, newest {l.NewestAgeMs:0} ms old");
}
report.Line();

// ---- 5. The whole world asleep: the hourly model --------------------------------------------------
report.Line("## 5. The whole world asleep: the hourly model for 257 zones");
report.Line();
report.Line("All 257 zones asleep, each with herds, shoals and packs as counts. One game hour is one regional step for every zone. At the default game speed one game hour passes every 60 real seconds.");
report.Line();
report.Line("| Creatures per km² (as counts) | Cohorts | Time per game hour (ms) | Ordinary step with nothing awake (ms) |");
report.Line("| ---: | ---: | ---: | ---: |");
foreach (int d in quick ? new[] { 100 } : new[] { 50, 200 })
{
    var w = Scenarios.RunWorldAsleep(d, gameHours: quick ? 24 : 96);
    report.Line($"| {d} | {w.Cohorts:N0} | {w.MsPerGameHour:0.00} | {w.IdleStepMs:0.000} |");
    Console.Error.WriteLine($"  world asleep d={d}: {w.MsPerGameHour:0.00} ms per game hour");
}
report.Line();

// ---- 6. What it means for the whole land ----------------------------------------------------------
int refDensity = walk.ContainsKey(100) ? 100 : continentDensities.Last();
double usContinent = walk[refDensity].MeanMs * 1000 / walk[refDensity].CreaturesAwake;
report.Line("## 6. Wandering creatures on all the surface land");
report.Line();
report.Line($"Processor cores needed to step every creature on 2,600 to 3,300 km² of land 20 times a second, if nearly every zone is awake. Cores = creatures × 20 × cost per creature step. " +
            $"Two measured costs are used: one zone ({usSingle:0.00} µs), and a whole continent of 64 zones at {refDensity} per km² ({usContinent:0.00} µs, from 3a), which is dearer because the creatures no longer fit in the processor's caches and because of the garbage the step makes. " +
            "Snapshots, network, saving and real creature behaviour come on top.");
report.Line();
report.Line("| Creatures per km² of land | Land (km²) | Creatures | Cores at the one-zone cost | Cores at the continent cost | Cores at the report's guessed 10 µs |");
report.Line("| ---: | ---: | ---: | ---: | ---: | ---: |");
foreach (int d in new[] { 50, 100, 200 })
    foreach (int area in new[] { 2600, 3300 })
    {
        double creatures = (double)d * area;
        double perSecond = creatures * WorldSimulation.TicksPerSecond;
        report.Line($"| {d} | {area:N0} | {creatures:N0} | {perSecond * usSingle / 1e6:0.0} | {perSecond * usContinent / 1e6:0.0} | {perSecond * 10 / 1e6:0} |");
    }
report.Line();

string text = report.ToString();
Console.WriteLine(text);
if (outPath != null) File.WriteAllText(outPath, text);

// =====================================================================================================

static class TestWorld
{
    /// <summary>The scope report's typical surface zone: about 16 km².</summary>
    public const float Side = 4000f;
    public const double AreaKm2 = Side / 1000.0 * (Side / 1000.0);

    /// <summary>
    /// Zones on a grid of 4 km squares. Zone 0 holds the spawn points WorldSimulation uses (x 100 and 300, z 0).
    /// Mix per zone: 55% deer, 30% fish, 15% wolves, at <paramref name="density"/> creatures per km² of the whole zone.
    /// </summary>
    public static (ZoneGraph Graph, WorldState State) Build(int zoneCount, double density, bool wakeSet, ulong seed = 7)
    {
        var g = new ZoneGraph();
        var w = new WorldState { Seed = seed };
        int cols = (int)Math.Ceiling(Math.Sqrt(zoneCount));
        for (int i = 0; i < zoneCount; i++)
        {
            int col = i % cols, row = i / cols;
            float minX = col * Side, minZ = -Side / 2 + row * Side;
            g.AddZone(new ZoneDefinition(Id(i), "Test zone " + i, PvpLevel.FreeForAll, SettlementAccess.Open, minX, minZ, minX + Side, minZ + Side));
            int total = (int)Math.Round(density * AreaKm2);
            AddCohort(w, i, "deer", (int)Math.Round(total * 0.55), 0.02);
            AddCohort(w, i, "fish", (int)Math.Round(total * 0.30), 0.03);
            AddCohort(w, i, "wolf", total - (int)Math.Round(total * 0.55) - (int)Math.Round(total * 0.30), 0.01);
        }

        if (wakeSet)
        {
            // Zone 0 and its declared neighbours 1..n-1, whatever their place on the grid.
            for (int i = 1; i < zoneCount; i++) g.Connect(Id(0), Id(i));
        }
        else
        {
            // A whole-world layout: grid neighbours plus one diagonal, so inner zones have six neighbours.
            for (int i = 0; i < zoneCount; i++)
            {
                int col = i % cols, row = i / cols;
                int east = i + 1, north = i + cols, northEast = i + cols + 1;
                if (col + 1 < cols && east < zoneCount) g.Connect(Id(i), Id(east));
                if (north < zoneCount) g.Connect(Id(i), Id(north));
                if (col + 1 < cols && northEast < zoneCount) g.Connect(Id(i), Id(northEast));
            }
        }
        return (g, w);
    }

    public static string Id(int i) => "zone-" + i.ToString("000");

    private static void AddCohort(WorldState w, int zone, string species, int count, double growth)
    {
        if (count <= 0) return;
        w.Cohorts.Add(new Cohort { Id = $"cohort-{species}-{Id(zone)}", Species = species, ZoneId = Id(zone), Count = count, Capacity = count * 3 / 2, GrowthRate = growth });
    }
}

sealed record AwakeResult(int CreaturesAwake, double MeanMs, double P95Ms, double MaxMs, double AllocKbPerStep, double WakeMs, double SleepMs, double BytesPerCreature);
sealed record ContinentResult(int CreaturesAwake, double MeanMs, double MedianMs, double P95Ms, double MaxMs, double AllocKbPerStep,
    int GcSteps, double GcStepMeanMs, double OtherStepMeanMs, double SleepLastMs, double SleepEarlyMs, double WakeMs, double MemoryMb, double SaveMb, double SaveMs);
sealed record NetResult(int EntitiesPerSnapshot, double SnapshotKb, double KbPerPlayerPerSecond, double MeanTickMs, double MeanSnapshotMs, double DeliveredShare, double RealTimeShare);
sealed record LatencyResult(double SnapshotKb, double SentKbPerSecond, double DeliveredShare, double NewestAgeMs);
sealed record AsleepResult(int Cohorts, double MsPerGameHour, double IdleStepMs);

static class Scenarios
{
    static readonly int CooldownTicks = (int)(WorldSimulation.AttackCooldownSeconds * WorldSimulation.TicksPerSecond);

    /// <summary>
    /// Bots walk and turn every three seconds; half of them attack, as in Orthea.Server/Bots.cs.
    /// Attacker k starts in step k mod the cooldown, so the attacks spread over every step as real players' would.
    /// </summary>
    static void SteerBots(WorldSimulation sim, List<string> bots, bool attack = true)
    {
        long epoch = sim.State.Tick / (WorldSimulation.TicksPerSecond * 3);
        for (int i = 0; i < bots.Count; i++)
        {
            double a = DeterministicRandom.Unit(99, bots[i], epoch, 1) * Math.PI * 2;
            bool attacks = attack && i % 2 == 0 && sim.State.Tick >= (i / 2) % CooldownTicks;
            sim.SetInput(bots[i], new PlayerInput((float)Math.Cos(a), (float)Math.Sin(a), attack: attacks));
        }
    }

    /// <summary>Run every scenario briefly for a few seconds, so measured code is fully compiled.</summary>
    public static void WarmUp(double seconds)
    {
        var sw = Stopwatch.StartNew();
        while (sw.Elapsed.TotalSeconds < seconds)
        {
            RunAwake(100, zonesAwake: 6, players: 20, warmup: 20, ticks: 100, measureSleep: true);
            RunContinent(50, zones: 9, players: 300, warmup: 10, ticks: 40, attack: true, measureSave: true);
            RunWorldAsleep(50, gameHours: 6);
        }
        Thread.Sleep(500);
    }

    public static AwakeResult RunAwake(int density, int zonesAwake, int players, int warmup, int ticks, bool measureSleep = false)
    {
        var (graph, state) = TestWorld.Build(zonesAwake, density, wakeSet: true);
        var sim = new WorldSimulation(graph, state);

        GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect();
        long memBefore = GC.GetTotalMemory(true);

        // Waking: the first body to arrive promotes every cohort in the zone and its neighbours to individuals.
        var sw = Stopwatch.StartNew();
        var bots = new List<string>();
        for (int i = 0; i < players; i++) bots.Add(sim.EnterWorld($"bot{i:000}", (Race)(i % 3)).Id);
        double wakeMs = sw.Elapsed.TotalMilliseconds;

        long memAfter = GC.GetTotalMemory(true);
        int awake = sim.State.Creatures.Count;
        double bytesPerCreature = awake > 0 ? (double)(memAfter - memBefore) / awake : 0;

        for (int t = 0; t < warmup; t++) { SteerBots(sim, bots); sim.Step(); }

        var times = new double[ticks];
        long alloc0 = GC.GetAllocatedBytesForCurrentThread();
        for (int t = 0; t < ticks; t++)
        {
            SteerBots(sim, bots);
            long t0 = Stopwatch.GetTimestamp();
            sim.Step();
            times[t] = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        }
        double allocKb = (GC.GetAllocatedBytesForCurrentThread() - alloc0) / 1024.0 / ticks;

        double sleepMs = 0;
        if (measureSleep)
        {
            // Everyone logs out; bodies leave after the placeholder 30 s and every zone goes back to counts in one step.
            foreach (var b in bots) sim.Disconnect(b);
            int limit = (WorldSimulation.DisconnectedBodySeconds + 2) * WorldSimulation.TicksPerSecond;
            for (int t = 0; t < limit && sim.Activation.ActiveZones.Count > 0; t++)
            {
                long t0 = Stopwatch.GetTimestamp();
                sim.Step();
                double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                if (sim.Activation.ActiveZones.Count == 0) sleepMs = ms;
            }
        }

        var sorted = times.OrderBy(x => x).ToArray();
        return new AwakeResult(awake, times.Average(), sorted[(int)(sorted.Length * 0.95)], sorted[^1], allocKb, wakeMs, sleepMs, bytesPerCreature);
    }

    /// <summary>
    /// Many zones kept awake by holds (the same activation reasons the server already uses), 300 bots in zone 0.
    /// Holds are set in zone order, so zone i's creatures sit in the i-th block of the creature list.
    /// </summary>
    public static ContinentResult RunContinent(int density, int zones, int players, int warmup, int ticks, bool attack, bool measureSave)
    {
        var (graph, state) = TestWorld.Build(zones, density, wakeSet: false);
        var sim = new WorldSimulation(graph, state);
        GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect();
        long memBefore = GC.GetTotalMemory(true);
        for (int i = 0; i < zones; i++) sim.Activation.SetHold("hold-" + i, TestWorld.Id(i));
        var bots = new List<string>();
        for (int i = 0; i < players; i++) bots.Add(sim.EnterWorld($"bot{i:000}", (Race)(i % 3)).Id);
        long memAfter = GC.GetTotalMemory(true);
        int awake = sim.State.Creatures.Count;

        for (int t = 0; t < warmup; t++) { SteerBots(sim, bots, attack); sim.Step(); }
        var times = new double[ticks];
        var startedFullCollection = new bool[ticks];
        long alloc0 = GC.GetAllocatedBytesForCurrentThread();
        for (int t = 0; t < ticks; t++)
        {
            SteerBots(sim, bots, attack);
            int g2 = GC.CollectionCount(2);
            long t0 = Stopwatch.GetTimestamp();
            sim.Step();
            times[t] = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            startedFullCollection[t] = GC.CollectionCount(2) != g2;
        }
        double allocKb = (GC.GetAllocatedBytesForCurrentThread() - alloc0) / 1024.0 / ticks;
        var gcTimes = times.Where((_, i) => startedFullCollection[i]).ToArray();
        var otherTimes = times.Where((_, i) => !startedFullCollection[i]).ToArray();

        // Saving: the realm server's checkpoint turns the whole WorldState into JSON with these options (Orthea.Server WorldJson).
        double saveMb = 0, saveMs = 0;
        if (measureSave)
        {
            var options = new JsonSerializerOptions { WriteIndented = false, IncludeFields = false };
            var saveTimes = new List<double>();
            for (int k = 0; k < 3; k++)
            {
                long s = Stopwatch.GetTimestamp();
                string json = JsonSerializer.Serialize(sim.State, options);
                saveTimes.Add(Stopwatch.GetElapsedTime(s).TotalMilliseconds);
                saveMb = Encoding.UTF8.GetByteCount(json) / 1048576.0;
            }
            saveTimes.Sort();
            saveMs = saveTimes[1];
        }

        // One zone falls asleep and wakes while the others stay awake. Only its own hold keeps it awake:
        // the bots are confined to zone 0, which wakes only its grid neighbours.
        double SleepAndWake(int zone, out double wakeMs)
        {
            string id = TestWorld.Id(zone);
            long s0 = Stopwatch.GetTimestamp();
            sim.Activation.SetHold("hold-" + zone, null);
            double ms = Stopwatch.GetElapsedTime(s0).TotalMilliseconds;
            if (sim.Activation.IsActive(id)) throw new InvalidOperationException(id + " did not fall asleep");
            long w0 = Stopwatch.GetTimestamp();
            sim.Activation.SetHold("hold-" + zone, id);
            wakeMs = Stopwatch.GetElapsedTime(w0).TotalMilliseconds;
            return ms;
        }
        double sleepLast = SleepAndWake(zones - 1, out double wakeMs);
        double sleepEarly = SleepAndWake(2, out _);

        var sorted = times.OrderBy(x => x).ToArray();
        return new ContinentResult(awake, times.Average(), sorted[sorted.Length / 2], sorted[(int)(sorted.Length * 0.95)], sorted[^1], allocKb,
            gcTimes.Length, gcTimes.Length > 0 ? gcTimes.Average() : 0, otherTimes.Length > 0 ? otherTimes.Average() : 0,
            sleepLast, sleepEarly, wakeMs, (memAfter - memBefore) / 1048576.0, saveMb, saveMs);
    }

    public static T Median<T>(int repeats, Func<T> run) where T : class
    {
        var runs = Enumerable.Range(0, repeats).Select(_ => run()).ToList();
        var ordered = runs.OrderBy(r => r switch { AwakeResult a => a.MeanMs, ContinentResult c => c.MeanMs, _ => 0 }).ToList();
        return ordered[ordered.Count / 2];
    }

    public static NetResult RunNetwork(int density, int clients, int seconds, int port, int zones, bool continent)
    {
        var (graph, state) = TestWorld.Build(zones, density, wakeSet: !continent);
        var sim = new WorldSimulation(graph, state);
        if (continent)
            for (int i = 0; i < zones; i++) sim.Activation.SetHold("hold-" + i, TestWorld.Id(i));
        var host = new RealmHost(sim);
        if (!host.Start(port)) throw new InvalidOperationException("could not listen on " + port);

        var clientNets = new List<NetManager>();
        int snapshotsReceived = 0, entitiesSeen = 0;
        var writer = new NetDataWriter();
        var welcomed = new HashSet<NetPeer>();
        for (int i = 0; i < clients; i++)
        {
            var listener = new EventBasedNetListener();
            var net = new NetManager(listener) { AutoRecycle = true };
            int idx = i;
            listener.PeerConnectedEvent += peer =>
            {
                var w = new NetDataWriter();
                new HelloMessage { ProtocolVersion = ProtocolInfo.Version, Name = $"client{idx:000}", Race = (byte)(idx % 3) }.Write(w);
                peer.Send(w, DeliveryMethod.ReliableOrdered);
            };
            listener.NetworkReceiveEvent += (peer, reader, ch, method) =>
            {
                var type = (MessageType)reader.GetByte();
                if (type == MessageType.Welcome) welcomed.Add(peer);
                else if (type == MessageType.Snapshot)
                {
                    var snap = SnapshotMessage.Read(reader);
                    Interlocked.Increment(ref snapshotsReceived);
                    entitiesSeen = Math.Max(entitiesSeen, snap.Entities.Count);
                }
            };
            net.Start();
            net.Connect("127.0.0.1", port, ProtocolInfo.ConnectionKey);
            clientNets.Add(net);
        }

        // Let everyone connect and enter before measuring.
        var settle = Stopwatch.StartNew();
        while (welcomed.Count < clients && settle.Elapsed.TotalSeconds < 10)
        {
            host.Poll();
            foreach (var n in clientNets) n.PollEvents();
            Thread.Sleep(5);
        }

        // Paced at the real 20 Hz so the network code works as it would on a live server.
        long tickTicks = Stopwatch.Frequency / WorldSimulation.TicksPerSecond;
        long next = Stopwatch.GetTimestamp();
        int ticks = seconds * WorldSimulation.TicksPerSecond, warm = WorldSimulation.TicksPerSecond * 2;
        double tickSum = 0, stepSum = 0; int measured = 0;
        long bytesAtStart = 0; int snapsAtStart = 0; long wallStart = 0;
        uint seq = 0;
        for (int t = 0; t < ticks + warm; t++)
        {
            while (Stopwatch.GetTimestamp() < next) { host.Poll(); foreach (var n in clientNets) n.PollEvents(); Thread.Sleep(0); }
            next += tickTicks;
            host.Poll();
            if (t == warm) { bytesAtStart = host.BytesSent; snapsAtStart = snapshotsReceived; wallStart = Stopwatch.GetTimestamp(); }

            // Clients send one input each step, as the real client does.
            seq++;
            foreach (var n in clientNets)
            {
                if (n.FirstPeer == null) continue;
                writer.Reset();
                double a = DeterministicRandom.Unit(5, n.LocalPort.ToString(), t / 60, 1) * Math.PI * 2;
                new InputMessage { Sequence = seq, MoveX = (float)Math.Cos(a), MoveZ = (float)Math.Sin(a), Attack = true }.Write(writer);
                n.FirstPeer.Send(writer, DeliveryMethod.Unreliable);
            }

            // Time the whole host tick: simulation step plus snapshots. The step alone is timed afterwards.
            long t0 = Stopwatch.GetTimestamp();
            host.Tick();
            double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            if (t >= warm) { tickSum += ms; measured++; }
            foreach (var n in clientNets) n.PollEvents();
        }
        double wallSeconds = Stopwatch.GetElapsedTime(wallStart).TotalSeconds;

        // Snapshot-free cost of the same world: step it without the host for the same number of ticks.
        for (int t = 0; t < measured; t++)
        {
            long t0 = Stopwatch.GetTimestamp();
            sim.Step();
            stepSum += Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        }

        long bytes = host.BytesSent - bytesAtStart;
        int snapsSent = measured / 2 * clients;   // 10 Hz snapshots on a 20 Hz simulation
        int snapsGot = snapshotsReceived - snapsAtStart;
        foreach (var n in clientNets) n.Stop();
        host.Stop();

        double simulatedSeconds = measured / (double)WorldSimulation.TicksPerSecond;
        double snapshotKb = snapsSent > 0 ? bytes / 1024.0 / snapsSent : 0;
        double kbPerPlayerPerSecond = bytes / 1024.0 / clients / simulatedSeconds;
        double meanTick = tickSum / measured, meanStep = stepSum / measured;
        return new NetResult(entitiesSeen, snapshotKb, kbPerPlayerPerSecond, meanTick, Math.Max(0, meanTick - meanStep),
            snapsSent > 0 ? Math.Min(1.0, (double)snapsGot / snapsSent) : 0, Math.Min(1.0, simulatedSeconds / wallSeconds));
    }

    /// <summary>One client behind a relay that delays every datagram by half the round trip in each direction.</summary>
    public static LatencyResult RunLatency(int density, int roundTripMs, int seconds, int port, int relayPort)
    {
        var (graph, state) = TestWorld.Build(6, density, wakeSet: true);
        var sim = new WorldSimulation(graph, state);
        var host = new RealmHost(sim);
        if (!host.Start(port)) throw new InvalidOperationException("could not listen on " + port);
        DelayRelay? relay = roundTripMs > 0 ? new DelayRelay(relayPort, port, roundTripMs / 2) : null;

        int snapshots = 0; long newestTick = -1; bool welcomed = false;
        var listener = new EventBasedNetListener();
        var client = new NetManager(listener) { AutoRecycle = true };
        listener.PeerConnectedEvent += peer =>
        {
            var w = new NetDataWriter();
            new HelloMessage { ProtocolVersion = ProtocolInfo.Version, Name = "far-client", Race = 0 }.Write(w);
            peer.Send(w, DeliveryMethod.ReliableOrdered);
        };
        listener.NetworkReceiveEvent += (peer, reader, ch, method) =>
        {
            var type = (MessageType)reader.GetByte();
            if (type == MessageType.Welcome) welcomed = true;
            else if (type == MessageType.Snapshot)
            {
                var snap = SnapshotMessage.Read(reader);
                snapshots++;
                newestTick = Math.Max(newestTick, snap.Tick);
            }
        };
        client.Start();
        client.Connect("127.0.0.1", relay != null ? relayPort : port, ProtocolInfo.ConnectionKey);
        var settle = Stopwatch.StartNew();
        while (!welcomed && settle.Elapsed.TotalSeconds < 10) { host.Poll(); client.PollEvents(); Thread.Sleep(2); }

        long tickTicks = Stopwatch.Frequency / WorldSimulation.TicksPerSecond, next = Stopwatch.GetTimestamp();
        int warm = WorldSimulation.TicksPerSecond, ticks = seconds * WorldSimulation.TicksPerSecond;
        int snapsAtStart = 0; long bytesAtStart = 0;
        for (int t = 0; t < ticks + warm; t++)
        {
            while (Stopwatch.GetTimestamp() < next) { host.Poll(); client.PollEvents(); Thread.Sleep(1); }
            next += tickTicks;
            host.Poll();
            if (t == warm) { snapsAtStart = snapshots; bytesAtStart = host.BytesSent; }
            host.Tick();
            client.PollEvents();
        }
        int sent = ticks / 2;
        long bytes = host.BytesSent - bytesAtStart;
        double age = newestTick < 0 ? double.NaN : (sim.State.Tick - newestTick) * 1000.0 / WorldSimulation.TicksPerSecond;
        client.Stop(); host.Stop(); relay?.Stop();
        return new LatencyResult(bytes / 1024.0 / sent, bytes / 1024.0 / seconds, Math.Min(1.0, (snapshots - snapsAtStart) / (double)sent), age);
    }

    public static AsleepResult RunWorldAsleep(int density, int gameHours)
    {
        var (graph, state) = TestWorld.Build(257, density, wakeSet: false);
        var sim = new WorldSimulation(graph, state);
        sim.AdvanceHours(2); // warm-up

        var sw = Stopwatch.StartNew();
        sim.AdvanceHours(gameHours);
        double perHour = sw.Elapsed.TotalMilliseconds / gameHours;

        // An ordinary 20 Hz step with nobody in the world and no hour boundary crossed.
        var times = new List<double>();
        for (int t = 0; t < 200; t++)
        {
            long t0 = Stopwatch.GetTimestamp();
            sim.Step();
            times.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
        }
        times.Sort();
        return new AsleepResult(state.Cohorts.Count, perHour, times[times.Count / 2]);
    }
}

/// <summary>A UDP relay on this machine that holds every datagram back for a fixed time in each direction.</summary>
sealed class DelayRelay
{
    private readonly Socket _front, _back;
    private readonly int _delayMs;
    private readonly IPEndPoint _server;
    private EndPoint? _client;
    private volatile bool _run = true;
    private readonly ConcurrentQueue<(long Due, byte[] Data, bool ToServer)> _queue = new();
    private readonly List<Thread> _threads = new();

    public DelayRelay(int listenPort, int serverPort, int delayMs)
    {
        _delayMs = delayMs;
        _server = new IPEndPoint(IPAddress.Loopback, serverPort);
        _front = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp) { ReceiveBufferSize = 8 << 20, SendBufferSize = 8 << 20 };
        _front.Bind(new IPEndPoint(IPAddress.Loopback, listenPort));
        _back = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp) { ReceiveBufferSize = 8 << 20, SendBufferSize = 8 << 20 };
        _back.Bind(new IPEndPoint(IPAddress.Loopback, 0));
        _threads.Add(new Thread(() => Pump(_front, fromClient: true)) { IsBackground = true });
        _threads.Add(new Thread(() => Pump(_back, fromClient: false)) { IsBackground = true });
        _threads.Add(new Thread(Forward) { IsBackground = true });
        foreach (var t in _threads) t.Start();
    }

    private void Pump(Socket socket, bool fromClient)
    {
        var buffer = new byte[65536];
        while (_run)
        {
            try
            {
                if (!socket.Poll(100_000, SelectMode.SelectRead)) continue;
                EndPoint from = new IPEndPoint(IPAddress.Any, 0);
                int n = socket.ReceiveFrom(buffer, ref from);
                if (fromClient) _client = from;
                _queue.Enqueue((Stopwatch.GetTimestamp() + _delayMs * Stopwatch.Frequency / 1000, buffer.AsSpan(0, n).ToArray(), fromClient));
            }
            catch (SocketException) { }
            catch (ObjectDisposedException) { return; }
        }
    }

    private void Forward()
    {
        while (_run)
        {
            while (_queue.TryPeek(out var item) && item.Due <= Stopwatch.GetTimestamp())
            {
                _queue.TryDequeue(out item);
                try
                {
                    if (item.ToServer) _back.SendTo(item.Data, _server);
                    else if (_client != null) _front.SendTo(item.Data, _client);
                }
                catch (SocketException) { }
                catch (ObjectDisposedException) { return; }
            }
            Thread.Sleep(1);
        }
    }

    public void Stop()
    {
        _run = false;
        Thread.Sleep(200);
        _front.Dispose();
        _back.Dispose();
    }
}

static class Stats
{
    public static (double slope, double intercept, double r2) Fit(List<(double x, double y)> pts)
    {
        double mx = pts.Average(p => p.x), my = pts.Average(p => p.y);
        double sxy = pts.Sum(p => (p.x - mx) * (p.y - my)), sxx = pts.Sum(p => (p.x - mx) * (p.x - mx));
        double slope = sxy / sxx, intercept = my - slope * mx;
        double ssTot = pts.Sum(p => (p.y - my) * (p.y - my)), ssRes = pts.Sum(p => Math.Pow(p.y - (intercept + slope * p.x), 2));
        return (slope, intercept, ssTot > 0 ? 1 - ssRes / ssTot : 1);
    }
}

static class Probe
{
    public static string CpuModel()
    {
        try
        {
            var line = File.ReadLines("/proc/cpuinfo").FirstOrDefault(l => l.StartsWith("model name"));
            if (line != null) return line.Split(':', 2)[1].Trim();
        }
        catch { }
        return "unknown processor";
    }
}

sealed class Report
{
    private readonly StringBuilder _sb = new();
    public void Line(string s = "") => _sb.AppendLine(s);
    public override string ToString() => _sb.ToString();
}
