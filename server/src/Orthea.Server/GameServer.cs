using System.Diagnostics;
using Orthea.Protocol;
using Orthea.Server.Persistence;
using Orthea.Sim;

namespace Orthea.Server;

/// <summary>
/// The dedicated realm process: runs the 20 Hz loop around a <see cref="RealmHost"/>
/// and writes fenced checkpoints. One process per continent to begin with.
/// </summary>
public sealed class GameServer(WorldSimulation sim, IWorldStore store, long authority, TimeSpan checkpointEvery)
{
    private readonly RealmHost _host = new(sim, msg => Console.WriteLine("[orthea] " + msg));
    private DateTime _lastCheckpoint = DateTime.UtcNow;

    public void Run(int port, CancellationToken stop)
    {
        if (!_host.Start(port)) throw new InvalidOperationException($"Could not listen on UDP port {port}");
        Console.WriteLine($"[orthea] listening on UDP {port} · authority v{authority} · {sim.Graph.Zones.Count()} zones");

        var clock = Stopwatch.StartNew();
        long nextTickAt = 0;
        long tickTicks = Stopwatch.Frequency / WorldSimulation.TicksPerSecond;
        double worst = 0;
        long lastReport = 0;

        while (!stop.IsCancellationRequested)
        {
            _host.Poll();
            if (clock.ElapsedTicks < nextTickAt) { Thread.Sleep(1); continue; }
            nextTickAt += tickTicks;

            long t0 = Stopwatch.GetTimestamp();
            _host.Tick();
            worst = Math.Max(worst, Stopwatch.GetElapsedTime(t0).TotalMilliseconds);

            if (DateTime.UtcNow - _lastCheckpoint >= checkpointEvery) Checkpoint();

            if (clock.ElapsedMilliseconds - lastReport >= 10_000)
            {
                lastReport = clock.ElapsedMilliseconds;
                Console.WriteLine($"[orthea] tick {sim.State.Tick} · day {sim.State.WorldHours / 24:0.00} · players {_host.ConnectedPlayers} · active [{string.Join(", ", sim.Activation.ActiveZones)}] · worst tick {worst:0.00} ms · sent {_host.BytesSent / 10 / 1024.0:0.0} KiB/s");
                worst = 0;
                _host.BytesSent = 0;
            }
        }

        Checkpoint();
        _host.Stop();
        Console.WriteLine("[orthea] stopped cleanly");
    }

    private void Checkpoint()
    {
        _lastCheckpoint = DateTime.UtcNow;
        var sw = Stopwatch.StartNew();
        store.Save(sim.State, authority);
        Console.WriteLine($"[orthea] checkpoint at tick {sim.State.Tick} in {sw.ElapsedMilliseconds} ms");
    }
}
