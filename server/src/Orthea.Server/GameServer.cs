using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using LiteNetLib;
using LiteNetLib.Utils;
using Orthea.Protocol;
using Orthea.Server.Persistence;
using Orthea.Sim;
using Orthea.Sim.World;

namespace Orthea.Server;

/// <summary>
/// The realm process: owns the authoritative simulation, talks to clients over UDP
/// and writes fenced checkpoints. One process per continent to begin with.
/// </summary>
public sealed class GameServer : INetEventListener
{
    private readonly WorldSimulation _sim;
    private readonly IWorldStore _store;
    private readonly long _authority;
    private readonly NetManager _net;
    private readonly NetDataWriter _writer = new();
    private readonly Dictionary<int, string> _peerCharacter = new();
    private readonly Dictionary<string, uint> _lastSequence = new();
    private readonly TimeSpan _checkpointEvery;
    private DateTime _lastCheckpoint = DateTime.UtcNow;

    public GameServer(WorldSimulation sim, IWorldStore store, long authority, TimeSpan checkpointEvery)
    {
        _sim = sim;
        _store = store;
        _authority = authority;
        _checkpointEvery = checkpointEvery;
        _net = new NetManager(this) { AutoRecycle = true, UpdateTime = 5 };
    }

    public double LastTickMilliseconds { get; private set; }
    public long BytesSent { get; private set; }

    public void Run(int port, CancellationToken stop)
    {
        if (!_net.Start(port)) throw new InvalidOperationException($"Could not listen on UDP port {port}");
        Console.WriteLine($"[orthea] listening on UDP {port} · authority v{_authority} · {_sim.Graph.Zones.Count()} zones");

        var clock = Stopwatch.StartNew();
        long nextTickAt = 0;
        long tickTicks = Stopwatch.Frequency / WorldSimulation.TicksPerSecond;
        double worst = 0;
        long lastReport = 0;

        while (!stop.IsCancellationRequested)
        {
            _net.PollEvents();
            if (clock.ElapsedTicks < nextTickAt) { Thread.Sleep(1); continue; }
            nextTickAt += tickTicks;

            long t0 = Stopwatch.GetTimestamp();
            _sim.Step();
            BroadcastSnapshots();
            LastTickMilliseconds = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            worst = Math.Max(worst, LastTickMilliseconds);

            if (DateTime.UtcNow - _lastCheckpoint >= _checkpointEvery) Checkpoint();

            if (clock.ElapsedMilliseconds - lastReport >= 10_000)
            {
                lastReport = clock.ElapsedMilliseconds;
                Console.WriteLine($"[orthea] tick {_sim.State.Tick} · day {_sim.State.WorldHours / 24:0.00} · players {_peerCharacter.Count} · active [{string.Join(", ", _sim.Activation.ActiveZones)}] · worst tick {worst:0.00} ms · sent {BytesSent / 10 / 1024.0:0.0} KiB/s");
                worst = 0;
                BytesSent = 0;
            }
        }

        Checkpoint();
        _net.Stop();
        Console.WriteLine("[orthea] stopped cleanly");
    }

    private void Checkpoint()
    {
        _lastCheckpoint = DateTime.UtcNow;
        var sw = Stopwatch.StartNew();
        _store.Save(_sim.State, _authority);
        Console.WriteLine($"[orthea] checkpoint at tick {_sim.State.Tick} in {sw.ElapsedMilliseconds} ms");
    }

    // ---- Interest management -------------------------------------------------------------

    private void BroadcastSnapshots()
    {
        // 10 Hz snapshots on a 20 Hz simulation.
        if (_sim.State.Tick % 2 != 0) return;
        foreach (var peer in _net.ConnectedPeerList)
        {
            if (!_peerCharacter.TryGetValue(peer.Id, out var charId)) continue;
            var me = _sim.Find(charId);
            if (me == null) continue;

            // A player sees their own zone and its direct neighbours, never the hidden rest of the world.
            var visible = new HashSet<string>(_sim.Graph.Neighbours(me.ZoneId)) { me.ZoneId };
            var snap = new SnapshotMessage
            {
                Tick = _sim.State.Tick,
                WorldHours = _sim.State.WorldHours,
                LastInputSequence = _lastSequence.GetValueOrDefault(charId),
                MyZoneId = me.ZoneId,
                MyHealth = me.Health,
                MyCivicOffences = me.CivicOffences,
            };
            snap.ActiveZones.AddRange(_sim.Activation.ActiveZones);

            foreach (var c in _sim.State.Characters.Where(c => c.InWorld && visible.Contains(c.ZoneId)))
                snap.Entities.Add(new EntityState
                {
                    Id = c.Id, Kind = c.Race switch { Race.Troll => EntityKind.Troll, Race.Skeleton => EntityKind.Skeleton, _ => EntityKind.Human },
                    Label = c.DepartsAtTick.HasValue ? c.Name + " (away)" : c.Name, X = c.X, Z = c.Z, Health = c.Health, MaxHealth = 100,
                });
            foreach (var cr in _sim.State.Creatures.Where(c => c.Health > 0 && visible.Contains(c.ZoneId) && _sim.Activation.IsActive(c.ZoneId)))
                snap.Entities.Add(new EntityState
                {
                    Id = cr.Id, Kind = cr.Exceptional ? EntityKind.Exceptional : EntityKind.Creature,
                    Label = cr.Exceptional ? $"{cr.Name} · {cr.Scars.Count} scars" : cr.Species,
                    X = cr.X, Z = cr.Z, Health = cr.Health, MaxHealth = cr.MaxHealth,
                });
            foreach (var d in _sim.State.Deposits.Where(d => visible.Contains(d.ZoneId)))
                snap.Entities.Add(new EntityState { Id = d.Id, Kind = EntityKind.Deposit, Label = $"{d.Material} ({d.Remaining})", X = d.X, Z = d.Z, Health = d.Remaining, MaxHealth = d.Remaining });

            // Only news from places the player can currently see.
            foreach (var e in _sim.State.History.Where(e => visible.Contains(e.ZoneId)).TakeLast(5))
                snap.News.Add($"Day {e.AtHours / 24:0.0}: {e.Text}");

            _writer.Reset();
            snap.Write(_writer);
            // Small snapshots go unreliable; large ones fall back to fragmented reliable delivery.
            // Delta compression and per-entity priority replace this in the first playable.
            var method = _writer.Length <= peer.GetMaxSinglePacketSize(DeliveryMethod.Unreliable)
                ? DeliveryMethod.Unreliable
                : DeliveryMethod.ReliableOrdered;
            peer.Send(_writer, method);
            BytesSent += _writer.Length;
        }
    }

    // ---- LiteNetLib callbacks ------------------------------------------------------------

    public void OnConnectionRequest(ConnectionRequest request) => request.AcceptIfKey(ProtocolInfo.ConnectionKey);

    public void OnPeerConnected(NetPeer peer) => Console.WriteLine($"[orthea] peer {peer.Id} connected from {peer}");

    public void OnPeerDisconnected(NetPeer peer, DisconnectInfo info)
    {
        if (_peerCharacter.Remove(peer.Id, out var charId))
        {
            _sim.Disconnect(charId);
            Console.WriteLine($"[orthea] {charId} disconnected ({info.Reason}); body stays {WorldSimulation.DisconnectedBodySeconds}s");
        }
    }

    public void OnNetworkReceive(NetPeer peer, NetPacketReader reader, byte channel, DeliveryMethod method)
    {
        var type = (MessageType)reader.GetByte();
        switch (type)
        {
            case MessageType.Hello:
            {
                var hello = HelloMessage.Read(reader);
                if (hello.ProtocolVersion != ProtocolInfo.Version || string.IsNullOrWhiteSpace(hello.Name) || hello.Race > (byte)Race.Skeleton)
                {
                    peer.Disconnect();
                    return;
                }
                var c = _sim.EnterWorld(hello.Name.Trim(), (Race)hello.Race);
                _peerCharacter[peer.Id] = c.Id;
                var welcome = new WelcomeMessage { CharacterId = c.Id };
                foreach (var z in _sim.Graph.Zones)
                    welcome.Zones.Add(new ZoneInfo { Id = z.Id, Name = z.Name, Pvp = (byte)z.Pvp, Settlement = (byte)z.Settlement, MinX = z.MinX, MinZ = z.MinZ, MaxX = z.MaxX, MaxZ = z.MaxZ });
                _writer.Reset();
                welcome.Write(_writer);
                peer.Send(_writer, DeliveryMethod.ReliableOrdered);
                Console.WriteLine($"[orthea] {c.Name} ({c.Race}) entered at {c.ZoneId}");
                break;
            }
            case MessageType.Input:
            {
                if (!_peerCharacter.TryGetValue(peer.Id, out var charId)) return;
                var input = InputMessage.Read(reader);
                if (input.Sequence <= _lastSequence.GetValueOrDefault(charId) && input.Sequence != 0) return;
                _lastSequence[charId] = input.Sequence;
                _sim.SetInput(charId, new PlayerInput(Sanitize(input.MoveX), Sanitize(input.MoveZ), input.Attack));
                break;
            }
        }
    }

    private static float Sanitize(float v) => float.IsFinite(v) ? Math.Clamp(v, -1f, 1f) : 0f;

    public void OnNetworkError(IPEndPoint endPoint, SocketError socketError) => Console.WriteLine($"[orthea] network error {socketError} from {endPoint}");
    public void OnNetworkReceiveUnconnected(IPEndPoint remoteEndPoint, NetPacketReader reader, UnconnectedMessageType messageType) { }
    public void OnNetworkLatencyUpdate(NetPeer peer, int latency) { }
}
