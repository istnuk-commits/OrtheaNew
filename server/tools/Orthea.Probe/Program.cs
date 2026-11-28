using LiteNetLib;
using LiteNetLib.Utils;
using Orthea.Protocol;

// Usage: dotnet run --project tools/Orthea.Probe -- [host] [seconds] [name] [race 0|1|2] [moveX]
string host = args.ElementAtOrDefault(0) ?? "127.0.0.1";
int seconds = int.TryParse(args.ElementAtOrDefault(1), out var s) ? s : 20;
string name = args.ElementAtOrDefault(2) ?? "probe";
byte race = byte.TryParse(args.ElementAtOrDefault(3), out var r) ? r : (byte)0;
float moveX = float.TryParse(args.ElementAtOrDefault(4), System.Globalization.CultureInfo.InvariantCulture, out var mx) ? mx : 1f;

var listener = new EventBasedNetListener();
var client = new NetManager(listener) { AutoRecycle = true };
var writer = new NetDataWriter();
string? lastZone = null;
SnapshotMessage? last = null;
bool welcomed = false;

listener.PeerConnectedEvent += peer =>
{
    writer.Reset();
    new HelloMessage { ProtocolVersion = ProtocolInfo.Version, Name = name, Race = race }.Write(writer);
    peer.Send(writer, DeliveryMethod.ReliableOrdered);
};
listener.NetworkReceiveEvent += (peer, reader, ch, method) =>
{
    var type = (MessageType)reader.GetByte();
    if (type == MessageType.Welcome)
    {
        var w = WelcomeMessage.Read(reader);
        welcomed = true;
        Console.WriteLine($"welcome {w.CharacterId}: {string.Join(" | ", w.Zones.Select(z => $"{z.Name} pvp{z.Pvp}"))}");
    }
    else if (type == MessageType.Snapshot)
    {
        last = SnapshotMessage.Read(reader);
        if (last.MyZoneId != lastZone)
        {
            lastZone = last.MyZoneId;
            Console.WriteLine($"tick {last.Tick}: now in {last.MyZoneId}; active [{string.Join(", ", last.ActiveZones)}]; sees {last.Entities.Count} entities");
        }
    }
};
listener.PeerDisconnectedEvent += (peer, info) => Console.WriteLine($"disconnected: {info.Reason}");

client.Start();
client.Connect(host, ProtocolInfo.DefaultPort, ProtocolInfo.ConnectionKey);
uint seq = 0;
var end = DateTime.UtcNow.AddSeconds(seconds);
while (DateTime.UtcNow < end)
{
    client.PollEvents();
    if (welcomed && client.FirstPeer != null)
    {
        writer.Reset();
        new InputMessage { Sequence = ++seq, MoveX = moveX, MoveZ = 0, Attack = false }.Write(writer);
        client.FirstPeer.Send(writer, DeliveryMethod.Unreliable);
    }
    Thread.Sleep(50);
}
if (last != null)
{
    var me = last.Entities.FirstOrDefault(e => e.Label == name);
    Console.WriteLine($"final: zone {last.MyZoneId}, x={me.X:0.0}, health {last.MyHealth}, day {last.WorldHours / 24:0.000}");
    foreach (var g in last.Entities.GroupBy(e => e.Kind)) Console.WriteLine($"  {g.Key}: {g.Count()}");
    foreach (var n in last.News) Console.WriteLine($"  news: {n}");
}
client.Stop();
