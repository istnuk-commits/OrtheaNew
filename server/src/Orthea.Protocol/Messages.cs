using System.Collections.Generic;
using LiteNetLib.Utils;

namespace Orthea.Protocol
{
    public static class ProtocolInfo
    {
        public const int Version = 1;
        public const int DefaultPort = 9050;
        public const string ConnectionKey = "orthea-m0";
    }

    public enum MessageType : byte
    {
        Hello = 1,
        Input = 2,
        Welcome = 10,
        Snapshot = 11,
        Rejected = 12,
    }

    public enum EntityKind : byte
    {
        Human = 0,
        Troll = 1,
        Skeleton = 2,
        Creature = 3,
        Exceptional = 4,
        Deposit = 5,
    }

    public struct HelloMessage
    {
        public int ProtocolVersion;
        public string Name;
        public byte Race;

        public void Write(NetDataWriter w) { w.Put((byte)MessageType.Hello); w.Put(ProtocolVersion); w.Put(Name); w.Put(Race); }
        public static HelloMessage Read(NetDataReader r) => new HelloMessage { ProtocolVersion = r.GetInt(), Name = r.GetString(32), Race = r.GetByte() };
    }

    public struct InputMessage
    {
        public uint Sequence;
        public float MoveX;
        public float MoveZ;
        public bool Attack;

        public void Write(NetDataWriter w) { w.Put((byte)MessageType.Input); w.Put(Sequence); w.Put(MoveX); w.Put(MoveZ); w.Put(Attack); }
        public static InputMessage Read(NetDataReader r) => new InputMessage { Sequence = r.GetUInt(), MoveX = r.GetFloat(), MoveZ = r.GetFloat(), Attack = r.GetBool() };
    }

    public struct ZoneInfo
    {
        public string Id;
        public string Name;
        public byte Pvp;
        public byte Settlement;
        public float MinX, MinZ, MaxX, MaxZ;
    }

    public sealed class WelcomeMessage
    {
        public string CharacterId;
        public List<ZoneInfo> Zones = new List<ZoneInfo>();

        public void Write(NetDataWriter w)
        {
            w.Put((byte)MessageType.Welcome);
            w.Put(CharacterId);
            w.Put((ushort)Zones.Count);
            foreach (var z in Zones)
            {
                w.Put(z.Id); w.Put(z.Name); w.Put(z.Pvp); w.Put(z.Settlement);
                w.Put(z.MinX); w.Put(z.MinZ); w.Put(z.MaxX); w.Put(z.MaxZ);
            }
        }

        public static WelcomeMessage Read(NetDataReader r)
        {
            var m = new WelcomeMessage { CharacterId = r.GetString() };
            int n = r.GetUShort();
            for (int i = 0; i < n; i++)
                m.Zones.Add(new ZoneInfo
                {
                    Id = r.GetString(), Name = r.GetString(), Pvp = r.GetByte(), Settlement = r.GetByte(),
                    MinX = r.GetFloat(), MinZ = r.GetFloat(), MaxX = r.GetFloat(), MaxZ = r.GetFloat(),
                });
            return m;
        }
    }

    public struct EntityState
    {
        public string Id;
        public EntityKind Kind;
        public string Label;
        public float X, Z;
        public int Health, MaxHealth;
    }

    public sealed class SnapshotMessage
    {
        public long Tick;
        public double WorldHours;
        public uint LastInputSequence;
        public string MyZoneId;
        public int MyHealth;
        public int MyCivicOffences;
        public List<string> ActiveZones = new List<string>();
        public List<EntityState> Entities = new List<EntityState>();
        public List<string> News = new List<string>();

        public void Write(NetDataWriter w)
        {
            w.Put((byte)MessageType.Snapshot);
            w.Put(Tick); w.Put(WorldHours); w.Put(LastInputSequence);
            w.Put(MyZoneId ?? ""); w.Put(MyHealth); w.Put(MyCivicOffences);
            w.Put((ushort)ActiveZones.Count);
            foreach (var z in ActiveZones) w.Put(z);
            w.Put((ushort)Entities.Count);
            foreach (var e in Entities)
            {
                w.Put(e.Id); w.Put((byte)e.Kind); w.Put(e.Label ?? "");
                w.Put(e.X); w.Put(e.Z); w.Put(e.Health); w.Put(e.MaxHealth);
            }
            w.Put((byte)News.Count);
            foreach (var line in News) w.Put(line);
        }

        public static SnapshotMessage Read(NetDataReader r)
        {
            var m = new SnapshotMessage
            {
                Tick = r.GetLong(), WorldHours = r.GetDouble(), LastInputSequence = r.GetUInt(),
                MyZoneId = r.GetString(), MyHealth = r.GetInt(), MyCivicOffences = r.GetInt(),
            };
            int z = r.GetUShort();
            for (int i = 0; i < z; i++) m.ActiveZones.Add(r.GetString());
            int n = r.GetUShort();
            for (int i = 0; i < n; i++)
                m.Entities.Add(new EntityState
                {
                    Id = r.GetString(), Kind = (EntityKind)r.GetByte(), Label = r.GetString(),
                    X = r.GetFloat(), Z = r.GetFloat(), Health = r.GetInt(), MaxHealth = r.GetInt(),
                });
            int news = r.GetByte();
            for (int i = 0; i < news; i++) m.News.Add(r.GetString());
            return m;
        }
    }
}
