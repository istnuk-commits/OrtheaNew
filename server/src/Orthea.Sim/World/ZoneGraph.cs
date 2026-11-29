using System;
using System.Collections.Generic;

namespace Orthea.Sim.World
{
    /// <summary>
    /// The explicit zone adjacency register (design doc ch. 30, "Whole-zone activation").
    /// Adjacency is declared, never inferred from map overlap.
    /// </summary>
    public sealed class ZoneGraph
    {
        private readonly Dictionary<string, ZoneDefinition> _zones = new Dictionary<string, ZoneDefinition>();
        private readonly Dictionary<string, HashSet<string>> _neighbours = new Dictionary<string, HashSet<string>>();

        public IEnumerable<ZoneDefinition> Zones => _zones.Values;

        public void AddZone(ZoneDefinition zone)
        {
            if (_zones.ContainsKey(zone.Id)) throw new ArgumentException($"Zone {zone.Id} already registered");
            _zones[zone.Id] = zone;
            _neighbours[zone.Id] = new HashSet<string>();
        }

        public void Connect(string a, string b)
        {
            if (a == b) throw new ArgumentException("A zone cannot neighbour itself");
            Require(a); Require(b);
            _neighbours[a].Add(b);
            _neighbours[b].Add(a);
        }

        public ZoneDefinition Get(string id) { Require(id); return _zones[id]; }
        public bool Contains(string id) => _zones.ContainsKey(id);
        public IReadOnlyCollection<string> Neighbours(string id) { Require(id); return _neighbours[id]; }

        /// <summary>Find the zone that contains a world position (spike layout: zones are axis-aligned boxes on the ground plane).</summary>
        public ZoneDefinition ZoneAt(float x, float z)
        {
            foreach (var zone in _zones.Values)
                if (zone.Contains(x, z)) return zone;
            return null;
        }

        private void Require(string id)
        {
            if (!_zones.ContainsKey(id)) throw new KeyNotFoundException($"Unknown zone {id}");
        }
    }

    public sealed class ZoneDefinition
    {
        public string Id { get; }
        public string Name { get; }
        public PvpLevel Pvp { get; }
        public SettlementAccess Settlement { get; }
        public float MinX { get; }
        public float MinZ { get; }
        public float MaxX { get; }
        public float MaxZ { get; }

        public ZoneDefinition(string id, string name, PvpLevel pvp, SettlementAccess settlement,
            float minX, float minZ, float maxX, float maxZ)
        {
            Id = id; Name = name; Pvp = pvp; Settlement = settlement;
            MinX = minX; MinZ = minZ; MaxX = maxX; MaxZ = maxZ;
        }

        public bool Contains(float x, float z) => x >= MinX && x < MaxX && z >= MinZ && z < MaxZ;
    }
}
