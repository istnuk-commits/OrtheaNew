using System;
using System.Collections.Generic;
using System.Linq;

namespace Orthea.Sim.World
{
    public enum ActivationReason
    {
        /// <summary>A player body is physically in the zone.</summary>
        Presence,
        /// <summary>A player body is physically in a directly adjacent zone.</summary>
        Neighbour,
        /// <summary>A live remote interaction (for example scrying) targets the zone.</summary>
        Remote,
        /// <summary>A detailed operation or handover still needs the zone.</summary>
        Hold,
    }

    /// <summary>
    /// Computes the fully active zone set:
    /// occupied zones + their direct neighbours + remote targets + holds, each counted once,
    /// keeping every reason so one source leaving cannot deactivate a zone another source still needs.
    /// Neighbour expansion starts only from physical presence and is never recursive.
    /// </summary>
    public sealed class ActivationSet
    {
        private readonly ZoneGraph _graph;
        private readonly Dictionary<string, string> _bodyZone = new Dictionary<string, string>();
        private readonly Dictionary<string, string> _remote = new Dictionary<string, string>();
        private readonly Dictionary<string, string> _holds = new Dictionary<string, string>();
        private Dictionary<string, HashSet<(ActivationReason, string)>> _reasons = new Dictionary<string, HashSet<(ActivationReason, string)>>();

        public ActivationSet(ZoneGraph graph) { _graph = graph; }

        public event Action<string> ZoneActivated;
        public event Action<string> ZoneDeactivated;

        public IReadOnlyCollection<string> ActiveZones => _reasons.Keys;
        public bool IsActive(string zoneId) => _reasons.ContainsKey(zoneId);

        public IReadOnlyCollection<(ActivationReason Reason, string Source)> ReasonsFor(string zoneId) =>
            _reasons.TryGetValue(zoneId, out var r) ? (IReadOnlyCollection<(ActivationReason, string)>)r : Array.Empty<(ActivationReason, string)>();

        /// <summary>Set (or clear, with null) the zone a body physically occupies.</summary>
        public void SetBodyZone(string bodyId, string zoneId)
        {
            if (zoneId == null) _bodyZone.Remove(bodyId); else _bodyZone[bodyId] = Checked(zoneId);
            Recompute();
        }

        public void SetRemote(string sourceId, string zoneId)
        {
            if (zoneId == null) _remote.Remove(sourceId); else _remote[sourceId] = Checked(zoneId);
            Recompute();
        }

        public void SetHold(string operationId, string zoneId)
        {
            if (zoneId == null) _holds.Remove(operationId); else _holds[operationId] = Checked(zoneId);
            Recompute();
        }

        private string Checked(string zoneId)
        {
            if (!_graph.Contains(zoneId)) throw new KeyNotFoundException($"Unknown zone {zoneId}");
            return zoneId;
        }

        private void Recompute()
        {
            var next = new Dictionary<string, HashSet<(ActivationReason, string)>>();
            void Add(string zone, ActivationReason reason, string source)
            {
                if (!next.TryGetValue(zone, out var set)) next[zone] = set = new HashSet<(ActivationReason, string)>();
                set.Add((reason, source));
            }

            foreach (var kv in _bodyZone)
            {
                Add(kv.Value, ActivationReason.Presence, kv.Key);
                foreach (var n in _graph.Neighbours(kv.Value)) Add(n, ActivationReason.Neighbour, kv.Key);
            }
            foreach (var kv in _remote) Add(kv.Value, ActivationReason.Remote, kv.Key);
            foreach (var kv in _holds) Add(kv.Value, ActivationReason.Hold, kv.Key);

            var previous = _reasons;
            _reasons = next;

            // Activation is announced before deactivation so a handover never sees a gap.
            foreach (var zone in next.Keys.Where(z => !previous.ContainsKey(z)).OrderBy(z => z, StringComparer.Ordinal))
                ZoneActivated?.Invoke(zone);
            foreach (var zone in previous.Keys.Where(z => !next.ContainsKey(z)).OrderBy(z => z, StringComparer.Ordinal))
                ZoneDeactivated?.Invoke(zone);
        }
    }
}
