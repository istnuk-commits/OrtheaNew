using System.Collections.Generic;

namespace Orthea.Sim.World
{
    /// <summary>
    /// The persistent truth of one realm. Plain data so the server can store it and tests can compare it.
    /// Everything that matters for later play lives here; nothing is recreated from a seed.
    /// </summary>
    public sealed class WorldState
    {
        public int SchemaVersion { get; set; } = 1;
        public ulong Seed { get; set; }
        public long Tick { get; set; }
        /// <summary>In-world time in game hours since the realm was created.</summary>
        public double WorldHours { get; set; }
        public long NextId { get; set; } = 1;

        public List<Cohort> Cohorts { get; set; } = new List<Cohort>();
        public List<Creature> Creatures { get; set; } = new List<Creature>();
        public List<Deposit> Deposits { get; set; } = new List<Deposit>();
        public List<Character> Characters { get; set; } = new List<Character>();
        public List<Clan> Clans { get; set; } = new List<Clan>();

        /// <summary>Last completed regional step per zone (one step = one game hour).</summary>
        public Dictionary<string, long> RegionalStep { get; set; } = new Dictionary<string, long>();

        /// <summary>Recorded consequences players can later discover ("what happened while you were away").</summary>
        public List<WorldEvent> History { get; set; } = new List<WorldEvent>();

        public string NewId(string prefix) => prefix + "-" + (NextId++).ToString();
    }

    /// <summary>A group of ordinary creatures outside detailed simulation (design doc ch. 30, "cohorts").</summary>
    public sealed class Cohort
    {
        public string Id { get; set; }
        public string Species { get; set; }
        public string ZoneId { get; set; }
        /// <summary>Members currently represented only by this count. Promoted individuals are counted as creatures instead.</summary>
        public int Count { get; set; }
        /// <summary>What the habitat can carry.</summary>
        public int Capacity { get; set; }
        /// <summary>Fractional growth per regional step at low density.</summary>
        public double GrowthRate { get; set; }
    }

    public sealed class Creature
    {
        public string Id { get; set; }
        public string Species { get; set; }
        public string ZoneId { get; set; }
        /// <summary>The cohort this individual returns to when its zone leaves full simulation. Null for exceptional creatures.</summary>
        public string CohortId { get; set; }
        public float X { get; set; }
        public float Z { get; set; }
        public int Health { get; set; }
        public int MaxHealth { get; set; }

        // Exceptional individuals keep identity and history at every level of detail.
        public bool Exceptional { get; set; }
        public string Name { get; set; }
        public int Strength { get; set; }
        public List<string> Scars { get; set; } = new List<string>();
        /// <summary>Character id → remembered harm.</summary>
        public Dictionary<string, int> Grudges { get; set; } = new Dictionary<string, int>();
        public int MealsSinceGrowth { get; set; }
    }

    public sealed class Deposit
    {
        public string Id { get; set; }
        public string ZoneId { get; set; }
        public string Material { get; set; }
        public int Remaining { get; set; }
        public int Quality { get; set; }
        public float X { get; set; }
        public float Z { get; set; }
    }

    public sealed class Character
    {
        public string Id { get; set; }
        public string Name { get; set; }
        public Race Race { get; set; }
        public string ClanId { get; set; }
        public string ZoneId { get; set; }
        public float X { get; set; }
        public float Z { get; set; }
        public int Health { get; set; } = 100;
        /// <summary>Whether the body is physically in the world (counts as presence for activation).</summary>
        public bool InWorld { get; set; }
        /// <summary>Tick at which a disconnected body leaves the world. Null while connected.</summary>
        public long? DepartsAtTick { get; set; }
        public Dictionary<string, int> Inventory { get; set; } = new Dictionary<string, int>();
        public int CivicOffences { get; set; }
    }

    public sealed class Clan
    {
        public string Id { get; set; }
        public string Name { get; set; }
        public List<string> Members { get; set; } = new List<string>();
    }

    public sealed class WorldEvent
    {
        public double AtHours { get; set; }
        public string ZoneId { get; set; }
        public string Kind { get; set; }
        public string Text { get; set; }
    }
}
