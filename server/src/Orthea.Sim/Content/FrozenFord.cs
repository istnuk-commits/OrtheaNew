using Orthea.Sim.World;

namespace Orthea.Sim.Content
{
    /// <summary>
    /// The four-zone slice for Milestone 0 and the first playable (build plan §3).
    /// Zones lie in a line along X, 200 m each: Ford – Oldroot – Blackmere – Ridge.
    /// </summary>
    public static class FrozenFord
    {
        public const string Ford = "hearthfield-ford";
        public const string Oldroot = "oldroot-edge";
        public const string Blackmere = "blackmere";
        public const string Ridge = "rimeback-ridge";

        public const float ZoneLength = 200f;
        public const float HalfWidth = 100f;

        public static ZoneGraph CreateGraph()
        {
            var g = new ZoneGraph();
            g.AddZone(Zone(0, Ford, "Hearthfield Ford", PvpLevel.Sanctuary, SettlementAccess.HumanOnly));
            g.AddZone(Zone(1, Oldroot, "Oldroot Edge", PvpLevel.CrossCategory, SettlementAccess.MonsterOnly));
            g.AddZone(Zone(2, Blackmere, "Blackmere", PvpLevel.CivicLaw, SettlementAccess.Open));
            g.AddZone(Zone(3, Ridge, "Rimeback Ridge", PvpLevel.FreeForAll, SettlementAccess.Open));
            g.Connect(Ford, Oldroot);
            g.Connect(Oldroot, Blackmere);
            g.Connect(Blackmere, Ridge);
            return g;
        }

        public static WorldState CreateWorld(ulong seed)
        {
            var w = new WorldState { Seed = seed };
            w.Cohorts.Add(new Cohort { Id = "cohort-deer-oldroot", Species = "deer", ZoneId = Oldroot, Count = 20, Capacity = 30, GrowthRate = 0.02 });
            w.Cohorts.Add(new Cohort { Id = "cohort-fish-blackmere", Species = "fish", ZoneId = Blackmere, Count = 80, Capacity = 120, GrowthRate = 0.03 });
            w.Cohorts.Add(new Cohort { Id = "cohort-deer-ridge", Species = "deer", ZoneId = Ridge, Count = 10, Capacity = 15, GrowthRate = 0.02 });
            w.Cohorts.Add(new Cohort { Id = "cohort-wolf-ridge", Species = "wolf", ZoneId = Ridge, Count = 6, Capacity = 10, GrowthRate = 0.01 });
            w.Creatures.Add(new Creature
            {
                Id = "beast-grimmfang",
                Species = "trollwolf",
                Name = "Old Grimmfang",
                Exceptional = true,
                ZoneId = Ridge,
                X = 700, Z = 20,
                Health = 300, MaxHealth = 300,
                Strength = 12,
            });
            w.Deposits.Add(new Deposit { Id = "deposit-ridge-iron", ZoneId = Ridge, Material = "iron ore", Remaining = 500, Quality = 40, X = 720, Z = -40 });
            return w;
        }

        public static (float X, float Z) SpawnPoint(Race race) =>
            Races.CategoryOf(race) == Category.Human ? (100f, 0f) : (300f, 0f);

        private static ZoneDefinition Zone(int index, string id, string name, PvpLevel pvp, SettlementAccess access) =>
            new ZoneDefinition(id, name, pvp, access, index * ZoneLength, -HalfWidth, (index + 1) * ZoneLength, HalfWidth);
    }
}
