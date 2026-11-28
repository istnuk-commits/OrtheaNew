using System.Collections.Generic;
using System.Linq;
using Orthea.Sim.World;

namespace Orthea.Sim.Population
{
    /// <summary>
    /// Moves ordinary populations between cohort counts and detailed individuals without ever
    /// multiplying or losing them (design doc ch. 30: "80 fish, catch 5, 75 return").
    /// </summary>
    public static class PopulationService
    {
        public static void Promote(WorldState world, ZoneDefinition zone)
        {
            foreach (var cohort in world.Cohorts.Where(c => c.ZoneId == zone.Id && c.Count > 0).ToList())
            {
                var stats = Species.Get(cohort.Species);
                for (int i = 0; i < cohort.Count; i++)
                {
                    string id = world.NewId(cohort.Species);
                    world.Creatures.Add(new Creature
                    {
                        Id = id,
                        Species = cohort.Species,
                        ZoneId = zone.Id,
                        CohortId = cohort.Id,
                        X = Lerp(zone.MinX + 5, zone.MaxX - 5, DeterministicRandom.Unit(world.Seed, id, world.Tick, 1)),
                        Z = Lerp(zone.MinZ + 5, zone.MaxZ - 5, DeterministicRandom.Unit(world.Seed, id, world.Tick, 2)),
                        Health = stats.Health,
                        MaxHealth = stats.Health,
                    });
                }
                cohort.Count = 0;
            }
        }

        public static void Demote(WorldState world, string zoneId)
        {
            var returning = world.Creatures.Where(c => c.ZoneId == zoneId && !c.Exceptional).ToList();
            foreach (var creature in returning)
            {
                if (creature.Health > 0)
                    CohortFor(world, creature.Species, zoneId, creature.CohortId).Count++;
                world.Creatures.Remove(creature);
            }
        }

        /// <summary>Total living members of a species in a zone, in whichever representation.</summary>
        public static int Total(WorldState world, string species, string zoneId) =>
            world.Cohorts.Where(c => c.Species == species && c.ZoneId == zoneId).Sum(c => c.Count) +
            world.Creatures.Count(c => c.Species == species && c.ZoneId == zoneId && c.Health > 0 && !c.Exceptional);

        private static Cohort CohortFor(WorldState world, string species, string zoneId, string preferredId)
        {
            var cohort = world.Cohorts.FirstOrDefault(c => c.Id == preferredId && c.ZoneId == zoneId)
                ?? world.Cohorts.FirstOrDefault(c => c.Species == species && c.ZoneId == zoneId);
            if (cohort != null) return cohort;
            // A creature that wandered into a zone with no habitat record founds a small cohort there.
            cohort = new Cohort { Id = world.NewId("cohort"), Species = species, ZoneId = zoneId, Capacity = 0, GrowthRate = 0 };
            world.Cohorts.Add(cohort);
            return cohort;
        }

        private static float Lerp(float a, float b, double t) => (float)(a + (b - a) * t);
    }

    public sealed class SpeciesStats
    {
        public string Id { get; }
        public int Health { get; }
        public float Speed { get; }
        public bool Prey { get; }
        public SpeciesStats(string id, int health, float speed, bool prey) { Id = id; Health = health; Speed = speed; Prey = prey; }
    }

    public static class Species
    {
        private static readonly Dictionary<string, SpeciesStats> All = new Dictionary<string, SpeciesStats>
        {
            ["fish"] = new SpeciesStats("fish", 5, 1.5f, true),
            ["deer"] = new SpeciesStats("deer", 30, 3f, true),
            ["wolf"] = new SpeciesStats("wolf", 45, 4f, false),
            ["trollwolf"] = new SpeciesStats("trollwolf", 300, 3.5f, false),
        };

        public static SpeciesStats Get(string id) => All[id];
    }
}
