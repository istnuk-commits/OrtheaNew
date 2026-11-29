using System;
using System.Linq;
using Orthea.Sim.World;

namespace Orthea.Sim.Population
{
    /// <summary>
    /// Simplified simulation for zones outside the fully active set. It advances in fixed one-hour
    /// steps keyed by step index, so the outcome does not depend on when or how often it is processed.
    /// </summary>
    public static class RegionalSimulation
    {
        public const double HoursPerStep = 1.0;

        /// <summary>
        /// Advance every inactive zone up to the world's current time. Steps run in time order across
        /// all zones (step-major), so effects that cross zones such as migration resolve identically
        /// whether an hour or a month is processed at once.
        /// </summary>
        public static void CatchUp(WorldState world, ZoneGraph graph, ActivationSet activation)
        {
            long target = (long)Math.Floor(world.WorldHours / HoursPerStep);
            var zones = graph.Zones.OrderBy(z => z.Id, StringComparer.Ordinal).ToList();

            long first = long.MaxValue;
            foreach (var zone in zones)
            {
                world.RegionalStep.TryGetValue(zone.Id, out long done);
                if (activation.IsActive(zone.Id))
                {
                    // Detailed simulation owns this zone's time; regional steps are not replayed later.
                    world.RegionalStep[zone.Id] = Math.Max(done, target);
                    continue;
                }
                first = Math.Min(first, done + 1);
            }

            for (long step = first; step <= target; step++)
            {
                foreach (var zone in zones)
                {
                    if (activation.IsActive(zone.Id)) continue;
                    world.RegionalStep.TryGetValue(zone.Id, out long done);
                    if (done >= step) continue;
                    Step(world, graph, activation, zone, step);
                    world.RegionalStep[zone.Id] = step;
                }
            }
        }

        private static void Step(WorldState world, ZoneGraph graph, ActivationSet activation, ZoneDefinition zone, long step)
        {
            ulong seed = world.Seed;
            double hours = step * HoursPerStep;

            foreach (var cohort in world.Cohorts.Where(c => c.ZoneId == zone.Id).OrderBy(c => c.Id, StringComparer.Ordinal).ToList())
            {
                // Logistic growth from actual members only: an empty habitat does not refill itself.
                if (cohort.Capacity > 0 && cohort.Count > 0 && cohort.Count < cohort.Capacity)
                {
                    double expected = cohort.GrowthRate * cohort.Count * (1.0 - (double)cohort.Count / cohort.Capacity);
                    int births = (int)Math.Floor(expected);
                    if (DeterministicRandom.Unit(seed, cohort.Id, step, 10) < expected - births) births++;
                    cohort.Count = Math.Min(cohort.Capacity, cohort.Count + births);
                }

                // Wolves hunt deer that share their zone.
                if (cohort.Species == "wolf" && cohort.Count > 0)
                {
                    var prey = world.Cohorts.FirstOrDefault(c => c.ZoneId == zone.Id && c.Species == "deer" && c.Count > 0);
                    if (prey != null && DeterministicRandom.Unit(seed, cohort.Id, step, 11) < 0.04 * cohort.Count)
                        prey.Count--;
                }

                // A full habitat pushes some members into a neighbouring habitat with room.
                if (cohort.Capacity > 0 && cohort.Count >= cohort.Capacity && DeterministicRandom.Unit(seed, cohort.Id, step, 12) < 0.2)
                    Migrate(world, graph, activation, cohort, Math.Max(1, cohort.Count / 10), hours);
            }

            foreach (var beast in world.Creatures.Where(c => c.Exceptional && c.ZoneId == zone.Id).OrderBy(c => c.Id, StringComparer.Ordinal).ToList())
                ExceptionalStep(world, graph, activation, zone, beast, step, hours);
        }

        private static void Migrate(WorldState world, ZoneGraph graph, ActivationSet activation, Cohort from, int amount, double hours)
        {
            foreach (var n in graph.Neighbours(from.ZoneId).OrderBy(z => z, StringComparer.Ordinal))
            {
                if (activation.IsActive(n)) continue; // arrivals into detailed zones are a later milestone
                var to = world.Cohorts.FirstOrDefault(c => c.ZoneId == n && c.Species == from.Species && c.Capacity > c.Count);
                if (to == null) continue;
                int moved = Math.Min(amount, to.Capacity - to.Count);
                // Subtract from the origin before crediting the destination.
                from.Count -= moved;
                to.Count += moved;
                world.History.Add(new WorldEvent { AtHours = hours, ZoneId = n, Kind = "migration", Text = $"{moved} {from.Species} arrived from {graph.Get(from.ZoneId).Name}" });
                amount -= moved;
                if (amount <= 0) return;
            }
        }

        private static void ExceptionalStep(WorldState world, ZoneGraph graph, ActivationSet activation, ZoneDefinition zone, Creature beast, long step, double hours)
        {
            ulong seed = world.Seed;
            beast.Health = Math.Min(beast.MaxHealth, beast.Health + 5);

            var prey = world.Cohorts
                .Where(c => c.ZoneId == zone.Id && c.Count > 0 && Species.Get(c.Species).Prey)
                .OrderBy(c => c.Id, StringComparer.Ordinal)
                .FirstOrDefault();

            if (prey != null)
            {
                if (DeterministicRandom.Unit(seed, beast.Id, step, 20) < 0.25)
                {
                    prey.Count--;
                    beast.MealsSinceGrowth++;
                    if (beast.MealsSinceGrowth >= 12)
                    {
                        beast.MealsSinceGrowth = 0;
                        beast.Strength++;
                        beast.MaxHealth += 20;
                        world.History.Add(new WorldEvent { AtHours = hours, ZoneId = zone.Id, Kind = "growth", Text = $"{beast.Name} has grown stronger on {prey.Species}" });
                    }
                }
                return;
            }

            // Nothing left to eat: it goes looking elsewhere, leaving tracks behind.
            if (DeterministicRandom.Unit(seed, beast.Id, step, 21) < 0.15)
            {
                var options = graph.Neighbours(zone.Id).Where(n => !activation.IsActive(n)).OrderBy(n => n, StringComparer.Ordinal).ToList();
                if (options.Count == 0) return;
                string target = options[DeterministicRandom.Range(seed, beast.Id, step, 22, 0, options.Count)];
                var dest = graph.Get(target);
                beast.ZoneId = target;
                beast.X = (dest.MinX + dest.MaxX) / 2f;
                beast.Z = (dest.MinZ + dest.MaxZ) / 2f;
                world.History.Add(new WorldEvent { AtHours = hours, ZoneId = zone.Id, Kind = "tracks", Text = $"Huge tracks lead out of {zone.Name} towards {dest.Name}" });
            }
        }
    }
}
