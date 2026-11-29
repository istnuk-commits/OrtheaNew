using System.Linq;
using Orthea.Server.Persistence;
using Orthea.Sim.Content;
using Orthea.Sim.Population;
using Xunit;
using static Orthea.Sim.Content.FrozenFord;

namespace Orthea.Sim.Tests;

public class PopulationTests
{
    private static WorldSimulation NewSim(ulong seed = 42) => new(CreateGraph(), CreateWorld(seed));

    private static void WalkTo(WorldSimulation sim, Character c, float x)
    {
        // Teleport for tests, then let one tick register the zone change.
        c.X = x; c.Z = 0;
        sim.Step();
    }

    [Fact]
    public void Eighty_fish_catch_five_seventy_five_return()
    {
        var sim = NewSim();
        var p = sim.EnterWorld("Tester", Race.Human);
        WalkTo(sim, p, 500); // Blackmere

        Assert.Equal(80, sim.State.Creatures.Count(c => c.Species == "fish"));
        Assert.Equal(0, sim.State.Cohorts.Single(c => c.Species == "fish").Count);

        foreach (var fish in sim.State.Creatures.Where(c => c.Species == "fish").Take(5)) fish.Health = 0;
        sim.Step(); // removes the dead

        WalkTo(sim, p, 100); // back to the Ford: Blackmere leaves full simulation
        Assert.DoesNotContain(sim.State.Creatures, c => c.Species == "fish");
        Assert.Equal(75, sim.State.Cohorts.Single(c => c.Species == "fish").Count);
    }

    [Fact]
    public void Repeated_activation_never_multiplies_creatures()
    {
        var sim = NewSim();
        var p = sim.EnterWorld("Tester", Race.Human);
        for (int i = 0; i < 20; i++)
        {
            WalkTo(sim, p, 500);
            WalkTo(sim, p, 100);
        }
        Assert.Equal(80, PopulationService.Total(sim.State, "fish", Blackmere));
    }

    [Fact]
    public void Unvisited_zones_keep_changing_and_respect_habitat_capacity()
    {
        var sim = NewSim();
        sim.AdvanceHours(24 * 30);
        int fish = PopulationService.Total(sim.State, "fish", Blackmere);
        Assert.True(fish > 80, $"fish should have grown, got {fish}");
        Assert.True(fish <= 120);
        Assert.All(sim.State.Cohorts.Where(c => c.Capacity > 0), c => Assert.True(c.Count <= c.Capacity));
    }

    [Fact]
    public void Regional_outcome_does_not_depend_on_processing_cadence()
    {
        var once = NewSim(7);
        once.AdvanceHours(24 * 20);

        var often = NewSim(7);
        for (int i = 0; i < 24 * 20 * 4; i++) often.AdvanceHours(0.25);

        Assert.Equal(WorldJson.Serialize(once.State), WorldJson.Serialize(often.State));
    }

    [Fact]
    public void The_exceptional_creature_grows_and_wanders_while_nobody_watches()
    {
        var sim = NewSim(3);
        var beast = sim.State.Creatures.Single(c => c.Exceptional);
        int startStrength = beast.Strength;

        sim.AdvanceHours(24 * 60);

        var after = sim.State.Creatures.Single(c => c.Exceptional);
        Assert.Same(beast, after); // same individual, never recreated
        Assert.True(after.Strength > startStrength, "Grimmfang should have grown stronger by hunting");
        Assert.Contains(sim.State.History, e => e.Kind == "growth");
    }

    [Fact]
    public void Active_zones_are_not_replayed_by_regional_simulation_later()
    {
        var sim = NewSim();
        var p = sim.EnterWorld("Tester", Race.Human);
        WalkTo(sim, p, 500); // Blackmere active
        sim.AdvanceHours(48);
        long step = sim.State.RegionalStep[Blackmere];
        WalkTo(sim, p, 100);
        sim.AdvanceHours(0.01);
        Assert.Equal(step, sim.State.RegionalStep[Blackmere]);
        Assert.Equal(80, PopulationService.Total(sim.State, "fish", Blackmere));
    }
}
