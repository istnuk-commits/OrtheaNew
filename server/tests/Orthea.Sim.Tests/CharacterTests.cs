using System.Linq;
using Orthea.Sim.Content;
using Xunit;
using static Orthea.Sim.Content.FrozenFord;

namespace Orthea.Sim.Tests;

public class CharacterTests
{
    [Fact]
    public void A_disconnected_body_stays_thirty_seconds_and_keeps_its_zones_active()
    {
        var sim = new WorldSimulation(CreateGraph(), CreateWorld(5));
        var p = sim.EnterWorld("Rowan", Race.Human);
        sim.Disconnect(p.Id);
        for (int i = 0; i < WorldSimulation.TicksPerSecond * 29; i++) sim.Step();
        Assert.True(p.InWorld);
        Assert.True(sim.Activation.IsActive(Ford));
        for (int i = 0; i < WorldSimulation.TicksPerSecond * 2; i++) sim.Step();
        Assert.False(p.InWorld);
        Assert.Empty(sim.Activation.ActiveZones);
    }

    [Fact]
    public void Reconnecting_returns_to_the_same_body()
    {
        var sim = new WorldSimulation(CreateGraph(), CreateWorld(5));
        var p = sim.EnterWorld("Rowan", Race.Human);
        p.X = 150;
        sim.Disconnect(p.Id);
        sim.Step();
        var again = sim.EnterWorld("rowan", Race.Troll);
        Assert.Same(p, again);
        Assert.Equal(Race.Human, again.Race);
        Assert.Null(again.DepartsAtTick);
        Assert.Single(sim.State.Characters);
    }

    [Fact]
    public void Guards_in_a_human_only_village_attack_monsters_but_not_humans()
    {
        var sim = new WorldSimulation(CreateGraph(), CreateWorld(5));
        var troll = sim.EnterWorld("Grub", Race.Troll);
        var human = sim.EnterWorld("Mira", Race.Human);
        troll.X = 150; troll.Z = 0;
        for (int i = 0; i < WorldSimulation.TicksPerSecond * 3; i++) sim.Step();
        Assert.True(troll.Health < 100);
        Assert.Equal(100, human.Health);
    }

    [Fact]
    public void Civic_law_records_an_offence_for_human_on_human_attacks()
    {
        var sim = new WorldSimulation(CreateGraph(), CreateWorld(5));
        var a = sim.EnterWorld("A", Race.Human);
        var b = sim.EnterWorld("B", Race.Human);
        a.X = 450; a.Z = 90; b.X = 451; b.Z = 90; // Blackmere, away from the fish
        sim.Step();
        foreach (var f in sim.State.Creatures.Where(c => c.ZoneId == Blackmere)) { f.X = 590; f.Z = -90; }
        sim.SetInput(a.Id, new PlayerInput(0, 0, attack: true));
        sim.Step();
        Assert.Equal(1, a.CivicOffences);
        Assert.Equal(90, b.Health);
    }
}
