using System.Linq;
using Orthea.Sim.Content;
using Orthea.Sim.World;
using Xunit;
using static Orthea.Sim.Content.FrozenFord;

namespace Orthea.Sim.Tests;

public class ActivationTests
{
    private static string[] Active(ActivationSet a) => a.ActiveZones.OrderBy(z => z).ToArray();

    [Fact]
    public void Presence_activates_zone_and_direct_neighbours_only()
    {
        var a = new ActivationSet(CreateGraph());
        a.SetBodyZone("p1", Ford);
        Assert.Equal(new[] { Ford, Oldroot }.OrderBy(z => z), Active(a));
    }

    [Fact]
    public void Remote_interaction_activates_only_its_target_never_its_neighbours()
    {
        // The A-B-C-D example from design doc ch. 30.
        var a = new ActivationSet(CreateGraph());
        a.SetBodyZone("p1", Ford);
        a.SetRemote("scry1", Blackmere);
        Assert.Equal(new[] { Ford, Oldroot, Blackmere }.OrderBy(z => z), Active(a));
        Assert.False(a.IsActive(Ridge));

        a.SetBodyZone("p1", Blackmere);
        Assert.Equal(new[] { Oldroot, Blackmere, Ridge }.OrderBy(z => z), Active(a));
    }

    [Fact]
    public void One_source_leaving_does_not_deactivate_a_zone_another_still_needs()
    {
        var a = new ActivationSet(CreateGraph());
        a.SetBodyZone("p1", Ford);
        a.SetBodyZone("p2", Blackmere);
        a.SetBodyZone("p1", null);
        Assert.True(a.IsActive(Oldroot)); // still a neighbour of p2
        Assert.False(a.IsActive(Ford));
        Assert.Contains(a.ReasonsFor(Oldroot), r => r.Reason == ActivationReason.Neighbour && r.Source == "p2");
    }

    [Fact]
    public void Holds_keep_a_zone_active_after_everyone_leaves()
    {
        var a = new ActivationSet(CreateGraph());
        a.SetBodyZone("p1", Ridge);
        a.SetHold("smelt-job", Ridge);
        a.SetBodyZone("p1", null);
        Assert.Equal(new[] { Ridge }, Active(a));
        a.SetHold("smelt-job", null);
        Assert.Empty(Active(a));
    }

    [Fact]
    public void Activation_events_fire_once_per_change()
    {
        var a = new ActivationSet(CreateGraph());
        var on = new System.Collections.Generic.List<string>();
        var off = new System.Collections.Generic.List<string>();
        a.ZoneActivated += on.Add;
        a.ZoneDeactivated += off.Add;
        a.SetBodyZone("p1", Ford);
        a.SetBodyZone("p2", Ford);
        a.SetBodyZone("p1", Oldroot);
        Assert.Equal(new[] { Ford, Oldroot, Blackmere }.OrderBy(z => z), on.OrderBy(z => z));
        Assert.Empty(off);
    }
}
