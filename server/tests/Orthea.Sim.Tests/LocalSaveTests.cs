using System.Linq;
using Newtonsoft.Json;
using Orthea.Server.Persistence;
using Orthea.Sim.Content;
using Xunit;

namespace Orthea.Sim.Tests;

/// <summary>The Unity "host and play" mode saves with Newtonsoft.Json; it must round-trip exactly like the server's store.</summary>
public class LocalSaveTests
{
    [Fact]
    public void Newtonsoft_round_trip_preserves_the_whole_world()
    {
        var sim = new WorldSimulation(FrozenFord.CreateGraph(), FrozenFord.CreateWorld(99));
        var p = sim.EnterWorld("Neris", Race.Skeleton);
        p.Inventory["iron ore"] = 3;
        var beast = sim.State.Creatures.Single(c => c.Exceptional);
        beast.Scars.Add("scar from Neris");
        beast.Grudges[p.Id] = 12;
        sim.AdvanceHours(24 * 10);

        var restored = JsonConvert.DeserializeObject<WorldState>(JsonConvert.SerializeObject(sim.State))!;
        Assert.Equal(WorldJson.Serialize(sim.State), WorldJson.Serialize(restored));
    }
}
