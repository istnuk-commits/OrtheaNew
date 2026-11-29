using System;
using System.IO;
using System.Linq;
using Orthea.Server.Persistence;
using Orthea.Sim.Content;
using Orthea.Sim.Population;
using Xunit;
using static Orthea.Sim.Content.FrozenFord;

namespace Orthea.Sim.Tests;

public class PersistenceTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "orthea-test-" + Guid.NewGuid().ToString("N"));

    public void Dispose() { if (Directory.Exists(_dir)) Directory.Delete(_dir, true); }

    public static IWorldStore[] Stores(string dir)
    {
        var pg = Environment.GetEnvironmentVariable("ORTHEA_TEST_DB");
        return string.IsNullOrEmpty(pg)
            ? new IWorldStore[] { new FileWorldStore(dir) }
            : new IWorldStore[] { new FileWorldStore(dir), new PostgresWorldStore(pg, "test-" + Guid.NewGuid().ToString("N")) };
    }

    [Fact]
    public void A_crash_mid_session_loses_and_duplicates_nothing()
    {
        foreach (var store in Stores(_dir))
        using (store)
        {
            long v = store.AcquireAuthority();
            var sim = new WorldSimulation(CreateGraph(), CreateWorld(11));
            var p = sim.EnterWorld("Edda", Race.Human);
            p.X = 500; sim.Step(); // Blackmere active with 80 individual fish
            foreach (var fish in sim.State.Creatures.Where(c => c.Species == "fish").Take(3)) fish.Health = 0;
            sim.Step();
            var beast = sim.State.Creatures.Single(c => c.Exceptional);
            beast.Scars.Add("scar from Edda");
            beast.Grudges[p.Id] = 40;

            store.Save(sim.State, v); // checkpoint taken while zones are active, then the process "crashes"

            store.AcquireAuthority();
            var loaded = store.Load()!;
            var restarted = new WorldSimulation(CreateGraph(), loaded);

            Assert.Equal(77, PopulationService.Total(restarted.State, "fish", Blackmere));
            Assert.DoesNotContain(restarted.State.Creatures, c => !c.Exceptional); // everyone back in cohorts
            var after = restarted.State.Creatures.Single(c => c.Exceptional);
            Assert.Equal("beast-grimmfang", after.Id);
            Assert.Contains("scar from Edda", after.Scars);
            Assert.Equal(40, after.Grudges[p.Id]);
            Assert.All(restarted.State.Characters, c => Assert.False(c.InWorld));
            Assert.Equal(sim.State.NextId, restarted.State.NextId);
        }
    }

    [Fact]
    public void A_stale_server_cannot_overwrite_its_replacement()
    {
        foreach (var store in Stores(_dir))
        using (store)
        {
            long old = store.AcquireAuthority();
            long replacement = store.AcquireAuthority();
            var world = CreateWorld(1);
            store.Save(world, replacement);
            Assert.Throws<AuthorityLostException>(() => store.Save(world, old));
        }
    }
}
