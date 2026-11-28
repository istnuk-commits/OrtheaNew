using Orthea.Sim;

namespace Orthea.Server;

/// <summary>Headless wandering players for the first load numbers (build plan §3: "16 bots").</summary>
public static class Bots
{
    public static void Add(WorldSimulation sim, int count)
    {
        for (int i = 0; i < count; i++)
        {
            var race = (Race)(i % 3);
            var c = sim.EnterWorld($"bot{i:00}", race);
            float angle = i * 2.399f;
            sim.SetInput(c.Id, new PlayerInput(MathF.Cos(angle), MathF.Sin(angle) * 0.3f, attack: i % 2 == 0));
        }
        Console.WriteLine($"[orthea] added {count} bots");
    }
}
