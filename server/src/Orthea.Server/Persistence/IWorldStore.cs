using System.Text.Json;
using Orthea.Sim.World;

namespace Orthea.Server.Persistence;

/// <summary>
/// Durable storage for one realm. Writes are fenced by an authority version:
/// once a newer server process has acquired authority, saves from an older one are rejected,
/// so a stale process can never spend the same resources as its replacement (design doc ch. 30).
/// </summary>
public interface IWorldStore : IDisposable
{
    /// <summary>Claim authority over the realm. Returns the new authority version.</summary>
    long AcquireAuthority();

    /// <summary>Load the latest saved world, or null if the realm has never been saved.</summary>
    WorldState? Load();

    /// <summary>Atomically save a checkpoint. Throws <see cref="AuthorityLostException"/> if authority has moved on.</summary>
    void Save(WorldState world, long authorityVersion);
}

public sealed class AuthorityLostException(long mine, long current)
    : Exception($"Authority version {mine} is stale; the realm is now owned by version {current}.");

public static class WorldJson
{
    public static readonly JsonSerializerOptions Options = new() { WriteIndented = false, IncludeFields = false };

    public static string Serialize(WorldState world) => JsonSerializer.Serialize(world, Options);
    public static WorldState Deserialize(string json) => JsonSerializer.Deserialize<WorldState>(json, Options)
        ?? throw new InvalidDataException("World checkpoint is empty");
}
