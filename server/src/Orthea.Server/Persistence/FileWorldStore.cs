using Orthea.Sim.World;

namespace Orthea.Server.Persistence;

/// <summary>
/// Zero-setup store for local play: one JSON checkpoint plus an authority file, written atomically by rename.
/// Use PostgreSQL (ORTHEA_DB) for anything shared.
/// </summary>
public sealed class FileWorldStore : IWorldStore
{
    private readonly string _worldPath;
    private readonly string _authorityPath;

    public FileWorldStore(string directory)
    {
        Directory.CreateDirectory(directory);
        _worldPath = Path.Combine(directory, "world.json");
        _authorityPath = Path.Combine(directory, "authority.txt");
    }

    public long AcquireAuthority()
    {
        long next = ReadAuthority() + 1;
        WriteAtomic(_authorityPath, next.ToString());
        return next;
    }

    public WorldState? Load() => File.Exists(_worldPath) ? WorldJson.Deserialize(File.ReadAllText(_worldPath)) : null;

    public void Save(WorldState world, long authorityVersion)
    {
        long current = ReadAuthority();
        if (current != authorityVersion) throw new AuthorityLostException(authorityVersion, current);
        WriteAtomic(_worldPath, WorldJson.Serialize(world));
    }

    private long ReadAuthority() => File.Exists(_authorityPath) && long.TryParse(File.ReadAllText(_authorityPath), out var v) ? v : 0;

    private static void WriteAtomic(string path, string content)
    {
        string tmp = path + ".tmp";
        File.WriteAllText(tmp, content);
        File.Move(tmp, path, overwrite: true);
    }

    public void Dispose() { }
}
