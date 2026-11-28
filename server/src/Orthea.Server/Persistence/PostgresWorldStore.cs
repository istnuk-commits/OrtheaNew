using Npgsql;
using Orthea.Sim.World;

namespace Orthea.Server.Persistence;

/// <summary>
/// PostgreSQL store. Milestone 0 keeps one fenced checkpoint row per realm plus a history table;
/// per-operation transactions for harvests, trades and claims arrive with the first playable.
/// </summary>
public sealed class PostgresWorldStore : IWorldStore
{
    private readonly NpgsqlDataSource _db;
    private readonly string _realm;

    public PostgresWorldStore(string connectionString, string realm = "merevale")
    {
        _db = NpgsqlDataSource.Create(connectionString);
        _realm = realm;
        Migrate();
    }

    private void Migrate()
    {
        using var cmd = _db.CreateCommand("""
            CREATE TABLE IF NOT EXISTS realm_authority (
                realm TEXT PRIMARY KEY,
                version BIGINT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS realm_checkpoint (
                realm TEXT PRIMARY KEY REFERENCES realm_authority(realm),
                authority_version BIGINT NOT NULL,
                tick BIGINT NOT NULL,
                world_hours DOUBLE PRECISION NOT NULL,
                saved_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                state JSONB NOT NULL
            );
            """);
        cmd.ExecuteNonQuery();
    }

    public long AcquireAuthority()
    {
        using var cmd = _db.CreateCommand("""
            INSERT INTO realm_authority (realm, version) VALUES ($1, 1)
            ON CONFLICT (realm) DO UPDATE SET version = realm_authority.version + 1
            RETURNING version;
            """);
        cmd.Parameters.AddWithValue(_realm);
        return (long)cmd.ExecuteScalar()!;
    }

    public WorldState? Load()
    {
        using var cmd = _db.CreateCommand("SELECT state::text FROM realm_checkpoint WHERE realm = $1");
        cmd.Parameters.AddWithValue(_realm);
        return cmd.ExecuteScalar() is string json ? WorldJson.Deserialize(json) : null;
    }

    public void Save(WorldState world, long authorityVersion)
    {
        using var conn = _db.OpenConnection();
        using var tx = conn.BeginTransaction();

        // Lock the authority row so a newer owner cannot slip in between the check and the write.
        long current;
        using (var check = new NpgsqlCommand("SELECT version FROM realm_authority WHERE realm = $1 FOR UPDATE", conn, tx))
        {
            check.Parameters.AddWithValue(_realm);
            current = (long)check.ExecuteScalar()!;
        }
        if (current != authorityVersion) throw new AuthorityLostException(authorityVersion, current);

        using (var save = new NpgsqlCommand("""
            INSERT INTO realm_checkpoint (realm, authority_version, tick, world_hours, state)
            VALUES ($1, $2, $3, $4, $5::jsonb)
            ON CONFLICT (realm) DO UPDATE SET authority_version = EXCLUDED.authority_version,
                tick = EXCLUDED.tick, world_hours = EXCLUDED.world_hours, saved_at = now(), state = EXCLUDED.state;
            """, conn, tx))
        {
            save.Parameters.AddWithValue(_realm);
            save.Parameters.AddWithValue(authorityVersion);
            save.Parameters.AddWithValue(world.Tick);
            save.Parameters.AddWithValue(world.WorldHours);
            save.Parameters.AddWithValue(WorldJson.Serialize(world));
            save.ExecuteNonQuery();
        }
        tx.Commit();
    }

    public void Dispose() => _db.Dispose();
}
