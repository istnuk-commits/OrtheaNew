using System;
using System.Collections.Generic;
using System.Linq;
using Orthea.Sim.Content;
using Orthea.Sim.Population;
using Orthea.Sim.World;

namespace Orthea.Sim
{
    /// <summary>
    /// The authoritative simulation of one realm. Network-free so it can run in tests,
    /// on the server and (later) as a client-side preview.
    /// </summary>
    public sealed class WorldSimulation
    {
        public const int TicksPerSecond = 20;
        public const float TickSeconds = 1f / TicksPerSecond;
        /// <summary>Placeholder logout rule (build plan §3): a disconnected body stays in the world this long.</summary>
        public const int DisconnectedBodySeconds = 30;
        public const float AttackRange = 2.5f;
        public const float AttackCooldownSeconds = 0.8f;

        public ZoneGraph Graph { get; }
        public WorldState State { get; }
        public ActivationSet Activation { get; }
        /// <summary>How many game hours pass per real second.</summary>
        public double GameHoursPerSecond { get; }

        private readonly Dictionary<string, PlayerInput> _inputs = new Dictionary<string, PlayerInput>();
        private readonly Dictionary<string, long> _nextAttackTick = new Dictionary<string, long>();

        public WorldSimulation(ZoneGraph graph, WorldState state, double gameHoursPerSecond = 1.0 / 60.0)
        {
            Graph = graph;
            State = state;
            GameHoursPerSecond = gameHoursPerSecond;
            Activation = new ActivationSet(graph);
            Activation.ZoneActivated += z => PopulationService.Promote(State, Graph.Get(z));
            Activation.ZoneDeactivated += z => PopulationService.Demote(State, z);
            RestoreAfterLoad();
        }

        /// <summary>
        /// A loaded world starts with no zone fully active. Any detailed individuals saved mid-session
        /// return to their cohorts, and bodies from a crashed session leave the world.
        /// </summary>
        private void RestoreAfterLoad()
        {
            foreach (var zone in State.Creatures.Where(c => !c.Exceptional).Select(c => c.ZoneId).Distinct().ToList())
                PopulationService.Demote(State, zone);
            foreach (var c in State.Characters) { c.InWorld = false; c.DepartsAtTick = null; }
            foreach (var zone in Graph.Zones)
                if (!State.RegionalStep.ContainsKey(zone.Id))
                    State.RegionalStep[zone.Id] = (long)Math.Floor(State.WorldHours / RegionalSimulation.HoursPerStep);
        }

        // ---- Players --------------------------------------------------------------------------

        /// <summary>Enter the world with an existing character of this name, or create one.</summary>
        public Character EnterWorld(string name, Race race)
        {
            var c = State.Characters.FirstOrDefault(x => string.Equals(x.Name, name, StringComparison.OrdinalIgnoreCase));
            if (c == null)
            {
                var (sx, sz) = FrozenFord.SpawnPoint(race);
                c = new Character { Id = State.NewId("char"), Name = name, Race = race, X = sx, Z = sz };
                State.Characters.Add(c);
            }
            // Reconnection returns to the same body if it is still in the world.
            c.DepartsAtTick = null;
            c.InWorld = true;
            c.ZoneId = Graph.ZoneAt(c.X, c.Z)?.Id ?? FrozenFord.Ford;
            Activation.SetBodyZone(c.Id, c.ZoneId);
            return c;
        }

        public void Disconnect(string characterId)
        {
            var c = Find(characterId);
            if (c == null || !c.InWorld) return;
            _inputs.Remove(characterId);
            c.DepartsAtTick = State.Tick + DisconnectedBodySeconds * TicksPerSecond;
        }

        public void SetInput(string characterId, PlayerInput input) => _inputs[characterId] = input;

        public Character Find(string characterId) => State.Characters.FirstOrDefault(c => c.Id == characterId);

        // ---- Ticking --------------------------------------------------------------------------

        public void Step()
        {
            State.Tick++;
            State.WorldHours += GameHoursPerSecond * TickSeconds;

            foreach (var c in State.Characters.Where(c => c.InWorld).ToList())
            {
                if (c.DepartsAtTick.HasValue && State.Tick >= c.DepartsAtTick.Value)
                {
                    c.InWorld = false;
                    c.DepartsAtTick = null;
                    Activation.SetBodyZone(c.Id, null);
                    continue;
                }
                StepCharacter(c);
            }

            foreach (var creature in State.Creatures.Where(x => Activation.IsActive(x.ZoneId) && x.Health > 0).ToList())
                StepCreature(creature);
            State.Creatures.RemoveAll(x => x.Health <= 0 && !x.Exceptional);

            RegionalSimulation.CatchUp(State, Graph, Activation);
        }

        /// <summary>Let time pass with no detailed play, for tests and offline catch-up.</summary>
        public void AdvanceHours(double hours)
        {
            State.WorldHours += hours;
            RegionalSimulation.CatchUp(State, Graph, Activation);
        }

        private void StepCharacter(Character c)
        {
            _inputs.TryGetValue(c.Id, out var input);
            float x = c.X, z = c.Z;
            Movement.Apply(ref x, ref z, input.MoveX, input.MoveZ, TickSeconds,
                0, -FrozenFord.HalfWidth, FrozenFord.ZoneLength * 4 - 0.01f, FrozenFord.HalfWidth - 0.01f);
            c.X = x; c.Z = z;

            var zone = Graph.ZoneAt(x, z);
            if (zone != null && zone.Id != c.ZoneId)
            {
                c.ZoneId = zone.Id;
                Activation.SetBodyZone(c.Id, zone.Id);
            }
            zone = Graph.Get(c.ZoneId);

            // Segregated settlements: the guards attack the excluded category, whatever the clan.
            if (PvpRules.GuardsHostileTo(zone.Settlement, Races.CategoryOf(c.Race)) && State.Tick % TicksPerSecond == 0)
                Damage(c, 5);

            if (input.Attack) TryAttack(c, zone);
        }

        private void TryAttack(Character attacker, ZoneDefinition zone)
        {
            if (_nextAttackTick.TryGetValue(attacker.Id, out long next) && State.Tick < next) return;
            _nextAttackTick[attacker.Id] = State.Tick + (long)(AttackCooldownSeconds * TicksPerSecond);
            int damage = attacker.Race == Race.Troll ? 14 : attacker.Race == Race.Skeleton ? 9 : 10;

            var me = new Combatant(attacker.Race, attacker.ClanId);
            var player = State.Characters
                .Where(o => o.InWorld && o.Id != attacker.Id && o.ZoneId == zone.Id && Dist(o.X, o.Z, attacker.X, attacker.Z) <= AttackRange)
                .Where(o => PvpRules.CanAttack(me, new Combatant(o.Race, o.ClanId), zone.Pvp) != AttackVerdict.Blocked)
                .OrderBy(o => Dist(o.X, o.Z, attacker.X, attacker.Z))
                .FirstOrDefault();
            var creature = State.Creatures
                .Where(o => o.ZoneId == zone.Id && o.Health > 0 && Dist(o.X, o.Z, attacker.X, attacker.Z) <= AttackRange)
                .OrderBy(o => Dist(o.X, o.Z, attacker.X, attacker.Z))
                .FirstOrDefault();

            if (creature != null && (player == null || Dist(creature.X, creature.Z, attacker.X, attacker.Z) <= Dist(player.X, player.Z, attacker.X, attacker.Z)))
            {
                HitCreature(attacker, creature, damage);
            }
            else if (player != null)
            {
                if (PvpRules.CanAttack(me, new Combatant(player.Race, player.ClanId), zone.Pvp) == AttackVerdict.AllowedUnlawful)
                    attacker.CivicOffences++;
                Damage(player, damage);
            }
        }

        private void HitCreature(Character attacker, Creature creature, int damage)
        {
            if (!creature.Exceptional)
            {
                creature.Health -= damage;
                if (creature.Health <= 0)
                    attacker.Inventory[creature.Species + " carcass"] = attacker.Inventory.TryGetValue(creature.Species + " carcass", out int n) ? n + 1 : 1;
                return;
            }

            // An exceptional creature remembers who hurt it, and escapes scarred rather than dying in this spike.
            creature.Grudges[attacker.Id] = (creature.Grudges.TryGetValue(attacker.Id, out int g) ? g : 0) + damage;
            creature.Health -= damage;
            if (creature.Health <= creature.MaxHealth / 7)
            {
                creature.Health = creature.MaxHealth / 7;
                string scar = $"scar from {attacker.Name}";
                if (!creature.Scars.Contains(scar))
                {
                    creature.Scars.Add(scar);
                    State.History.Add(new WorldEvent { AtHours = State.WorldHours, ZoneId = creature.ZoneId, Kind = "scar", Text = $"{creature.Name} fled, carrying a {scar}" });
                }
                var zone = Graph.Get(creature.ZoneId);
                creature.X = zone.MaxX - 10;
                creature.Z = zone.MinZ + 10;
            }
        }

        private void StepCreature(Creature creature)
        {
            var zone = Graph.Get(creature.ZoneId);
            var stats = Species.Get(creature.Species);

            Character target = null;
            if (creature.Exceptional && zone.Pvp != PvpLevel.Sanctuary)
            {
                // Hunt the nearest player in reach; a remembered enemy is preferred.
                target = State.Characters
                    .Where(c => c.InWorld && c.ZoneId == zone.Id && Dist(c.X, c.Z, creature.X, creature.Z) < 25f)
                    .OrderByDescending(c => creature.Grudges.ContainsKey(c.Id))
                    .ThenBy(c => Dist(c.X, c.Z, creature.X, creature.Z))
                    .FirstOrDefault();
            }

            float dx, dz;
            if (target != null)
            {
                dx = target.X - creature.X; dz = target.Z - creature.Z;
                if (Dist(target.X, target.Z, creature.X, creature.Z) <= 2f)
                {
                    dx = dz = 0;
                    if (State.Tick % (TicksPerSecond * 3 / 2) == 0) Damage(target, creature.Strength);
                }
            }
            else
            {
                // Wander: change heading every three seconds, deterministically.
                long epoch = State.Tick / (TicksPerSecond * 3);
                double angle = DeterministicRandom.Unit(State.Seed, creature.Id, epoch, 30) * Math.PI * 2;
                bool rest = DeterministicRandom.Unit(State.Seed, creature.Id, epoch, 31) < 0.4;
                dx = rest ? 0 : (float)Math.Cos(angle);
                dz = rest ? 0 : (float)Math.Sin(angle);
            }

            float x = creature.X, z = creature.Z;
            Movement.Apply(ref x, ref z, dx, dz, TickSeconds, zone.MinX + 1, zone.MinZ + 1, zone.MaxX - 1, zone.MaxZ - 1, stats.Speed);
            creature.X = x; creature.Z = z;
        }

        private void Damage(Character c, int amount)
        {
            c.Health -= amount;
            if (c.Health > 0) return;
            // Placeholder defeat: return to the starting area at full health. Real recovery rules come later.
            var (sx, sz) = FrozenFord.SpawnPoint(c.Race);
            c.Health = 100;
            c.X = sx; c.Z = sz;
            c.ZoneId = Graph.ZoneAt(sx, sz).Id;
            Activation.SetBodyZone(c.Id, c.ZoneId);
        }

        private static float Dist(float ax, float az, float bx, float bz)
        {
            float dx = ax - bx, dz = az - bz;
            return (float)Math.Sqrt(dx * dx + dz * dz);
        }
    }

    public struct PlayerInput
    {
        public float MoveX;
        public float MoveZ;
        public bool Attack;
        public PlayerInput(float moveX, float moveZ, bool attack) { MoveX = moveX; MoveZ = moveZ; Attack = attack; }
    }
}
