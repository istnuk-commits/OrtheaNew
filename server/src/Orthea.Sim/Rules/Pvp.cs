namespace Orthea.Sim
{
    public enum Category { Human, Monster }

    public enum Race { Human, Troll, Skeleton }

    public static class Races
    {
        public static Category CategoryOf(Race race) => race == Race.Human ? Category.Human : Category.Monster;
    }

    /// <summary>The six regional PvP levels agreed with André (design doc ch. 25).</summary>
    public enum PvpLevel
    {
        /// <summary>Sanctuary: no PvP at all.</summary>
        Sanctuary = 0,
        /// <summary>Only human–monster combat, in either direction.</summary>
        CrossCategory = 1,
        /// <summary>All pairings, but unlawful human–human aggression is penalised by the local authority.</summary>
        CivicLaw = 2,
        /// <summary>Open PvP, no loot loss.</summary>
        FreeForAll = 3,
        /// <summary>Open PvP, one carried unit at risk.</summary>
        LootOne = 4,
        /// <summary>Open PvP, at most two carried or equipped units at risk.</summary>
        LootTwo = 5,
    }

    public enum SettlementAccess
    {
        /// <summary>Not a settlement, or open to both categories.</summary>
        Open,
        /// <summary>Guards attack monsters.</summary>
        HumanOnly,
        /// <summary>Guards attack humans.</summary>
        MonsterOnly,
    }

    public enum AttackVerdict
    {
        Blocked,
        Allowed,
        /// <summary>Allowed, but the attacker is penalised by the zone's civic authority.</summary>
        AllowedUnlawful,
    }

    public readonly struct Combatant
    {
        public readonly Race Race;
        public readonly string ClanId;
        public Combatant(Race race, string clanId) { Race = race; ClanId = clanId; }
        public Category Category => Races.CategoryOf(Race);
    }

    public static class PvpRules
    {
        public static AttackVerdict CanAttack(in Combatant attacker, in Combatant target, PvpLevel level)
        {
            // Clanmates never harm each other, whatever their categories (proposed rule, build plan §6).
            if (attacker.ClanId != null && attacker.ClanId == target.ClanId) return AttackVerdict.Blocked;

            bool cross = attacker.Category != target.Category;
            switch (level)
            {
                case PvpLevel.Sanctuary: return AttackVerdict.Blocked;
                case PvpLevel.CrossCategory: return cross ? AttackVerdict.Allowed : AttackVerdict.Blocked;
                case PvpLevel.CivicLaw:
                    return attacker.Category == Category.Human && target.Category == Category.Human
                        ? AttackVerdict.AllowedUnlawful
                        : AttackVerdict.Allowed;
                default: return AttackVerdict.Allowed;
            }
        }

        /// <summary>How many carried or equipped units can be lost on defeat by a player.</summary>
        public static int LootUnitsAtRisk(PvpLevel level) =>
            level == PvpLevel.LootOne ? 1 : level == PvpLevel.LootTwo ? 2 : 0;

        /// <summary>Settlement guards attack the excluded category. Clan membership does not change this.</summary>
        public static bool GuardsHostileTo(SettlementAccess access, Category category) =>
            (access == SettlementAccess.HumanOnly && category == Category.Monster) ||
            (access == SettlementAccess.MonsterOnly && category == Category.Human);
    }
}
