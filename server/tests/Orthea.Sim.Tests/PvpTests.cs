using Xunit;

namespace Orthea.Sim.Tests;

public class PvpTests
{
    private static readonly Combatant HumanA = new(Race.Human, null);
    private static readonly Combatant HumanB = new(Race.Human, null);
    private static readonly Combatant Troll = new(Race.Troll, null);
    private static readonly Combatant Skeleton = new(Race.Skeleton, null);

    [Theory]
    [InlineData(PvpLevel.Sanctuary, AttackVerdict.Blocked, AttackVerdict.Blocked, AttackVerdict.Blocked)]
    [InlineData(PvpLevel.CrossCategory, AttackVerdict.Allowed, AttackVerdict.Blocked, AttackVerdict.Blocked)]
    [InlineData(PvpLevel.CivicLaw, AttackVerdict.Allowed, AttackVerdict.AllowedUnlawful, AttackVerdict.Allowed)]
    [InlineData(PvpLevel.FreeForAll, AttackVerdict.Allowed, AttackVerdict.Allowed, AttackVerdict.Allowed)]
    [InlineData(PvpLevel.LootTwo, AttackVerdict.Allowed, AttackVerdict.Allowed, AttackVerdict.Allowed)]
    public void Levels_follow_the_agreed_table(PvpLevel level, AttackVerdict humanOnMonster, AttackVerdict humanOnHuman, AttackVerdict monsterOnMonster)
    {
        Assert.Equal(humanOnMonster, PvpRules.CanAttack(HumanA, Troll, level));
        Assert.Equal(humanOnMonster, PvpRules.CanAttack(Troll, HumanA, level));
        Assert.Equal(humanOnHuman, PvpRules.CanAttack(HumanA, HumanB, level));
        Assert.Equal(monsterOnMonster, PvpRules.CanAttack(Troll, Skeleton, level));
    }

    [Fact]
    public void Clanmates_never_harm_each_other_even_across_categories()
    {
        var human = new Combatant(Race.Human, "clan-1");
        var troll = new Combatant(Race.Troll, "clan-1");
        Assert.Equal(AttackVerdict.Blocked, PvpRules.CanAttack(human, troll, PvpLevel.LootTwo));
        Assert.Equal(AttackVerdict.Allowed, PvpRules.CanAttack(human, new Combatant(Race.Troll, "clan-2"), PvpLevel.CrossCategory));
    }

    [Fact]
    public void Loot_at_risk_and_segregated_settlements()
    {
        Assert.Equal(0, PvpRules.LootUnitsAtRisk(PvpLevel.FreeForAll));
        Assert.Equal(1, PvpRules.LootUnitsAtRisk(PvpLevel.LootOne));
        Assert.Equal(2, PvpRules.LootUnitsAtRisk(PvpLevel.LootTwo));
        Assert.True(PvpRules.GuardsHostileTo(SettlementAccess.HumanOnly, Category.Monster));
        Assert.False(PvpRules.GuardsHostileTo(SettlementAccess.HumanOnly, Category.Human));
        Assert.True(PvpRules.GuardsHostileTo(SettlementAccess.MonsterOnly, Category.Human));
        Assert.False(PvpRules.GuardsHostileTo(SettlementAccess.Open, Category.Monster));
    }
}
