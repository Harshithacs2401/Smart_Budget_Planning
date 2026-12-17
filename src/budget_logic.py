"""
BudgetPlanner - Budget allocation logic

Priority-based needs/wants allocation, shared by the
Streamlit app. Same rules as Budget_Planner.py:

    spendable = budget - savings goal
    needs are funded first, highest priority first,
    then wants, highest priority first.
    An item is funded only if it fits in what is left.
    Anything left over is added to savings.
"""

from dataclasses import dataclass, field


@dataclass
class Item:
    name: str
    priority: int
    cost: float
    kind: str  # "Need" or "Want"


@dataclass
class Plan:
    budget: float
    savings_goal: float
    funded: list = field(default_factory=list)
    unfunded: list = field(default_factory=list)
    steps: list = field(default_factory=list)  # (item, remaining_after)

    @property
    def spent(self):
        return sum(item.cost for item in self.funded)

    @property
    def leftover(self):
        return self.budget - self.savings_goal - self.spent

    @property
    def total_savings(self):
        return self.savings_goal + self.leftover


def plan_budget(budget, savings_goal, needs, wants):
    """Allocate the budget to needs, then wants, by priority."""

    if budget < 0 or savings_goal < 0:
        raise ValueError("Budget and savings goal must be positive.")

    if savings_goal > budget:
        raise ValueError("You can't save more than your budget.")

    plan = Plan(budget=budget, savings_goal=savings_goal)
    remaining = budget - savings_goal

    for group in (needs, wants):
        # Stable sort: equal priorities keep the order they were entered.
        for item in sorted(group, key=lambda i: i.priority, reverse=True):
            if item.cost <= remaining:
                remaining -= item.cost
                plan.funded.append(item)
                plan.steps.append((item, remaining))
            else:
                plan.unfunded.append(item)

    return plan
