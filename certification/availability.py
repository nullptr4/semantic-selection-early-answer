"""Necessary conditions for a fixed-budget service promise, at 5% conditional risk.

These checks take no labels. They screen a contract for every possible labeling,
not a particular workload. An inconclusive result never certifies feasibility.
See coordination/service_availability_bound.md for the product-prior argument.
"""
from fractions import Fraction as F
from operator import index

from .priced import inputs


def _affordable(values, prices, budget):
    """Fractional upper bound on acquired value over affordable keys (price <= budget)."""
    total = 0
    eligible = [i for i in range(len(values)) if prices[i] <= budget]
    for i in sorted(eligible, key=lambda i: F(prices[i], values[i])):
        if prices[i] >= budget:
            return total + F(values[i]*budget, prices[i])
        total += values[i]
        budget -= prices[i]
    return F(total)


def uniform_service_ceiling(weights, lengths, tau, budget):
    """Rational upper bound on the minimum service probability over labelings.

    Zero rules out serving even one labeling. For a positive ceiling the only
    valid rejection is a minimum-over-inputs promise strictly above it. In
    particular, do not use a small positive ceiling to skip an individual query.
    """
    w, prices, t, g = inputs(weights, lengths, tau)
    if isinstance(budget, bool) or index(budget) < 0:
        raise ValueError("nonnegative integer budget required")
    budget = index(budget)
    tau = F(2*t, 2*t+g)
    if tau < F(2, 3):
        raise ValueError("requires tau >= 2/3")
    q = tau/2
    a, d = tau*q, 2*(1-tau)
    total = sum(w)
    mass = _affordable(w, prices, budget)
    if (a+d)*mass < a*total:
        return F(0)
    gap = a*total - (a+d*q)*mass
    if gap <= 0:
        return F(1)
    squares = _affordable([v*v for v in w], prices, budget)
    if squares == 0:
        return F(0)
    x = 2*gap*gap/(d*d*squares)
    # The degree-24 Taylor sum is positive and no larger than exp(x).
    polynomial = F(1)
    for j in range(24, 0, -1):
        polynomial = 1 + polynomial*x/j
    return min(F(1), F(5, 2)/polynomial)

