"""Finite key-count bounds when the unresolved rows must pass F1 on their own."""
from fractions import Fraction
from math import ceil


def budgets(n, tau, delta=Fraction(1,20), gamma=1):
    """Necessary and sufficient budget bounds, arbitrary positive weights."""
    tau,delta,gamma = map(Fraction,(tau,delta,gamma))
    if (type(n) is not int or n<0 or not Fraction(2,3)<tau<1 or
            not 0<delta<1 or not 0<gamma<=1):
        raise ValueError("invalid coverage problem")
    lower = gamma*((1-delta)*n-delta)/((1-delta)*gamma+delta)
    eta = 2*(1-tau)/(2-tau)
    return max(0,ceil(lower)),ceil(n*(1-delta*eta))
