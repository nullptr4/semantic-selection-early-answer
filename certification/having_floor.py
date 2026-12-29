"""Per-instance lower bounds on expected fact probes for grouped threshold queries."""
from fractions import Fraction
from functools import lru_cache
from math import comb
from operator import index


@lru_cache(None)
def family_floor(m, r, delta=Fraction(1, 20)):
    """One family of m disjoint changes, any r of which change the answer."""
    m, r = index(m), index(r)
    delta = Fraction(str(delta))
    if not 1 <= r <= m or not 0 <= delta < Fraction(1, 2):
        raise ValueError("require 1 <= r <= m and 0 <= delta < 1/2")
    s = 1 - delta
    total = comb(m, r)
    # First number of hit blocks at which conditional miss probability <= delta/s.
    lo, hi = 0, m-r+1
    while hi-lo > 1:
        mid = (lo+hi)//2
        if s*comb(m-mid,r) > delta*total:
            lo = mid
        else:
            hi = mid
    a, b = comb(m-lo,r), comb(m-hi,r)
    return s*lo + (s*a-delta*total)/(a-b)


def having_floor(n, positives, threshold, delta=Fraction(1, 20), literals=2):
    """Return (expected-cost lower bound, shortest exact certificate size).

    Positive row = conjunction of literals on distinct, row-local facts.
    Assume every binary assignment is admissible given planning information.
    """
    n,p,t,l = map(index,(n,positives,threshold,literals))
    if not 0 <= p <= n or t < 1 or l < 1 or not 0 <= Fraction(str(delta)) < Fraction(1,2):
        raise ValueError("invalid group, threshold, literal count or risk")
    if n < t:
        return Fraction(0), 0
    if p >= t:
        return l*family_floor(p,p-t+1,delta), l*t
    return family_floor(n-p,t-p,delta), n-t+1

