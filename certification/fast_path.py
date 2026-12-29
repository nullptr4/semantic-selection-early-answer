"""Conditional F1 risk with exact repairs and fixed predictions elsewhere.

Here a probe reveals an entire row's binary membership. Every binary
assignment must remain feasible after a fixed history. This model does
not include correlated rows, metadata revealing labels, or a planner
that rewrites predictions for unprobed rows.
"""
from fractions import Fraction
from math import ceil, comb, floor
from operator import index


def necessary_budget(n, known_positives, target):
    n, y, tau = index(n), index(known_positives), Fraction(str(target))
    if n < 0 or y < 0 or not 0 < tau <= 1:
        raise ValueError("invalid universe, positive count or target")
    return max(0, ceil((tau*n - 2*(1-tau)*y)/(2-tau)))


def adaptive_risk_floor(n, known_positives, target, budget):
    """Lower bound on worst-case conditional risk even with revised predictions.

    Sum over completions of each transcript under independent fair labels.
    The returned fraction is exact, with no numerical CDF inversion.
    """
    n, y, b = map(index, (n, known_positives, budget))
    tau = Fraction(str(target))
    if not 0 <= b <= n or y < 0 or not 0 < tau <= 1:
        raise ValueError("invalid counts or target")
    k = floor(2*(1-tau)*(y+n)/(2-tau))
    u = n-b
    if k >= u:
        return Fraction(0)
    total = 1 << u
    bad = total - sum(comb(u, i) for i in range(k+1))
    return Fraction(bad, total)


def adverse_completion(predictions, possible_fast_transcripts):
    """Each transcript maps exactly its observed indices to true row labels.

    Supply every possible positive-probability fast transcript across all
    inputs. The returned binary population has at least one fast transcript
    and all unseen predictions wrong on every fast transcript.
    """
    def matches(obs):
        return {i for i, x in obs.items() if predictions[i] == x}
    minimal = min(map(matches, possible_fast_transcripts), key=len)
    return tuple(int(x) if i in minimal else 1-int(x) for i, x in enumerate(predictions))

