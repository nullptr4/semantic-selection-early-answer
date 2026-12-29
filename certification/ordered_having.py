"""One-sided tests of grouped lower thresholds with exact fallback.

A callback answers whether a row qualifies, using predicate short circuits.
Only group counts and pre-sample information may affect the order. A group
that passes by direct evidence either shuts off statistical rejection
or lowers its level for later groups. Exact rejections keep the chain open.
"""
from fractions import Fraction
from functools import lru_cache
from math import comb


@lru_cache(maxsize=200000)
def reject(n, r, draws, hits, inverse):
    """Test K >= r against half mass at 0 and half uniform on 0,...,r-1.

    Called only at undecided prefixes. 'inverse' is the integer reciprocal
    of the local risk. All likelihood comparisons use integer arithmetic.
    """
    if not (0 <= hits <= draws <= n and hits < r <= hits+n-draws and inverse > 1):
        raise ValueError("expected an unresolved prefix and inverse risk > 1")
    misses = draws-hits
    null = comb(r, hits) * comb(n-r, misses)
    # comb(n,draws) cancels. Within each count the path order also cancels.
    alt = sum(comb(k, hits) * comb(n-k, misses) for k in range(hits, r))
    if hits == 0:
        alt += r * comb(n, misses)
    return alt >= 2 * r * inverse * null


def test_group(order, required, lookup, inverse):
    """Return (pass, used statistical rejection, rows examined)."""
    n = len(order)
    if required <= 0 or required > n:
        return required <= 0, False, 0
    hits = 0
    for draws, i in enumerate(order, 1):
        hits += bool(lookup(i))
        if hits >= required:
            return True, False, draws
        if hits+n-draws < required:
            return False, False, draws
        if inverse is not None and reject(n, required, draws, hits, inverse):
            return False, True, draws
    raise AssertionError("exact completion must decide the group")


def execute(groups, threshold, lookup, ratings, rng, policy="ordered", prefix=True):
    """Joint risk <= .05, or zero for the exact policy. Row IDs are distinct.

    groups maps each key to row indices. The input order and ratings must
    be available before sampling. A prefix is evaluated deterministically
    before choosing the order of the remaining group hypotheses.
    """
    if policy not in ("ordered", "bonferroni", "exact", "spend") or threshold < 1:
        raise ValueError("invalid policy or threshold")
    selected, audited, pending = set(), set(), []
    rows = 0
    for key, group in sorted(groups.items()):
        if len(group) < threshold:
            continue
        initial = [i for i in group if prefix and ratings[i] <= 3]
        rest = [i for i in group if not prefix or ratings[i] > 3]
        initial.sort(key=lambda i: (ratings[i], i))
        required, left = threshold, len(group)
        for i in initial:
            required -= bool(lookup(i))
            rows += 1
            left -= 1
            if required == 0 or required > left:
                break
        if required == 0:
            selected.add(key)
        elif required <= left:
            # Ascending predicted fraction of the required count. Use the
            # same rating weights as the pre-existing exact relational rule.
            mass = sum(10 if ratings[i] <= 2 else 3 if ratings[i] == 3 else 1 for i in rest)
            pending.append((Fraction(mass, required), key, required, rest))
    inverse = {"ordered": 20, "bonferroni": 20*len(pending),
               "exact": None, "spend": 40}[policy]
    witnessed = 0
    gate = None
    for rank, (_, key, required, rest) in enumerate(sorted(pending)):
        rng.shuffle(rest)
        passed, statistical, used = test_group(rest, required, lookup, inverse)
        rows += used
        if statistical:
            audited.add(key)
        if passed:
            selected.add(key)
            witnessed += 1
            if gate is None:
                gate = rank
            if policy == "ordered":
                inverse = None
            elif policy == "spend":
                # On a path without errors the j-th true null is tested
                # at 1/(20*j*(j+1)). Only a directly observed pass advances j.
                inverse = 20 * (witnessed+1) * (witnessed+2)
    return selected, audited, rows, gate

