"""Independent top-k set certificate for positive integer SUM under WHERE.

Output is the set of selected keys, not their internal order or numeric scores.
Each key belongs to a candidate group in the original relation. With strictly
positive contributions, a score of zero means absence after WHERE.
"""
from operator import index


def certified_keys(bounds, k):
    """Return a frozenset if all independent completions agree, else None.

    Bounds map unique ordered keys to inclusive (lo, hi) score pairs. Key order
    must implement the DB tie-break collation. Intervals are conservative when
    uncertainty is shared between groups.
    """
    k = index(k)
    if k < 0:
        raise ValueError("negative LIMIT")
    lo, hi = {}, {}
    for key, (a, b) in bounds.items():
        a, b = index(a), index(b)
        if not 0 <= a <= b:
            raise ValueError("invalid bounds for a nonnegative score")
        if a:
            lo[key] = a
        if b:
            hi[key] = b
    if k == 0:
        return frozenset()
    if len(lo) < k:
        return frozenset(lo) if lo.keys() == hi.keys() else None
    chosen = sorted(lo, key=lambda key: (-lo[key], key))[:k]
    worst = chosen[-1]
    outsiders = hi.keys() - set(chosen)
    if outsiders and min((-hi[key], key) for key in outsiders) < (-lo[worst], worst):
        return None
    return frozenset(chosen)

