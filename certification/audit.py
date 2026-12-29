"""Fixed-look, stratified risk certificates. See THEORY.md for the sampling contract."""

from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from heapq import nlargest, nsmallest
from math import comb
from operator import index
from random import Random


def _number(value):
    # Decimal semantics. Convert numpy scalar integers to Python integers as well.
    if type(value) in (int, Fraction):
        return value
    return Fraction(str(value))


def _risk(delta):
    risk = Fraction(_number(delta))
    if not 0 < risk < 1:
        raise ValueError("delta must be strictly between zero and one")
    return risk


def _bit(value):
    if value not in (0, 1):
        raise ValueError("expected a binary root label")
    return int(value)


def hypergeom_upper(N: int, n: int, x: int, delta=0.05) -> int:
    """Largest M with Pr[Hypergeom(N, M, n) <= x] > delta, using exact comparisons."""
    N, n, x = index(N), index(n), index(x)
    if not 0 <= x <= n <= N:
        raise ValueError("require 0 <= observed errors <= draws <= population")
    return _upper(N, n, x, _risk(delta))


@lru_cache(maxsize=65536)
def _upper(N, n, x, risk):
    lo, hi = x, N - n + x
    if lo == hi or n == x:
        return hi

    def accepted(m):
        # The intersection of uniform m- and n-subsets is symmetric in m,n.
        a, b = max(m, n), min(m, n)
        threshold = comb(N, b) * risk.numerator // risk.denominator
        term = comb(a, x) * comb(N - a, b - x)
        total = term
        for j in range(x, max(0, a + b - N), -1):
            if total > threshold:
                return True
            term = term * j * (N - a - b + j) // ((a - j + 1) * (b - j + 1))
            total += term
        return total > threshold

    # For large populations, narrow the search with a floating estimate, but
    # certify both sides exactly. A bad estimate can only slow down the search.
    if N >= 1024:
        from scipy.stats import hypergeom

        low, high = lo, hi
        while low < high:
            mid = (low + high + 1) // 2
            if hypergeom.cdf(x, N, mid, n) > float(risk):
                low = mid
            else:
                high = mid - 1
        if accepted(low):
            if low == hi or not accepted(low + 1):
                return low
            lo = low + 1
        else:
            hi = low - 1

    while lo < hi:
        mid = (lo + hi + 1) // 2
        if accepted(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


@dataclass(frozen=True)
class Stratum:
    population: int
    sampled: tuple[int, ...]
    observed_errors: int
    additional: tuple[int, ...]
    additional_errors: int
    remaining_upper: int
    risk: Fraction


@dataclass(frozen=True)
class Answer:
    count: int
    total: int | Fraction
    count_bounds: tuple[int, int]
    sum_bounds: tuple[int | Fraction, int | Fraction]
    f1_lower: Fraction

    def having(self, threshold, aggregate="count", *, grouped=True) -> bool | None:
        """Certify >= threshold. None means unresolved. Grouped output needs a row."""
        if aggregate not in ("count", "sum"):
            raise ValueError("aggregate must be count or sum")
        threshold = _number(threshold)
        lo, hi = self.count_bounds if aggregate == "count" else self.sum_bounds
        if hi < threshold or (grouped and self.count_bounds[1] == 0):
            return False
        if lo >= threshold and (not grouped or self.count_bounds[0] > 0):
            return True
        return None


@dataclass(frozen=True)
class Audit:
    corrected: tuple[int, ...]
    strata: dict[Hashable, Stratum]
    overall: Answer
    by_group: dict[Hashable, Answer]


def _allocation(pools, draws):
    if isinstance(draws, Mapping):
        if set(draws) - pools.keys():
            raise ValueError("unknown stratum in allocation")
        sizes = {h: index(draws.get(h, 0)) for h in pools}
        if any(not 0 <= n <= len(pools[h]) for h, n in sizes.items()):
            raise ValueError("stratum budget exceeds residual size or is negative")
        return sizes
    n = index(draws)
    N = sum(map(len, pools.values()))
    if not 0 <= n <= N:
        raise ValueError("draws must be between zero and the residual size")
    if N == 0:
        return dict.fromkeys(pools, 0)
    sizes = {h: n * len(pool) // N for h, pool in pools.items()}
    ranked = sorted(pools, key=lambda h: (n * len(pools[h])) % N, reverse=True)
    for h in ranked[:n - sum(sizes.values())]:
        sizes[h] += 1
    return sizes


def _answer(rows, labels, weights, strata, reports, known):
    count = total = 0
    changes = defaultdict(list)
    for i in rows:
        y = labels[i]
        count += y
        total += y * weights[i]
        if i not in known and reports[strata[i]].remaining_upper:
            changes[strata[i]].append(i)
    misses = false_positives = false_negatives = 0
    lower = upper = total
    for h, ids in changes.items():
        cap = min(reports[h].remaining_upper, len(ids))
        positives = sum(labels[i] for i in ids)
        misses += cap
        false_positives += min(positives, cap)
        false_negatives += min(len(ids) - positives, cap)
        shifts = [(1 - 2 * labels[i]) * weights[i] for i in ids]
        lower += sum(nsmallest(cap, (d for d in shifts if d < 0)))
        upper += sum(nlargest(cap, (d for d in shifts if d > 0)))
    tp_min = count - false_positives
    f1 = Fraction(2 * tp_min, 2 * tp_min + misses) if misses else Fraction(1)
    return Answer(count, total, (tp_min, count + false_negatives), (lower, upper), f1)


def audit(
    predicted: Sequence[int],
    oracle: Callable[[int], int],
    *,
    draws: int | Mapping[Hashable, int],
    delta=0.05,
    weights=None,
    groups=None,
    strata=None,
    verified: Mapping[int, int] | None = None,
    resolve: Callable[[dict[int, int]], Mapping[int, int]] | None = None,
    rng: Random | None = None,
) -> Audit:
    """Audit a fixed plan, repair sampled labels, and bound the repaired answer.

    oracle(i) resolves exact query membership at row i. Each draw is a row
    occurrence, independently of how many underlying facts can be reused.
    verified maps rows decided exactly before random sampling to their truth.
    resolve(exact_rows) can return further exact rows after seeing the sample.
    A scalar draws is split proportionally by residual stratum size.
    """
    risk = _risk(delta)
    labels = [_bit(v) for v in predicted]
    N = len(labels)
    weights = (1,) * N if weights is None else tuple(map(_number, weights))
    groups = (None,) * N if groups is None else tuple(groups)
    strata = (None,) * N if strata is None else tuple(strata)
    if not len(weights) == len(groups) == len(strata) == N:
        raise ValueError("all row vectors must have the same length")
    known = set()
    if verified is not None:
        for row, value in verified.items():
            i = index(row)
            if not 0 <= i < N:
                raise ValueError("verified row outside population")
            known.add(i)
            labels[i] = _bit(value)
    pools = {h: [] for h in strata}
    grouped = defaultdict(list)
    for i, (h, g) in enumerate(zip(strata, groups)):
        if i not in known:
            pools[h].append(i)
        grouped[g].append(i)
    sizes = _allocation(pools, draws)
    partial = sum(0 < n < len(pools[h]) for h, n in sizes.items())
    rng = Random() if rng is None else rng
    # Freeze all samples before making calls, including those with a cache hit.
    samples = {h: tuple(rng.sample(pool, sizes[h])) for h, pool in pools.items()}
    observed = {}
    for h, rows in samples.items():
        x = 0
        for i in rows:
            y = _bit(oracle(i))
            x += labels[i] != y
            labels[i] = y
            known.add(i)
        observed[h] = x
    extra = defaultdict(list)
    extra_errors = defaultdict(int)
    if resolve is not None:
        for row, value in resolve({i: labels[i] for i in known}).items():
            i, y = index(row), _bit(value)
            if not 0 <= i < N:
                raise ValueError("resolved row outside population")
            if i in known:
                if labels[i] != y:
                    raise ValueError("conflicting exact labels")
                continue
            extra[strata[i]].append(i)
            extra_errors[strata[i]] += labels[i] != y
            labels[i] = y
            known.add(i)
    reports = {}
    for h, rows in samples.items():
        size, n, x = len(pools[h]), len(rows), observed[h]
        if 0 < n < size:
            charge = risk / partial
            cap = hypergeom_upper(size, n, x, charge) - x
        else:
            charge, cap = Fraction(0), size - n
        free = size - n - len(extra[h])
        # If exact evidence refutes the old envelope, revert to the full range.
        cap = free if extra_errors[h] > cap else min(free, cap - extra_errors[h])
        reports[h] = Stratum(
            size, rows, x, tuple(extra[h]), extra_errors[h], cap, charge
        )
    corrected = tuple(labels)
    args = corrected, weights, strata, reports, known
    overall = _answer(range(N), *args)
    by_group = {g: overall if len(grouped) == 1 else _answer(rows, *args)
                for g, rows in grouped.items()}
    return Audit(corrected, reports, overall, by_group)
