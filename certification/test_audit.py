"""Exact enumerations and adversarial regressions, runnable with unittest."""

from fractions import Fraction
from itertools import combinations, product
from math import comb
from random import Random
from unittest import TestCase
from unittest.mock import patch

from certification import audit, hypergeom_upper


def cdf(N, m, n, x):
    ways = sum(comb(m, j) * comb(N - m, n - j) for j in range(x + 1))
    return Fraction(ways, comb(N, n))


class TestInversion(TestCase):
    def test_exact_inversion_and_coverage(self):
        for N in range(15):
            for n in range(N + 1):
                for risk in (Fraction(1, 20), Fraction(1, 3), Fraction(1, 2)):
                    bounds = [hypergeom_upper(N, n, x, risk) for x in range(n + 1)]
                    for x, upper in enumerate(bounds):
                        self.assertGreater(cdf(N, upper, n, x), risk)
                        if upper < N:
                            self.assertLessEqual(cdf(N, upper + 1, n, x), risk)
                    for m in range(N + 1):
                        misses = sum(comb(m, x) * comb(N - m, n - x)
                                     for x, u in enumerate(bounds) if m > u)
                        self.assertLessEqual(Fraction(misses, comb(N, n)), risk)

    def test_large_and_bad_floating_estimates(self):
        # Equality is excluded. A nonzero finite-population correction matters.
        self.assertEqual(hypergeom_upper(20, 19, 0, 0.05), 0)
        self.assertEqual(hypergeom_upper(10_000, 500, 0), 58)
        for estimate, x in [(0.0, 2), (1.0, 3), (float("nan"), 4)]:
            with patch("scipy.stats.hypergeom.cdf", return_value=estimate):
                u = hypergeom_upper(1024, 80, x)
            self.assertGreater(cdf(1024, u, 80, x), Fraction(1, 20))
            self.assertLessEqual(cdf(1024, u + 1, 80, x), Fraction(1, 20))

    def test_repeated_looks_violate_nominal_risk(self):
        def failures(delta):
            return sum(
                any(hypergeom_upper(9, n, sum(i < n for i in ones), delta) < 4
                    for n in range(1, 9))
                for ones in combinations(range(9), 4)
            )

        self.assertEqual(failures(0.05), 9)  # 9 / 126 = 7.14%
        self.assertLessEqual(failures(Fraction(1, 160)) * 20, comb(9, 4))

    def test_greedy_counterexample(self):
        # All 50 mistakes are outside the first 50 easy rows.
        self.assertEqual(hypergeom_upper(100, 50, 0), 4)
        result = audit([0] * 100, self.fail, draws=0, verified=dict.fromkeys(range(50), 0))
        self.assertEqual(result.overall.count_bounds, (0, 50))

    def test_zero_error_design_limits(self):
        for positives, n in [(0, 9500), (1, 9500), (10, 9500), (100, 2588),
                             (1000, 306), (5000, 62)]:
            k = (2 * positives) // 21
            self.assertGreater(hypergeom_upper(10_000, n - 1, 0), k)
            self.assertLessEqual(hypergeom_upper(10_000, n, 0), k)

    def test_correlated_short_circuit(self):
        # A is positive on 100 rows. A proxy misses exactly those rows, and B
        # is true precisely there. Proxy-based exclusion destroys recall.
        rows = range(100_000)
        a = b = set(range(100))
        proxy_a = set()
        err = a ^ proxy_a
        self.assertEqual(Fraction(len(rows) - len(err), len(rows)), Fraction(999, 1000))
        self.assertEqual(len((proxy_a & b) & (a & b)) / len(a & b), 0)
        joint = Fraction(len(err & b), len(rows))
        naive = Fraction(len(err) * len(b), len(rows) ** 2)
        self.assertEqual(joint, 1000 * naive)
        r = audit([int(i in proxy_a and i in b) for i in rows],
                  (a & b).__contains__, draws=0)
        self.assertEqual(r.overall.f1_lower, 0)
        self.assertEqual(r.overall.count_bounds, (0, 100_000))


class FixedDraw:
    """Enumerate every uniform outcome with equal mass in the tests."""

    def __init__(self, *parts):
        self.parts = iter(parts)

    def sample(self, pool, n):
        rows = tuple(next(self.parts))
        if len(set(rows)) != n or len(rows) != n or not set(rows) <= set(pool):
            raise AssertionError("invalid test sample")
        return rows


def covered(answer, repaired, truth, weights, rows):
    count = sum(truth[i] for i in rows)
    total = sum(truth[i] * weights[i] for i in rows)
    tp = sum(repaired[i] * truth[i] for i in rows)
    denom = count + sum(repaired[i] for i in rows)
    f1 = Fraction(2 * tp, denom) if denom else Fraction(1)
    if not (answer.count_bounds[0] <= count <= answer.count_bounds[1]
            and answer.sum_bounds[0] <= total <= answer.sum_bounds[1]
            and answer.f1_lower <= f1):
        return False
    for metric, value in [("count", count), ("sum", total)]:
        for t in (value, value + 1, 0):
            decision = answer.having(t, metric)
            if decision is not None and decision != (count > 0 and value >= t):
                return False
    return True


class TestAnswer(TestCase):
    def test_all_binary_worlds_two_strata_crossing_two_groups(self):
        # Each world includes any dependence pattern between the two strata.
        # At risk 1/3 the per-stratum 1/6 cutoff is active for n=2 out of 4.
        pred = [1, 0, 1, 1, 0, 0, 1, 0]
        weights = [-5, 8, 2, 0, 1000, 7, -90, 3]
        strata, groups = [0] * 4 + [1] * 4, [0, 1] * 4
        samples = list(product(combinations(range(4), 2), combinations(range(4, 8), 2)))
        for truth in product((0, 1), repeat=8):
            bad = 0
            for a, b in samples:
                def adaptive(exact):
                    # Resolve one more row in a data-dependent stratum.
                    h = sum(exact.values()) % 2
                    i = next(i for i in range(4 * h, 4 * h + 4) if i not in exact)
                    return {i: truth[i]}

                r = audit(pred, truth.__getitem__, weights=weights, groups=groups,
                          strata=strata, draws=4, delta=Fraction(1, 3),
                          rng=FixedDraw(a, b), resolve=adaptive)
                self.assertEqual(sum(s.risk for s in r.strata.values()), Fraction(1, 3))
                pairs = [(r.overall, range(8))]
                pairs.extend((r.by_group[g], range(g, 8, 2)) for g in range(2))
                ok = all(covered(ans, r.corrected, truth, weights, rows)
                         for ans, rows in pairs)
                if not ok:
                    # No projected output may fail while the original caps hold.
                    self.assertTrue(any(
                        sum(truth[i] != pred[i] for i in range(h * 4, h * 4 + 4))
                        > hypergeom_upper(4, 2, s.observed_errors, Fraction(1, 6))
                        for h, s in r.strata.items()
                    ))
                    bad += 1
            self.assertLessEqual(bad * 3, len(samples))

    def test_signed_weights_and_f1_sharpness(self):
        pred = [1, 0, 1, 0, 0, 1]
        r = audit(pred, pred.__getitem__, draws=3, delta=Fraction(1, 2),
                  weights=[100, -20, 30, -6, 7, -8], rng=FixedDraw([0, 1, 2]))
        # P(no errors | M=1) = 1/2, so equality rejects M=1.
        self.assertEqual(r.overall.sum_bounds, (122, 122))
        r = audit(pred, pred.__getitem__, draws=3, delta=Fraction(1, 4),
                  weights=[100, -20, 30, -6, 7, -8], rng=FixedDraw([0, 1, 2]))
        self.assertEqual(r.strata[None].remaining_upper, 1)
        self.assertEqual(r.overall.sum_bounds, (116, 130))
        self.assertEqual(r.overall.count_bounds, (2, 4))
        self.assertEqual(r.overall.f1_lower, Fraction(4, 5))
        self.assertIsNone(r.overall.having(3))
        self.assertTrue(r.overall.having(116, "sum"))
        self.assertFalse(r.overall.having(131, "sum"))

    def test_rare_positive_and_empty_group(self):
        empty = audit([], self.fail, draws=0)
        self.assertEqual(empty.overall.f1_lower, 1)
        self.assertTrue(empty.overall.having(0, grouped=False))
        self.assertFalse(empty.overall.having(0))
        r = audit([0] * 1000, lambda i: 0, draws=500, rng=Random(7))
        self.assertEqual(r.overall.f1_lower, 0)
        self.assertIsNone(r.overall.having(-1, "sum"))

    def test_no_double_credit_and_refuted_envelope(self):
        r = audit([1] * 21, lambda i: 1, verified={0: 1}, draws=19,
                  rng=FixedDraw(range(1, 20)), resolve=lambda exact: {0: 1, 20: 0})
        self.assertEqual(r.strata[None].additional, (20,))
        self.assertEqual(r.strata[None].observed_errors, 0)
        self.assertEqual(r.strata[None].additional_errors, 1)
        self.assertEqual(r.overall.count_bounds, (20, 20))
        r = audit([1] * 40, lambda i: 1, draws=38,
                  rng=FixedDraw(range(38)), resolve=lambda exact: {38: 0})
        self.assertEqual(r.strata[None].remaining_upper, 1)
        self.assertEqual(r.overall.count_bounds, (38, 39))

    def test_decimal_and_mixed_draws(self):
        r = audit([0, 1, 0, 0], lambda i: 1, verified={0: 1}, strata="aabc",
                  draws={"a": 1, "b": 1}, weights=[0.1, 0.2, "0.03", 0])
        self.assertEqual(r.overall.sum_bounds, (Fraction(33, 100),) * 2)
        self.assertEqual(r.overall.count_bounds, (3, 4))
        self.assertEqual(r.overall.f1_lower, Fraction(6, 7))
        self.assertFalse(any(s.risk for s in r.strata.values()))

    def test_rejections(self):
        for args in [(10, 11, 0), (10, 9, 10), (10, 0, -1), (10, 0, 0, 0)]:
            with self.assertRaises(ValueError):
                hypergeom_upper(*args)
        for kwargs in (dict(draws=2), dict(draws=0, weights=[]),
                       dict(draws=0, verified={-1: 1}), dict(draws=0, delta=1),
                       dict(draws={"bad": 0}), dict(draws=0, weights=[float("inf")]),
                       dict(draws=1, resolve=lambda exact: {0: 0})):
            with self.assertRaises(ValueError):
                audit([1], lambda i: 1, **kwargs)
