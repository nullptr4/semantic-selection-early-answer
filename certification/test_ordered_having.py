import unittest
from fractions import Fraction
from itertools import combinations, product
from math import comb
from random import Random
from unittest.mock import patch

from certification.ordered_having import execute, test_group as run_group


class OrderedTest(unittest.TestCase):
    def test_all_small_populations(self):
        for n in range(1, 11):
            for k in range(n+1):
                cases = [set(s) for s in combinations(range(n), k)]
                for r in range(1, n+1):
                    for inverse in (2, 5, 20):
                        errors = 0
                        for positive in cases:
                            passed, stat, used = run_group(range(n), r, positive.__contains__, inverse)
                            self.assertLessEqual(used, n)
                            self.assertTrue(passed == (k >= r) or stat)
                            self.assertFalse(passed and stat)
                            errors += (passed != (k >= r))
                        self.assertLessEqual(errors * inverse, comb(n, k))

    def test_chain_distribution(self):
        # Independent exact enumeration of the fixed-sequence stopping event.
        n, r, inv = 9, 3, 20
        rates = []
        for k in range(n+1):
            fail = sum(not run_group(range(n), r, set(s).__contains__, inv)[0]
                       for s in combinations(range(n), k))
            rates.append(Fraction(fail, comb(n, k)))
        self.assertGreater(rates[r], 0)
        for ks in product(range(n+1), repeat=3):
            p = Fraction(1)
            for k in ks:
                if k >= r:
                    p *= 1-rates[k]
                    break
                p *= rates[k]
            self.assertLessEqual(1-p, Fraction(1, inv))

    def test_after_positive_is_exact(self):
        groups = {k: list(range(9*k, 9*k+9)) for k in range(3)}
        for first in range(3):
            truth = set(groups[first])
            ans, certs, _, gate = execute(groups, 3, truth.__contains__, [5]*27, Random(1))
            self.assertEqual(ans, {first})
            self.assertEqual(certs, set(range(first)))
            self.assertEqual(gate, first)

    def test_spend_levels_and_unadjusted_counterexample(self):
        groups = {g: list(range(12*g, 12*g+12)) for g in range(5)}
        truth = set(groups[1]+groups[3])
        with patch("certification.ordered_having.test_group", wraps=run_group) as fn:
            found, _, _, first = execute(groups, 4, truth.__contains__, [5]*60, Random(8), "spend")
        self.assertEqual(found, {1, 3})
        self.assertEqual(first, 1)
        self.assertEqual([c.args[-1] for c in fn.call_args_list], [40, 40, 120, 120, 240])
        risks = []
        for inv in (20, 40, 120, 240):
            fails = sum(not run_group(range(12), 4, set(s).__contains__, inv)[0]
                        for s in combinations(range(12), 4))
            risks.append(Fraction(fails, comb(12, 4)))
        self.assertEqual(risks[0], Fraction(1, 33))
        self.assertGreater(1-(1-risks[0])**2, Fraction(1, 20))
        self.assertLessEqual(sum(risks[1:]), Fraction(1, 20))

    def test_prefix_and_no_duplicate_probes(self):
        for seed in range(40):
            rng = Random(seed)
            seen = set()
            def lookup(i):
                self.assertNotIn(i, seen)
                seen.add(i)
                return i % 3 == 0
            groups = {"A": range(2), "B": range(2, 10), "C": range(10, 30)}
            stars = [rng.randint(1, 5) for i in range(30)]
            out, rejected, rows, gate = execute(groups, 3, lookup, stars, rng, "exact")
            self.assertEqual(out, {"B", "C"})
            self.assertFalse(rejected)
            self.assertTrue(gate is None or gate >= 0)
            self.assertEqual(rows, len(seen))
            self.assertFalse({0, 1} & seen)

