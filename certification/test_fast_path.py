from fractions import Fraction
from itertools import product
import unittest

from certification.fast_path import adverse_completion, necessary_budget, adaptive_risk_floor


class FastPathTest(unittest.TestCase):
    def test_all_fast_events_on_two_rows(self):
        # Enumerate even families that need not be realizable by a deterministic
        # decision tree. Randomized policies can combine paths with different orders.
        paths = [dict((i, x) for i, x in enumerate(v) if x is not None)
                 for v in product((0, 1, None), repeat=2) if None in v]
        for predictions in product((0, 1), repeat=2):
            for mask in range(1, 1 << len(paths)):
                fast = [p for j, p in enumerate(paths) if mask >> j & 1]
                world = adverse_completion(predictions, fast)
                feasible = [p for p in fast if all(world[i] == x for i, x in p.items())]
                self.assertTrue(feasible)
                for p in feasible:
                    self.assertTrue(all(world[i] != x for i, x in enumerate(predictions) if i not in p))

    def test_threshold_and_attainment(self):
        for n, y, tau in product(range(1, 20), range(10), (Fraction(1, 2), Fraction(19, 20), 1)):
            b = necessary_budget(n, y, tau)
            self.assertEqual(b, next(k for k in range(n+1)
                                     if Fraction(2*(y+k), 2*(y+k)+n-k) >= tau))
        self.assertEqual(necessary_budget(2430, 163, ".95"), 2184)

    def test_domain(self):
        self.assertEqual(necessary_budget(0, 0, .95), 0)
        for args in ((-1, 0, 1), (5, -1, .9), (2, 1, 0), (2, 1, 1.2)):
            with self.assertRaises(ValueError):
                necessary_budget(*args)

    def test_revised_predictions(self):
        # At a leaf with b observed positives the best report under a uniform
        # completion prior is to include every remaining row. Try all reports.
        for n in range(1,7):
            for b, y, tau in product(range(n+1), (0,2), (Fraction(2,3), Fraction(19,20))):
                options = range(1 << (n-b))
                for report in options:
                    failures = 0
                    for world in options:
                        tp = y+b+(report & world).bit_count()
                        errors = (report ^ world).bit_count()
                        failures += 2*tp < tau*(2*tp+errors)
                    floor = adaptive_risk_floor(n,y,tau,b)
                    self.assertGreaterEqual(Fraction(failures,len(options)),floor)
                    if report == len(options)-1:
                        self.assertEqual(Fraction(failures,len(options)),floor)

    def test_development_cutoff(self):
        self.assertGreater(adaptive_risk_floor(2430,163,'.95',1972),Fraction(1,20))
        self.assertLess(adaptive_risk_floor(2430,163,'.95',1973),Fraction(1,20))

