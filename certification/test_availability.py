from fractions import Fraction as F
from itertools import combinations
from math import comb
import unittest

from .availability import _affordable, uniform_service_ceiling as ceiling


class AvailabilityTests(unittest.TestCase):
    def test_knapsack(self):
        w = [4, 2, 1, 7]
        prices = [4, 1, 8, 3]
        for values in (w, [z*z for z in w]):
            for budget in range(sum(prices)+1):
                possible = []
                for k in range(len(w)+1):
                    for subset in combinations(range(len(w)), k):
                        if any(prices[i] > budget for i in subset):
                            continue
                        left = budget-sum(prices[i] for i in subset)
                        if left < 0:
                            continue
                        base = sum(values[i] for i in subset)
                        possible.append(base)
                        for j in range(len(w)):
                            if j not in subset and prices[j] <= budget:
                                possible.append(base+values[j]*min(1, F(left,prices[j])))
                self.assertEqual(max(possible), _affordable(values,prices,budget))

    def test_unaffordable_heavy_key_excluded(self):
        # Key 0 is unaffordable (price 10 > budget 5), so affordable mass is only 1.
        self.assertEqual(_affordable([1000, 1], [10, 2], 5), F(1))
        self.assertEqual(_affordable([1000], [10], 5), F(0))
        self.assertEqual(ceiling([1000, 1], [10, 2], ".90", 5), 0)
        self.assertEqual(ceiling([1000], [10], ".90", 5), 0)

    def test_threshold_and_no_false_individual_decline(self):
        ones = [1]*121
        self.assertEqual(ceiling(ones, ones, ".9", 80), 0)
        self.assertGreater(ceiling(iter(ones), iter(ones), ".9", 81), 0)
        self.assertEqual(ceiling(ones, ones, F(9,10), 99), 1)
        self.assertEqual(ceiling([10**12, 1], [1,1], ".95", 1), 1)
        self.assertEqual(ceiling([1], [1], ".95", 0), 0)

    def test_certificate_and_known_feasible_average(self):
        ones = [1]*10000
        upper = ceiling(ones, ones, ".90", 7500)
        self.assertGreater(upper, 0)
        self.assertLess(upper, F(1,100))
        # At tau=2/3, 58 positives certify the randomized report on 100 unseen keys.
        # Compute Q-average service of that fixed-prefix test exactly.
        n, k = 160, 60
        mean = F(sum(comb(k,h)*2**(k-h) for h in range(58,k+1)), 3**k)
        bound = ceiling([1]*n, [1]*n, F(2,3), k)
        self.assertLess(bound, 1)
        self.assertLessEqual(mean, bound)

    def test_invalid(self):
        for args in (([1],[2],".6",1), ([1],[1],".9",-1), ([1],[1],".9",True),
                     ([1,1],[2],".9",1), ([1],[0],".9",2)):
            with self.assertRaises(ValueError):
                ceiling(*args)


if __name__ == "__main__":
    unittest.main()

