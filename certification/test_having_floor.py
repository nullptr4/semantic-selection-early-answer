from fractions import Fraction
from itertools import combinations
import unittest

from scipy.optimize import linprog
from certification.having_floor import family_floor, having_floor


class FloorTest(unittest.TestCase):
    def test_individual_alternatives_lp(self):
        # Independent LP without symmetrizing. One variable for each probed subset
        # on correct runs, one constraint for every possible r-block change.
        for m in range(1,8):
            sets = [frozenset(i for i in range(m) if bit >> i & 1) for bit in range(1<<m)]
            for r in range(1,m+1):
                misses = [[int(q.isdisjoint(flip)) for q in sets]
                          for flip in combinations(range(m), r)]
                for d in (0, .05, .2, .49):
                    result = linprog([len(q) for q in sets],
                                     A_ub=misses+[[-1]*len(sets)],
                                     b_ub=[d]*len(misses)+[d-1],
                                     bounds=(0,None),method="highs")
                    self.assertTrue(result.success)
                    self.assertAlmostEqual(result.fun,float(family_floor(m,r,d)),places=8)

    def test_exact_decision_certificates(self):
        for n in range(1,5):
            worlds = range(1<<(2*n))
            counts = [sum((w>>(2*i))&3==1 for i in range(n)) for w in worlds]
            # A AND NOT C encodes the bit pair 01.
            for t in range(1,n+2):
                subsets = sorted(worlds,key=int.bit_count)
                sizes = []
                for x,p in enumerate(counts):
                    different = [x^w for w,c in enumerate(counts) if (p>=t)!=(c>=t)]
                    optimum = next(mask.bit_count() for mask in subsets
                                   if all(mask & diff for diff in different))
                    self.assertEqual(having_floor(n,p,t,0),(optimum,optimum))
                    self.assertLessEqual(having_floor(n,p,t)[0],optimum)
                    sizes.append(optimum)
                self.assertEqual(len(sizes),len(worlds))

    def test_boundary(self):
        for n in range(1,41):
            for t in range(1,n+1):
                for p in (t-1,t):
                    bound, size = having_floor(n,p,t)
                    self.assertEqual(bound,Fraction(9,10)*size)

    def test_bad_inputs(self):
        for args in [(0,1,1),(2,1,0),(3,1,2,.5),(2,0,1,-.1)]:
            with self.assertRaises(ValueError):
                having_floor(*args)

