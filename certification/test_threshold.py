from fractions import Fraction
from itertools import product
from random import Random
from unittest import TestCase

from .credit import Plan
from .launch import Launch
from .threshold import CompiledLaunch


def replay(rule, bits, seed):
    trace = []
    def query(js):
        trace.append(tuple(js))
        return [bits[j] for j in js]
    return rule.execute(seed, query), trace


class ThresholdTest(TestCase):
    def compare(self, p, b, k, fixed, tables, seed):
        ref = Launch(p, b, k, fixed)
        test = CompiledLaunch(p, b, k, fixed)
        for y in tables:
            self.assertEqual(replay(test, y, seed), replay(ref, y, seed))

    def test_small_exhaustive_and_reset(self):
        p = Plan([4,5,1,7,2,6], [6,1,2,7,7,4], "4/5", 2)
        for b in (0, p.first, p.first*11//10, 26, 27, 29, 32, 45):
            for k in (0,2,8):
                for fixed in (False,True):
                    self.compare(p, b, k, fixed, product((0,1), repeat=p.n), 16)

    def test_uneven_batches_and_boundary_budgets(self):
        rng = Random(7623)
        for case in range(100):
            n = rng.randint(1,240)
            p = Plan([rng.randint(1,100) for _ in range(n)],
                     [rng.randint(1,40) for _ in range(n)],
                     rng.choice(("1/10","1/2","3/4","9/10","19/20")),
                     rng.choice((1,2,4,8,16)))
            k = rng.randrange(9)
            ref = Launch(p, 0, k)
            js = set(ref.prefix)
            y = [rng.randrange(2) for _ in range(n)]
            boundary = ref.upper({j:y[j] for j in js}) + (p.first+9)//10
            for fixed in (False, True):
                for b in (boundary-1, boundary):
                    self.compare(p, b, k, fixed, [y, [1]*n, [0]*n], case)

    def test_certain_and_random_releases(self):
        p = Plan([10]*4+[100]*4+[1]*8,[1]*4+[20]*4+[2]*8,"1/2",4)
        self.compare(p,100,4,False,[[1]*8+[0]*8],1)
        p = Plan([1]*512,[1]*512,Fraction(9,10),16)
        rule = CompiledLaunch(p, 600, 2)
        result, trace = replay(rule,[1]*512,1)
        self.assertTrue(result[1]["release"])
        self.assertEqual((result,trace),replay(Launch(p,600,2),[1]*512,1))
