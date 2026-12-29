from fractions import Fraction as F
from math import comb, erf, sqrt
import unittest

from . import tilt, moment


class MomentTests(unittest.TestCase):
    def test_normal_lower(self):
        for i in range(251):
            truth = .5*(1+erf(i/100/sqrt(2)))
            value = float(moment.cdf_lower(i))
            self.assertLessEqual(value, truth)
            self.assertLess(truth-value, .00001)

    def test_early_certificate(self):
        def forbidden(js):
            self.fail("already certified")
        w = [1]*1000
        self.assertIsNone(tilt.test(9,2,2205,1000,1000))
        st = tilt.decide(w,w,F(9,10),16,forbidden,2205,use_moment=True)
        self.assertEqual(st["kind"],"moment")
        p = float(tilt.probability(9,2,st["k"],1))
        # Exact binomial count structure, log PMFs to avoid underflow.
        from math import log, exp, fsum
        pmf = [exp(log(comb(1000,i))+i*log(p)+(1000-i)*log(1-p)) for i in range(1001)]
        self.assertAlmostEqual(fsum(pmf),1,places=11)
        for y in (0,1):
            fail = fsum(prob for i,prob in enumerate(pmf)
                         if 9*(i+y*1000)-20*i*y > 2*2205)
            self.assertLess(fail,.05)

    def test_concentrated_tail(self):
        self.assertIsNone(moment.check(9,2,2205,1000,10**6,10**9))

    def test_scale_invariance(self):
        for n in (1,30,1000,100000):
            self.assertEqual(tilt.parameter(1,1,n),tilt.parameter(2,2,n))
            self.assertEqual(moment.check(1,1,n,n,n,n),moment.check(2,2,n,n,n,n))
