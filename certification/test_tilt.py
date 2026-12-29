from fractions import Fraction as F
from itertools import product
import unittest

from .tilt import GRID,parameter,probability,decide,draw


class TiltTests(unittest.TestCase):
    def test_rounding_and_tangent(self):
        for tau in (F(2,3),F(9,10),F(19,20),F(999,1000)):
            t,g = tau.numerator,2*(tau.denominator-tau.numerator)
            s = tau*(2-tau)
            w = [1,3,5,8,20]
            v = sum(a*a for a in w)
            k = parameter(t,g,v)
            self.assertLess(2*F(k-1,GRID)**2*s*v,3)
            self.assertGreaterEqual(2*F(k,GRID)**2*s*v,3)
            for labels in product((0,1),repeat=len(w)):
                mu = radius2 = F(0)
                for x,y in zip(w,labels):
                    p = probability(t,g,k,x)
                    self.assertTrue(0<p<1)
                    delta = (tau-2*y)*x
                    mu += y*tau*x+p*delta
                    radius2 += F(3,2)*delta**2
                gap = tau**2*sum(w)/2+F(k,GRID)*s*v-mu
                self.assertTrue(gap>0 and gap**2>=radius2)

    def test_prepaid(self):
        def forbidden(js):
            self.fail("already certified")
        state = decide([1]*10,[2]*10,F(9,10),16,forbidden,45)
        self.assertEqual(state["kind"],"whole")
        self.assertEqual(draw([1]*10,state,7),[0]*10)
        state = decide([1]*1000,[2]*1000,F(9,10),16,forbidden,2225)
        self.assertEqual(state["kind"],"tilt")
        self.assertEqual(state["seen"],{})

    def test_all_negative(self):
        w = [2,3,5]
        state = decide(w,[1,2,1],F(9,10),2,lambda js:[0]*len(js))
        self.assertEqual(state["u"],0)
        self.assertEqual(draw(w,state,0),[0]*3)

