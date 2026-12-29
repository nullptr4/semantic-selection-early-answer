from fractions import Fraction as F
from itertools import product
from math import sqrt,log
from unittest import TestCase
from .cost_window import allocation,window,radius,endpoints,round_probes
from random import Random


class TestWindow(TestCase):
    def test_tied_density_uses_cheaper_key_first(self):
        # Equal price per row gives the same fractional optimum, but the
        # last probe rounds up to the price of a whole key.
        a = window([1,2],[1,2],20,"9/10")
        b = window([2,1],[2,1],20,"9/10")
        self.assertEqual(a["upper"],1)
        self.assertEqual(b["upper"],a["upper"])
        self.assertEqual(b["probes"],a["probes"][::-1])
        self.assertEqual(b["coins"],a["coins"][::-1])

    def test_fractional_and_integer_costs(self):
        self.assertEqual(allocation([2,3,5],[4,1,3],4),(F(8,5),(0,1,F(1,5))))
        for n in (1,3,13,1000000):
            a = radius(n,F(1,40))
            self.assertAlmostEqual(float(a),sqrt(n*log(40)/2),places=10)
        self.assertEqual(radius(0,F(1,2)),0)

    def test_anchor_and_census(self):
        self.assertEqual(window([1]*6,[1]*6,0,"9/10")["upper"],6)
        self.assertEqual(window([5,2],["1/3",7],100,"3/4")["upper"],0)
        for args in (([],[],0,0.9),([1],[0],0,0.9),([1],[1],-2,0.9),([1],[1],0,1)):
            with self.assertRaises(ValueError):
                window(*args)

    def test_all_small_fixed_inputs(self):
        for w in product((1,3),repeat=4):
            for t in (F(1,3),F(3,4),F(19,20)):
                for y in (0,4,15,70):
                    c = (F(1,4),1,2,7)
                    a = window(w,c,y,t)
                    self.assertTrue(0<=a["lower"]<=a["center"]<=a["upper"]<=sum(c))
                    if a["upper"]==sum(c):
                        continue
                    for x,q in zip(a["probes"],a["coins"]):
                        self.assertTrue(0<=q<=1 and 0<=x<=t/(2-t))
                        self.assertEqual(-(1-x)*q*t,
                                         2*(1-t)*x+(1-x)*((2-t)*q-t))

    def test_dominant_cost_and_margin(self):
        t = F(3,4)
        n = 4096
        a = window([1]*n,[1]*(n-1)+[n**3],n//4,t)
        self.assertEqual(a["probes"][-1],0)
        self.assertLess(a["upper"],n)
        self.assertGreater(a["lower"],0)
        self.assertTrue(any(0<x<t/(2-t) for x in a["probes"]))
        mu = 2*(1-t)*(n//4)-sum((1-x)*q*t for x,q in zip(a["probes"],a["coins"]))
        self.assertGreaterEqual(mu,(2-t)*radius(n,F(1,20)))
        self.assertLess(a["upper"]-sum(a["probes"]),1)
        for seed in range(3):
            draws = round_probes(a["probes"],[1]*(n-1)+[n**3],Random(seed))
            self.assertFalse(draws[-1])
            self.assertEqual(sum(draws),a["upper"])

    def test_every_weighted_rounding_path(self):
        # Enumerate the entire joint distribution, including final rounding up.
        def paths(x,c):
            ids = [i for i,p in enumerate(x) if 0<p<1]
            if len(ids)<2:
                return [(F(1),tuple(bool(v) for v in x))]
            i,j = ids[-2:]
            lo,hi,p = endpoints(x[i],x[j],c[i],c[j])
            out = []
            for prob,pair in ((p,hi),(1-p,lo)):
                t = list(x)
                t[i],t[j] = pair
                self.assertEqual(sum(a*b for a,b in zip(x,c)),sum(a*b for a,b in zip(t,c)))
                out.extend((prob*q,draw) for q,draw in paths(t,c))
            return out
        for c in ((1,1,1,1),(1,9,2,3),(1000,1,4,1),(F(1,7),3,1,F(2,3))):
            for x in ((F(1,3),)*4,(F(2,5),F(8,9),F(1,7),F(1,2))):
                dist = paths(x,c)
                self.assertEqual(sum(p for p,_ in dist),1)
                total = sum(a*b for a,b in zip(x,c))
                for _,z in dist:
                    self.assertTrue(total<=sum(a*b for a,b in zip(z,c))<total+max(c))
                for mask in product((0,1),repeat=4):
                    upper = F(1)
                    for h,a in zip(mask,x):
                        upper *= 1-a*h
                    mass = sum(p for p,z in dist if not any(b and h for b,h in zip(z,mask)))
                    self.assertLessEqual(mass,upper)
