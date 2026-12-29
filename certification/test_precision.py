from fractions import Fraction as F
from itertools import product
from random import Random
from unittest import TestCase

from .commit import decide
from .precision import execute,probability,precision_cap


class PrecisionTest(TestCase):
    def test_uniform_prefix(self):
        w = l = [1]*4096
        for pi in (None,F(9,10),F(19,20),F(1)):
            plan = execute(w,l,F(9,10),16,lambda js:[1]*len(js),pi)
            if pi==1:
                self.assertFalse(plan.q)
            else:
                self.assertGreater(plan.q,0)
                self.assertLessEqual(plan.q,F(9,20))
                self.assertLessEqual(plan.q*plan.state.u,plan.cap)

    def test_no_feasible_checkpoint_before_whole_stop(self):
        w = l = [1]*1024
        plan = execute(w,l,"9/10",16,lambda js:[1]*len(js),F(19,20))
        self.assertEqual((plan.state.padded,plan.q),(848,0))

    def test_contract_on_actual_paths(self):
        rng = Random(19)
        for _ in range(12):
            n = 333
            w = [rng.randrange(1,25) for _ in range(n)]
            l = [rng.randrange(2,12) for _ in range(n)]
            y = [rng.randrange(2) for _ in range(n)]
            def read(js):
                return [y[j] for j in js]
            rates = (None,F(9,10),F(19,20),F(1))
            prev = decide(w,l,"9/10",16,read).padded
            for pi in rates:
                plan = execute(w,l,"9/10",16,read,pi)
                self.assertGreaterEqual(plan.state.padded,prev)
                prev = plan.state.padded
                for seed in range(10):
                    a,_ = plan.answer(seed)
                    hit = sum(i*j*k for i,j,k in zip(w,y,a))
                    self.assertGreaterEqual(hit,(pi or 0)*sum(i*j for i,j in zip(w,a)))
            self.assertEqual(prev,decide(w,l,"9/10",16,read,mode="whole").padded)

    def test_integer_radius_and_cap(self):
        for h,m in product(range(0,500,11),range(1,100,3)):
            pi = F(9,10)
            cap = precision_cap(pi,h,m)
            q = probability(9,2,h,m,m,cap)
            if q:
                margin = F(2*h-9*m,11)+q*m
                self.assertGreaterEqual(margin,0)
                self.assertGreaterEqual(margin**2,2*m)
                self.assertGreaterEqual(cap-q*m,0)
                self.assertGreaterEqual((cap-q*m)**2,2*m)
                self.assertLessEqual(q,pi/2)
            self.assertEqual(cap,min(m,h//9))
        for pi in ("0","-1","4/3"):
            with self.assertRaises(ValueError):
                precision_cap(pi,3,7)
