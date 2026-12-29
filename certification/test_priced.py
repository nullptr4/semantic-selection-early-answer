from fractions import Fraction as F
from itertools import product
from unittest import TestCase
from .priced import run, lower_bound, ARMS
from .credit import Plan, volume


class PriceTest(TestCase):
    def test_small_certificates(self):
        w,l = [2,5,1,8,3,2],[1,23,3,7,8,11]
        sets = list(product((0,1),repeat=len(w)))
        for tau in (F(2,3),F(9,10)):
            rho = tau/(2-tau)
            for y in sets:
                def sufficient(mask):
                    return sum((tau+2*(1-tau)*b)*v*m for b,v,m in zip(y,w,mask))>=tau*sum(w)
                opt = min(sum(x*v for x,v in zip(l,mask)) for mask in sets if sufficient(mask))
                oracle = lower_bound(w,l,tau,dict(enumerate(y)))
                self.assertLessEqual(oracle,opt)
                for mode in ARMS:
                    groups = []
                    def evaluate(js):
                        groups.append(js)
                        return [y[j] for j in js]
                    a,n,paid = run(w,l,tau,2,mode,evaluate)
                    seen = {j:y[j] for js in groups for j in js}
                    self.assertEqual(len(seen),paid)
                    self.assertLessEqual(lower_bound(w,l,tau,seen),oracle)
                    self.assertTrue(sufficient([int(j in seen) for j in range(len(w))]))
                    self.assertGreaterEqual(2*sum(v*x*b for x,b,v in zip(y,a,w)),
                                            tau*sum(v*(x+b) for x,b,v in zip(y,a,w)))
                    if mode=="density":
                        seq = sorted(range(len(w)),key=lambda j:(F(l[j],w[j]),-w[j]))
                        self.assertLessEqual(sum(l[j] for j in seq[:n-1]),oracle/rho)
                        self.assertEqual(set(seq[:paid]),set(seen))

    def test_pathwise_credit(self):
        w,l = [1,2,1,1,2,3],[4,3,7,27,11,3]
        for width in (1,2,4):
            plan = Plan(w,l,"3/4",width)
            for y in product((0,1),repeat=len(w)):
                baseline = []
                def fetch(js):
                    baseline.append(js)
                    return [y[j] for j in js]
                ref = run(w,l,"3/4",width,"density",fetch)[0]
                price = sum(volume(js,l) for js in baseline)
                for seed in range(6):
                    for k in ("credit","fixed","gated_credit"):
                        used = []
                        def pay(js):
                            used.append(js)
                            return [y[j] for j in js]
                        a,r = plan.execute(k,seed,pay)
                        self.assertEqual(r["padded"],sum(volume(js,l) for js in used))
                        self.assertLessEqual(10*r["padded"],11*price)
                        self.assertEqual(sum(map(len,used)),len({j for js in used for j in js}))
                        if not r["release"]:
                            self.assertEqual(a,ref)

    def test_both_outcomes(self):
        plan = Plan([1]*512,[12]*512,"9/10")
        for y in (0,1):
            _,r = plan.execute("credit",0,lambda js:[y]*len(js))
            self.assertEqual(r["release"],bool(y))
            self.assertGreater(r["credit"],0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Plan([1,2],[0,1],"1/2")
        with self.assertRaises(ValueError):
            run([1],[2],"1/2",1,"density",lambda js:[])
        with self.assertRaises(ValueError):
            lower_bound([1],[1],"1/2",{1:1})

    def test_credit_input_contract(self):
        p = Plan([1,3],iter([2,7]),"9/10",1)
        for x in (True,float("nan"),float("inf"),-.1):
            with self.assertRaises(ValueError):
                p.execute("credit",1,lambda js:[1]*len(js),x)
        with self.assertRaises(ValueError):
            Plan([True],[1],"1/2")
