from fractions import Fraction as F
from itertools import product
from math import comb
from random import Random
from unittest import TestCase

from .commit import decide,eligible,split_loss
from .priced import run, lower_bound


class CommitTest(TestCase):
    def test_exhaustive_stop(self):
        w,l=[4,1,9,8,5,4,6,2,7],[1,6,2,5,1,3,5,10,3]
        for y in product((0,1),repeat=len(w)):
            calls = []
            def query(js):
                calls.append(tuple(js))
                return [y[j] for j in js]
            run(w,l,"3/4",2,"density",query)
            full = set(calls)
            for mode in ("whole","split","coin"):
                calls.clear()
                r = decide(w,l,"3/4",2,query,mode=mode)
                self.assertLessEqual(set(calls),full)
                self.assertEqual(len(r.observed),sum(map(len,calls)))
                self.assertEqual(r.padded,sum(len(js)*max(l[j] for j in js) for js in calls))
                if mode=="whole":
                    self.assertLessEqual(lower_bound(w,l,"3/4",r.observed),r.tokens)

    def test_uniform_dominates_every_zero_error_certificate(self):
        w = l = [1]*1024
        a = decide(w,l,"9/10",16,lambda js:[1]*len(js))
        self.assertEqual(a.kind,"coin")
        self.assertLess(a.padded,lower_bound(w,l,"9/10",a.observed))
        # All unresolved keys have unit mass, so only the number of
        # hidden positives matters. Evaluate the entire tail distribution.
        q = F(9,20)
        n = a.u
        def probs(m):
            return [comb(m,k)*q**k*(1-q)**(m-k) for k in range(m+1)]
        for m in (0,n//4,n//2,n):
            neg = probs(n-m)
            cdf = [F(0)]
            for value in neg:
                cdf.append(cdf[-1]+value)
            risk = F(0)
            for k,p in enumerate(probs(m)):
                allowed = (a.g*(a.h+k)-a.t*(m-k))//a.t
                risk += p*(1-cdf[max(0,min(len(neg),allowed+1))])
            self.assertLessEqual(risk,F(1,20))

    def test_integer_boundary_and_split(self):
        for t,g in ((9,2),(19,2),(2,2)):
            for w in range(1,100):
                self.assertEqual(split_loss(t,g,w),min(max(t*j,t*w-(t+g)*j) for j in range(w+1)))
            for n in range(1,80):
                for h in range(0,600,7):
                    gap = F(g*h)-F(t*t*n,2*t+g)
                    self.assertEqual(eligible(t,g,h,n,n),gap>=0 and gap*gap>=F(3*n,2)*(t+g)**2)

    def test_seed_independent_accounting(self):
        rng = Random(262)
        for case in range(40):
            w = [rng.randrange(1,20) for i in range(397)]
            l = [rng.randrange(1,99) for i in w]
            y = [rng.randrange(2) for i in w]
            calls = []
            def read(js):
                calls.append(tuple(js))
                return [y[j] for j in js]
            rule = decide(w,l,"9/10",16,read)
            count = len(calls)
            for seed in range(15):
                a = rule.answer(seed)
                self.assertTrue(all(a[j]==y[j] for j in rule.observed))
            self.assertEqual(len(calls),count)
            calls.clear()
            run(w,l,"9/10",16,"density",read)
            self.assertLessEqual(rule.padded,sum(len(js)*max(l[j] for j in js) for js in calls))
