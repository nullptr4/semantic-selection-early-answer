from fractions import Fraction as F
from itertools import product
from random import Random
from unittest import TestCase

from .cover import execute, pivot, quote
from .credit import Plan, volume
from .priced import run


class CoverTest(TestCase):
    def test_statistical_coverage_extension(self):
        p = Plan([1]*1000, [1]*1000, "9/10")
        y = [1]*112+[0]*888
        for seed in range(10):
            a, cost, why = execute(p,900,seed,lambda js:[y[j] for j in js])
            self.assertEqual(why,"sample")
            self.assertEqual(a,y)
            self.assertLessEqual(cost,900)
        a,cost,why = execute(p,900,0,lambda js:[y[j] for j in js],randomize=False)
        self.assertGreater(cost,900)
        self.assertEqual(why,"fallback")

    def test_rounding_count(self):
        rng = Random(42)
        for x in product(range(1,8), repeat=4):
            picked = pivot(range(4),x,7,rng)
            self.assertEqual(len(set(picked)),(sum(x)+6)//7)
            self.assertTrue(all(i in picked for i,w in enumerate(x) if w==7))

    def test_price_and_paths(self):
        rng = Random(301)
        for i in range(80):
            n = rng.randrange(2,95)
            w = [rng.randrange(1,20) for _ in range(n)]
            l = [rng.randrange(1,9) for _ in range(n)]
            y = [rng.randrange(2) for _ in range(n)]
            p = Plan(w,l,rng.choice(("1/2","3/4","9/10")),rng.choice((1,4,16)))
            batches = []
            def evaluate(js):
                batches.append(tuple(js))
                return [y[j] for j in js]
            run(w,l,p.tau,p.width,"density",evaluate)
            d = sum(volume(js,l) for js in batches)
            for b in (0,d-1,d,d+15):
                for trial in (False,True):
                    batches.clear()
                    a,c,why = execute(p,b,i,evaluate,randomize=trial)
                    self.assertEqual(sum(map(len,batches)),len({j for js in batches for j in js}))
                    self.assertEqual(c,sum(volume(js,l) for js in batches))
                    self.assertLessEqual(c,max(b,d))
                    self.assertLessEqual(10*c,11*d)
                    if why=="sample":
                        self.assertLessEqual(c,b)
                    else:
                        tp = sum(v*x*t for v,x,t in zip(w,a,y))
                        self.assertGreaterEqual(2*tp,F(p.tau)*sum(v*(x+t) for v,x,t in zip(w,a,y)))
            q = quote(p,range(n),1000,0,True)
            js = q.sample(rng)
            self.assertEqual(q.cost,sum(volume(js[j:j+p.width],l) for j in range(0,len(js),p.width)))
