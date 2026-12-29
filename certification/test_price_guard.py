from fractions import Fraction as F
from itertools import product
from random import Random
from unittest import TestCase

from .price_guard import guarded
from .credit import volume
from .priced import run


class GuardTest(TestCase):
    def test_long_key(self):
        w = [10000,1001,1,1,1]+[950]*19+[949]
        l = [1,1000,1,1,1]+[1000]*20
        y = [1,0,1,1,1]+[0]*20
        groups = []
        def fetch(js):
            groups.append(js)
            return [y[j] for j in js]
        run(w,l,"1/2",4,"density",fetch)
        self.assertEqual(sum(volume(js,l) for js in groups),4000)
        groups.clear()
        a,p,sw = guarded(w,l,"1/2",4,fetch)
        self.assertTrue(sw)
        self.assertEqual(p,2)
        self.assertEqual(sum(v*b for v,b in zip(w,a)),10001)

    def test_all_and_random(self):
        rng = Random(348)
        for n in (4,6,8):
            masks = list(product((0,1),repeat=n))
            for _ in range(5):
                w = [rng.randint(1,50) for _ in range(n)]
                l = [rng.randint(1,90) for _ in range(n)]
                sets = [(sum(c*b for c,b in zip(l,m)),[j for j,x in enumerate(m) if x]) for m in masks]
                sets.sort()
                t,g = rng.choice([(1,2),(2,2),(9,2),(19,2)])
                tau = F(2*t,2*t+g)
                for y in masks:
                    gain = [(t+g*b)*v for v,b in zip(w,y)]
                    opt = next(c for c,js in sets if sum(gain[j] for j in js)>=t*sum(w))
                    for factor in (0,F(3,2)):
                        seen = set()
                        need = t*sum(w)
                        def fetch(js):
                            nonlocal need
                            self.assertFalse(seen.intersection(js))
                            if not factor:
                                best = max(F(min(need,t*w[j]),l[j]) for j in range(n) if j not in seen)
                                self.assertEqual(len(js),1)
                                closing = [l[j] for j in range(n) if j not in seen and t*w[j]>=need]
                                if closing and min(closing)<=sum(l[j] for j in seen):
                                    self.assertEqual(l[js[0]],min(closing))
                                    self.assertGreaterEqual(t*w[js[0]],need)
                                else:
                                    self.assertEqual(F(min(need,t*w[js[0]]),l[js[0]]),best)
                            seen.update(js)
                            need -= sum(gain[j] for j in js)
                            return [y[j] for j in js]
                        a,p,_ = guarded(w,l,tau,3,fetch,factor)
                        self.assertLessEqual(need,0)
                        self.assertGreaterEqual(2*sum(v*x*b for x,b,v in zip(y,a,w)),
                                                tau*sum(v*(x+b) for x,b,v in zip(y,a,w)))
                        self.assertLessEqual(p,(factor+max(3,2*F(t+g,t)))*opt)
