from fractions import Fraction as F
from itertools import product
from unittest import TestCase
from .credit import Plan,volume
from .service import Service
from .priced import run


class ServiceTest(TestCase):
    def test_all_small_transcripts(self):
        w = [7,2,5,1,8,2,3]
        l = [16,21,1,7,13,1,2]
        for tau in ("2/3","9/10"):
            p = Plan(w,l,tau,2)
            rule = Service(p,0)
            for y in product((0,1),repeat=len(w)):
                trace = []
                def fetch(js):
                    trace.append(js)
                    return [y[j] for j in js]
                a,_,_ = run(w,l,tau,2,"density",fetch)
                d = sum(volume(js,l) for js in trace)
                for obs in product((0,1),repeat=len(w)):
                    s = {j:y[j] for j,b in enumerate(obs) if b}
                    self.assertGreaterEqual(rule.upper(s),d)
                for b in (0,d-1,d,d+1,rule.upper({})+5):
                    for seed in (0,1,2,3):
                        trace.clear()
                        ans,r = Service(p,b).execute(seed,fetch)
                        self.assertEqual(sum(volume(js,l) for js in trace),r["padded"])
                        self.assertLessEqual(r["padded"],max(b,d))
                        if r["release"]:
                            self.assertLessEqual(d,b)
                        else:
                            self.assertEqual(ans,a)

    def test_statistical_and_deterministic(self):
        p = Plan([1]*512,[1]*512,F(9,10))
        for b in (100,432,700):
            a,r = Service(p,b).execute(1,lambda js:[1]*len(js))
            self.assertEqual(r["release"],b==700)
            self.assertLessEqual(r["padded"],432)
        with self.assertRaises(ValueError):
            Service(p,-1)
