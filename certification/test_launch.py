from fractions import Fraction as F
from itertools import product
from unittest import TestCase
from .credit import Plan,volume
from .launch import Launch
from .priced import run


class ScheduleTest(TestCase):
    def test_partial_first_block_is_enough(self):
        p = Plan([10]*4+[100]*4+[1]*8,[1]*4+[20]*4+[2]*8,"1/2",4)
        self.assertEqual(p.first,84)
        a,r = Launch(p,100,4).execute(1,lambda js:[j<8 for j in js])
        self.assertTrue(r["forced_certificate"])
        self.assertEqual((r["padded"],r["charged"],sum(a)),(80,4,4))

    def test_force_and_admit(self):
        # Distinct mandatory batches and a paid suffix. An exact completion
        # of the first block must not be followed by additional sampling.
        w,l = [1]*64,[1]*64
        p = Plan(w,l,F(3,4),4)
        for e in (False,True):
            for k in (0,1,4,8):
                for b in (30,40,44,65,70,100):
                    for bit in (0,1):
                        calls = []
                        def fetch(js):
                            calls.append(js)
                            return [bit]*len(js)
                        a,r = Launch(p,b,k,e).execute(5,fetch)
                        self.assertEqual(sum(map(len,calls)),r["padded"])
                        if k==8 and bit:
                            self.assertFalse(r["release"])
                            self.assertEqual(r["padded"],p.first)
                        self.assertLessEqual(r["padded"],max(b,p.first if bit else 64))
                        if r["release"]:
                            self.assertTrue(bit)
                            self.assertLessEqual(r["padded"],b)
        with self.assertRaises(ValueError):
            Launch(p,True,2)
        with self.assertRaises(ValueError):
            Launch(p,11,9)

    def test_partial_batches(self):
        w,l = [3,2,7,1,2,3,1],[1,7,4,1,3,9,1]
        p = Plan(w,l,"3/4",2)
        for y in product((0,1),repeat=len(w)):
            batches = []
            def fetch(js):
                batches.append(js)
                return [y[j] for j in js]
            a = run(w,l,"3/4",2,"density",fetch)[0]
            d = sum(volume(js,l) for js in batches)
            for b in (d-1,d,d+10):
                for k in (0,3,8):
                    for fixed in (True,False):
                        batches.clear()
                        ans,r = Launch(p,b,k,fixed).execute(178,fetch)
                        self.assertEqual(r["padded"],sum(volume(js,l) for js in batches))
                        self.assertLessEqual(10*r["padded"],11*d)
                        self.assertLessEqual(r["padded"],max(b,d))
                        if r.get("forced_certificate"):
                            self.assertGreaterEqual(2*sum(x*b*v for x,b,v in zip(y,ans,w)),
                                                    F(3,4)*sum((x+b)*v for x,b,v in zip(y,ans,w)))
                        elif not r["release"]:
                            self.assertEqual(a,ans)
