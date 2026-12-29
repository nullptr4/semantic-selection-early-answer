import unittest
from fractions import Fraction as F
from itertools import combinations
from math import comb

from .singleton import allow,one_shot,schedule


class SingletonTest(unittest.TestCase):
    def test_all_truths(self):
        # A release risk check without evaluating the tail inversion.
        positive_releases = 0
        for n in range(6,14):
            for draw in range(1,n):
                for known in (0,3,12):
                    accept = {x for x in range(draw+1) if allow(n,draw,x,known)}
                    positive_releases += int(bool(accept))
                    for k in range(n+1):
                        # Enumerate the actual random sample, not guesses.
                        count = 0
                        for pick in combinations(range(n),draw):
                            x = sum(j<k for j in pick)
                            if x in accept:
                                total = known+n-k
                                reported = known+n-x
                                count += 20*total<9*(reported+total)
                        self.assertLessEqual(40*count,comb(n,draw))
        self.assertGreater(positive_releases,0)

    def test_uniform_finish(self):
        w = [1]*619+[3]*354
        for draw in (60,80,100,132):
            seq = schedule(w,7100,draw)
            self.assertEqual(len(seq),len(set(seq)))
            self.assertEqual(len(seq),len(w)-(619-draw)//220)
            self.assertTrue(all(w[j]==3 for j in seq[:354]))
            for truth in ([0]*973,[1]*973,[int(j%3==0) for j in range(973)]):
                calls = []
                def observe(j):
                    calls.append(j)
                    return truth[j]
                a,c,why,b = one_shot(w,observe,7100,draw)
                self.assertEqual(calls,seq[:c])
                self.assertEqual(b,len(seq))
                self.assertTrue(all(a[j]==truth[j] for j in calls))
                if why=="certain":
                    self.assertTrue(all(y<=x for x,y in zip(truth,a)))
                    self.assertGreaterEqual(20*sum(v*x*y for v,x,y in zip(w,truth,a)),
                                            9*sum(v*(x+y) for v,x,y in zip(w,truth,a)))

