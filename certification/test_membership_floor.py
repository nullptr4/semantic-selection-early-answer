from fractions import Fraction
from itertools import combinations
import unittest

from certification.membership_floor import direction_floor,query_floor


class MembershipTest(unittest.TestCase):
    def test_harmful_subsets(self):
        # Exhaustively check each successful report, including empty answers.
        def passes(y,z,t):
            return 2*len(y&z)>=t*(len(y)+len(z))
        for n in range(1,9):
            universe=set(range(n))
            for p in range(n+1):
                y=set(range(p))
                for t in map(Fraction,("1","0.95","0.9","0.8","0.6")):
                    for mask in range(1<<n):
                        z={i for i in universe if mask>>i&1}
                        if not passes(y,z,t):
                            continue
                        for eligible,denom in [(universe-y,t),(y,2-t)]:
                            k=int(2*(1-t)*p/denom)
                            self.assertLessEqual(len(eligible&(y^z)),k)
                            for flip in combinations(eligible-(y^z),k+1):
                                self.assertFalse(passes(y^set(flip),z,t))

    def test_exact_and_sparse(self):
        for n in range(1,50):
            for p in range(n+1):
                self.assertEqual(query_floor("Q1",n,p,target=1,delta=0),n+p)
                self.assertEqual(query_floor("Q3",n,p,target=1,delta=0),2*n-p)
            self.assertEqual(query_floor("Q7",n,0,enabled=n),Fraction(9*n,10))
            self.assertEqual(query_floor("Q7",n,0,enabled=0),0)
        with self.assertRaises(ValueError):
            direction_floor(1,2,"remove")
        with self.assertRaises(ValueError):
            query_floor("Q7",10,4,enabled=2)

