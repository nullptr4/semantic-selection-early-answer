from fractions import Fraction as F
from itertools import product
from math import comb
import unittest

from certification.coverage import guess_rate, negative_risks, rates, risk_profile, uniform_cap
from certification.selection_frontier import posterior_floor


class CoverageTests(unittest.TestCase):
    def test_bucket_matches_independent_tail(self):
        for n,y,tau,p in product(range(8), (0,2), (F(1,3), F(4,5), F(19,20)), (F(1,3), F(4,7))):
            for b in range(n+1):
                nums,den = risk_profile(n,y,b,tau,p)
                self.assertEqual([F(v,den) for v in nums],
                                 [posterior_floor(n-b,y+i,tau,p)[0] for i in range(b+1)])

    def test_negative_completion(self):
        for n,y,tau in product(range(8),(0,2),(F(2,3),F(19,20))):
            for b in range(n+1):
                count = [0]*(n+1)
                for x in range(1<<n):
                    tp = y+(x & ((1<<b)-1)).bit_count()
                    count[x.bit_count()] += 2*tp < tau*(tp+y+x.bit_count())
                self.assertEqual(negative_risks(n,y,b,tau),
                                 [F(v,comb(n,k)) for k,v in enumerate(count)])

    def test_rates(self):
        for tau in (F(1,4),F(4,5),F(19,20)):
            for alpha in (F(1,100),F(1,4),F(1),F(10)):
                empty,uniform = rates(alpha,tau)
                self.assertTrue(0 <= empty <= uniform < 1)
                self.assertEqual(empty == 0, tau**2 <= 4*(1-tau)*alpha)
                if empty:
                    self.assertEqual(2*(1-tau)*(alpha+empty),(1-empty)*tau**2/2)
                    self.assertEqual(2*(1-tau)*(alpha+uniform*tau/2),(1-uniform)*tau**2/2)
                for b in range(21):
                    beta = F(b,20)
                    q = guess_rate(beta,tau)
                    margins = [2*(1-tau)*(alpha+beta*k)+(1-beta)*(2*q*k-tau*(q+k))
                               for k in (0,1)]
                    if q:
                        self.assertEqual(*margins)
                    if beta > uniform:
                        self.assertGreater(min(margins),0)
                    if beta < uniform:
                        self.assertLess(min(margins),0)

    def test_small_cap(self):
        # Full observation of the first b bits, all possible gates and reports
        # under each count, with ties randomized in halves.
        n,y,b,tau,p,delta = 4,0,2,F(4,5),F(1,2),F(1,5)
        nums,den = risk_profile(n,y,b,tau,p)
        _,cap = uniform_cap(n,y,b,tau,p,delta,0)
        for gate in product((F(0),F(1,2),F(1)),repeat=b+1):
            mass = [g*comb(b,i)*p**i*(1-p)**(b-i) for i,g in enumerate(gate)]
            if sum(v*F(r,den) for v,r in zip(mass,nums)) <= delta*sum(mass):
                self.assertLessEqual(sum(mass), cap)

    def test_domain(self):
        for fun,args in [(rates,(0,'.95')), (guess_rate,(2,'.95')),
                          (negative_risks,(3,1,4,'.95')), (risk_profile,(2,1,1,'.95',1)),
                          (uniform_cap,(2,5,2,'.95','.4','.05',1))]:
            with self.assertRaises(ValueError):
                fun(*args)

