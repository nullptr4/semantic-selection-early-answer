from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from .stop_bound import certificate
from .priced import lower_bound


class StopBounds(TestCase):
    def test_polynomial(self):
        # Integer coefficients in ascending order, no floating-point checks.
        coeff = [0]*5
        for i,x in enumerate((-75,224,-64)):
            for j,y in enumerate((196,224,64)):
                coeff[i+j] += x*y
        self.assertEqual(coeff,[-14700,27104,32832,0,-4096])
        self.assertGreater(F(9*(coeff[0]+coeff[2]+3*coeff[4]),1000000),F(1,20))

    def test_boundary_validation(self):
        for tau in ("1/2","3/5"):
            with self.assertRaises(ValueError):
                certificate([1,2],[5,3],tau,{})
        for bad in ({3:True},{-1:1},{0:2}):
            with self.assertRaises(ValueError):
                certificate([1,2],[5,3],"9/10",bad)

    def test_every_subset(self):
        w,c = [1,4,3,1,9,2],[2,9,2,4,7,19]
        for t,g in [(2,2),(3,2),(9,2),(19,2)]:
            tau = F(2*t,2*t+g)
            for y in product((0,1),repeat=len(w)):
                seen = {j:y[j] for j in (1,3,4,5)}
                b = certificate(w,c,tau,seen)
                self.assertEqual(b["whole"],lower_bound(w,c,tau,seen))
                self.assertGreaterEqual(b["random"],b["relaxed"])
                self.assertLessEqual(b["split"],b["whole"])
                self.assertLessEqual(b["random"],b["whole"])
                for x in product((0,1),repeat=len(w)):
                    h = sum(a*v*bit for a,v,bit in zip(x,w,y))
                    tail = [a for a,z in zip(w,x) if not z]
                    price = sum(a*z for a,z in zip(c,x))
                    if g*h>=t*sum(tail):
                        self.assertLessEqual(b["whole"],price)
                    loss = sum(min(max(t*j,t*a-(t+g)*j) for j in range(a+1)) for a in tail)
                    if g*h>=loss:
                        self.assertLessEqual(b["split"],price)
                    excess = (2*t+g)*g*h-t*t*sum(tail)
                    if excess>=0 and 64*excess**2>=9*t**3*(t+g)*sum(a*a for a in tail):
                        self.assertLessEqual(b["random"],price)

    def test_nontrivial_correction(self):
        b = certificate([4,1,1,1],[1,2,3,4],"9/10",{0:1})
        self.assertGreater(b["random"],b["relaxed"])

