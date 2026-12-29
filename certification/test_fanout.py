from fractions import Fraction as F
from itertools import combinations, product
from math import prod
import unittest

from certification.fanout import Q,S,deterministic,key_policy,lower_check,pivot_step,plan,power


def enumerate_rounding(coordinates,mass=F(1)):
    ids = [i for i,x in enumerate(coordinates) if 0<x<S]
    if not ids:
        yield coordinates,mass
        return
    i,j = ids[-1],ids[-2]
    a,b = coordinates[i],coordinates[j]
    lo,hi,num,den = pivot_step(a,b)
    for v,p in ((lo,F(den-num,den)),(hi,F(num,den))):
        child = coordinates.copy()
        child[i],child[j] = v,a+b-v
        yield from enumerate_rounding(child,mass*p)


class FanoutTests(unittest.TestCase):
    def test_power(self):
        for z,k in product((Q+1,Q+Q//3,2*Q+7),range(-21,22)):
            exact = F(z,Q)**k*Q
            self.assertLessEqual(power(z,k,False),exact)
            self.assertGreaterEqual(power(z,k),exact)

    def test_inclusion_and_negative_dependence(self):
        for x in product((0,S//5,S//2,3*S//4,S),repeat=4):
            outcomes = list(enumerate_rounding(list(x)+[(-sum(x))%S]))
            self.assertEqual(sum(p for a,p in outcomes),1)
            for row,p in outcomes:
                self.assertEqual(sum(row)//S,(sum(x)+S-1)//S)
            for i in range(4):
                self.assertEqual(sum(row[i]*p for row,p in outcomes),x[i])
            for mask in range(16):
                subset = [j for j in range(4) if mask>>j&1]
                self.assertLessEqual(sum(p for row,p in outcomes if all(row[i]==0 for i in subset)),
                                     prod(F(S-x[j],S) for j in subset))

    def test_actual_failure(self):
        # Exact enumeration of both rounds of coins and every hidden fact table.
        checked = mixed = 0
        for w,y,tau in product(((3,2,1),(5,3,2,1),(2,2,2)),(2,4,7,11),(F(2,3),F(3,4))):
            ans = plan(w,y,tau,Q+Q//3,F(1,4))
            if ans is None:
                continue
            x,q = ans["probes"],ans["coins"]
            checked += 1
            mixed += int(any(x) and any(q))
            support = list(enumerate_rounding(x+[(-sum(x))%S]))
            for truth in product((0,1),repeat=len(w)):
                failure = 0
                for mask,p in support:
                    for guesses in product((0,1),repeat=len(w)):
                        mass = p*prod(F(a if b else S-a,S) for a,b in zip(q,guesses))
                        if not mass:
                            continue
                        margin = 2*(1-tau)*y
                        for i,v in enumerate(w):
                            r = truth[i] if mask[i] else guesses[i]
                            margin += v*(2*r*truth[i]-tau*(r+truth[i]))
                        failure += mass*(margin<0)
                self.assertLessEqual(failure,F(1,4))
                self.assertLessEqual(float(failure),ans["risk_bound"]+1e-15)
        self.assertGreater(checked,3)
        self.assertGreater(mixed,0)

    def test_deterministic(self):
        for w,y,tau,split in product(((1,1,2),(2,3,4)),(0,2,7),(F(2,3),F(3,4)),(True,False)):
            # Adversary answers no on every probe, then chooses each remaining key.
            for b in range(len(w)+1):
                ok = False
                for rem in combinations(w,len(w)-b):
                    options = [range(k+1) if split else [0,k] for k in rem]
                    for pred in product(*options):
                        if all(2*(1-tau)*y+sum(2*h*a-tau*(h+k*a) for k,h,a in zip(rem,pred,t))>=0
                               for t in product((0,1),repeat=len(rem))):
                            ok = True
                            break
                if ok:
                    break
            self.assertEqual(b,deterministic(w,y,tau,split))

    def test_adaptive_bound(self):
        # Exhaust optimal adaptive policies via a Bellman recursion at a fixed prior.
        from functools import lru_cache
        for w in [(1,2,4),(2,3,5,7)]:
            z,m,t,g = Q+Q//5,Q+Q//4,3,2
            Z,M = F(z,Q),F(m,Q)
            prior = []
            for size in w:
                A,H = power(z,-t*size),power(z,g*size)
                prior.append(F(min(S*(Q-A)//(H+Q-2*A),
                                   S*Q*(m-Q)//(Q*(H-Q)+m*(Q-A))),S))

            @lru_cache(None)
            def best(ids,b,margin):
                chance = 0
                # Allow arbitrary partial reports and early stopping.
                for h in product(*(range(w[j]+1) for j in ids)):
                    success = 0
                    for x in product((0,1),repeat=len(ids)):
                        prob = prod(prior[j] if a else 1-prior[j] for j,a in zip(ids,x))
                        gain = sum(8*a*r-t*(r+w[j]*a) for j,a,r in zip(ids,x,h))
                        success += prob*(margin+gain>=0)
                    chance = max(chance,success)
                if b:
                    for j in ids:
                        other = tuple(k for k in ids if k!=j)
                        chance = max(chance,(1-prior[j])*best(other,b-1,margin)+
                                     prior[j]*best(other,b-1,margin+g*w[j]))
                return chance

            for b in range(len(w)+1):
                ok,bound = lower_check(w,0,F(3,4),z,m,b)
                self.assertLessEqual(best(tuple(range(len(w))),b,0),bound*F(19,20))
                self.assertEqual(ok,bound<F(1,10))

    def test_coin_moments(self):
        for size in range(1,10):
            z,t,g = Q+Q//5,9,2
            x,q,factor = key_policy(z,t,g,size)
            Z = F(z,Q)
            self.assertLessEqual((S-x)*Z**(t*size)+x*Z**(-g*size),S)
            self.assertLessEqual(max((S-q)+q*Z**(t*size),(S-q)*Z**(t*size)+q*Z**(-g*size)),
                                 F(S*factor,Q))

