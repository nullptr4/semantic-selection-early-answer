"""Compile an expected-price sufficient condition from metadata, never from labels."""
from fractions import Fraction as F
from math import comb

from certification.commit import eligible
from certification.packing import batches
from .frontload import Plan, DRAWS, max_negatives, charge


def bin_tail(n,neg,total,j):
    return F(total**n-sum(comb(n,i)*neg**i*(total-neg)**(n-i) for i in range(j+1)),total**n)


class Frontier:
    def __init__(self,w,l,tau):
        plan = Plan(w,l,tau)
        self.w,self.l,self.total = plan.w,plan.l,sum(plan.w)
        self.t,self.g = tau.numerator,2*(tau.denominator-tau.numerator)
        self.j = max_negatives(tau,80)
        self.minimum = plan.minimum
        order = sorted(range(len(w)),key=lambda j:(F(l[j],w[j]),-w[j]))
        need = (tau/(2-tau))**2*self.total
        self.floor = F(0)
        for j in order:
            self.floor += min(need,w[j])*F(l[j],w[j])
            need -= w[j]
            if need<=0:
                break
        assert self.floor<=self.minimum
        target = self.t*self.total
        end = 0
        while target>0:
            target -= (self.t+self.g)*w[order[end]]
            end += 1
        groups = list(batches(order[:16*((end+15)//16)],l,16,True))
        groups.sort(key=lambda g:-sum(w[j] for j in g))
        assert list(map(tuple,groups[:len(plan.prefix)]))==plan.prefix
        paid = seen = 0
        v = sum(a*a for a in w)
        self.prefixes = []
        for group in groups:
            seen += sum(w[j] for j in group)
            v -= sum(w[j]**2 for j in group)
            paid += charge(group,l)
            self.prefixes.append((paid,seen,v))
        self.cap = 16*sum(sorted(l,reverse=True)[:(len(l)+15)//16])
        assert self.shadow(0)==self.minimum
        present = {j for g in plan.prefix for j in g}
        outside = [(a,b) for j,(a,b) in enumerate(zip(w,l)) if j not in present]
        mu = F(sum(a*b for a,b in outside),self.total)
        var = F(sum(a*b*b for a,b in outside),self.total)-mu*mu
        assert var>=0
        pad = 15*(max(l)-min(l))
        self.first = DRAWS*F(sum(a*b for a,b in zip(w,l)),self.total)+pad
        gap = F(self.minimum,20)-pad-DRAWS*mu
        self.reject = DRAWS*var/(DRAWS*var+gap**2) if gap>0 else F(1)

    def shadow(self,neg):
        for paid,seen,v in self.prefixes:
            h = max(0,seen-neg)
            u = self.total-seen
            if self.t*u<=self.g*h or eligible(self.t,self.g,h,u,v):
                return paid
        return self.cap

    def upper(self,neg):
        miss = bin_tail(DRAWS,neg,self.total,self.j)
        return self.first+(self.shadow(neg)+F(self.minimum,20))*min(1,self.reject+miss)

    def threshold(self):
        lo,hi = -1,self.total
        assert self.upper(hi)>=self.floor
        while hi-lo>1:
            mid = (hi+lo)//2
            if self.upper(mid)<self.floor:
                lo = mid
            else:
                hi = mid
        assert self.upper(hi)>=self.floor and (lo<0 or self.upper(lo)<self.floor)
        return lo
