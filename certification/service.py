"""A fixed-input early-return contract on padded token volume."""
from fractions import Fraction as F
from operator import index

from .credit import volume


class Service:
    def __init__(self,plan,budget,delayed=False):
        self.plan = p = plan
        self.delayed = delayed
        self.priority = sorted(range(len(p.groups)),key=lambda i:-sum(p.w[j] for j in p.groups[i]))
        self.budget = index(budget)
        if self.budget<0:
            raise ValueError("negative budget")
        ids = sorted(range(p.n),key=lambda j:(F(p.lengths[j],p.w[j]),-p.w[j]))
        self.bounds = []
        self.group = {}
        needed = p.t*sum(p.w)
        price = p.first
        for k in range(0,p.n,p.width):
            js = ids[k:k+p.width]
            for j in js:
                self.group[j] = len(self.bounds)
                needed -= p.t*p.w[j]
            if k>=len(p.index):
                price += volume(js,p.lengths)
            self.bounds.append((needed,price))

    def upper(self,seen):
        # With unknown bits negative, find the latest possible stop at a
        # physical batch boundary. Every later block would be unnecessary.
        gains = [0]*len(self.bounds)
        for j,bit in seen.items():
            if bit:
                gains[self.group[j]] += self.plan.g*self.plan.w[j]
        extra = 0
        for amount,(needed,price) in zip(gains,self.bounds):
            extra += amount
            if extra>=needed:
                return price
        raise AssertionError("a census always suffices")

    def execute(self,seed,evaluate):
        return self.plan.execute("credit",seed,evaluate,service=self)
