"""Commit before drawing. Exact counts and price per encoded length."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from random import Random
from .credit import volume
from .priced import run


def pivot(js, nums, den, rng):
    """Expectation-preserving pair moves followed by one upward rounding."""
    active = [(j, nums[j]) for j in js if nums[j] < den]
    picked = [j for j in js if nums[j] == den]
    while len(active) >= 2:
        i, x = active.pop()
        j, y = active.pop()
        up, down = min(den-x,y), min(x,den-y)
        move = up if rng.randrange(up+down) < down else -down
        for k, z in ((i,x+move),(j,y-move)):
            if z == den:
                picked.append(k)
            elif z:
                active.append((k,z))
    if active:
        picked.append(active[0][0])
    return picked


@dataclass
class Completion:
    buckets: list
    nums: dict
    den: int
    cost: int
    reserve: int

    def sample(self, rng):
        return [j for js in self.buckets for j in pivot(js,self.nums,self.den,rng)]

    def randomized(self):
        return any(sum(self.nums[j] for j in js) <= (len(js)-1)*self.den
                   for js in self.buckets)


def quote(p, ids, h, tail, randomize):
    """ids are in decreasing density order. tail is a fraction in eighths."""
    end, r = len(ids), p.g*h
    while end and 8*(p.g*h-r+p.t*p.w[ids[end-1]]) <= tail*p.g*h:
        r -= p.t*p.w[ids[end-1]]
        end -= 1
    den = (p.t+p.g)*r if randomize and r else 1
    by_length = defaultdict(list)
    nums = {}
    for j in ids[:end]:
        by_length[p.lengths[j]].append(j)
        nums[j] = min(den,p.t*(r+3*p.g*p.w[j])) if randomize and r else den
    buckets = [by_length[s] for s in sorted(by_length)]
    labels = []
    for js in buckets:
        count = (sum(nums[j] for j in js)+den-1)//den
        labels.extend([p.lengths[js[0]]]*count)
    cost = sum(len(chunk)*chunk[-1] for i in range(0,len(labels),p.width)
               for chunk in [labels[i:i+p.width]])
    return Completion(buckets,nums,den,cost,r)


def offers(p, ids, h):
    # Deterministic alternative always competes, with ties favoring certainty.
    det = quote(p,ids,h,8,False)
    best = min([det]+[quote(p,ids,h,c,True) for c in (0,4,6,7,8)],key=lambda c:c.cost)
    return det, best


def checkpoints(p):
    order = sorted(range(len(p.groups)), key=lambda i:-sum(p.w[j] for j in p.groups[i]))
    sizes = sorted({(a*len(order)+7)//8 for a in range(9)})
    return order, sizes


def execute(p, budget, seed, evaluate, *, randomize=True, premium=True):
    if type(budget) is not int or budget<0:
        raise ValueError("invalid token cutoff")
    cap = min(budget,11*p.first//10) if premium else budget
    seen = {}
    paid = 0
    def fetch(js):
        nonlocal paid
        new = [j for j in js if j not in seen]
        if new:
            values = tuple(evaluate(new))
            if len(values)!=len(new) or any(v not in (0,1) for v in values):
                raise ValueError("invalid labels")
            seen.update(zip(new,values))
            paid += volume(new,p.lengths)
        return [seen[j] for j in js]
    ids = sorted(range(p.n),key=lambda j:(Fraction(p.lengths[j],p.w[j]),-p.w[j]))
    order, sizes = checkpoints(p)
    done = h = mass = 0
    total = sum(p.w)
    for size in sizes:
        for i in order[done:size]:
            js = p.groups[i]
            bits = fetch(js)
            mass += sum(p.w[j] for j in js)
            h += sum(p.w[j]*b for j,b in zip(js,bits))
            if p.t*(total-mass)<=p.g*h:
                return [bool(seen.get(j)) for j in range(p.n)],paid,"certain"
        done = size
        if paid>cap:
            break
        remaining = [j for j in ids if j not in seen]
        c = offers(p,remaining,h)[int(randomize)]
        if paid+c.cost<=cap:
            target = paid+c.cost
            keys = c.sample(Random(seed))
            for i in range(0,len(keys),p.width):
                fetch(keys[i:i+p.width])
            assert paid==target
            return [bool(seen.get(j)) for j in range(p.n)],paid,("sample" if c.randomized() else "certain")
    a = run(p.w,p.lengths,p.tau,p.width,"density",fetch)[0]
    return a,paid,"fallback"
