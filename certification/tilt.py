"""Finite Hoeffding test via the tangent to the squared-fanout mixture."""
from fractions import Fraction as F
from math import isqrt
from operator import index
from random import Random

from .commit import eligible
from .packing import batches
from .priced import inputs

GRID = 1 << 48


def parameter(t,g,v):
    # tau=t/m, d=g/m, s=t*(t+g)/m^2. Round sqrt(3/(2*s*V)) upward.
    num = 3*(2*t+g)**2*GRID**2
    den = 8*t*(t+g)*v
    return 1+isqrt((num-1)//den)


def test(t,g,h,u,v):
    if t*u<=g*h:
        return "whole",0
    if eligible(t,g,h,u,v):
        return "coin",0
    k = parameter(t,g,v)
    # q+(1-tau)*(k/GRID)*sqrt(v) <= 1
    if g*g*k*k*v > (t+g)**2*GRID**2:
        return None
    if ((2*t+g)*g*h-t*t*u)*GRID >= 2*k*t*(t+g)*v:
        return "tilt",k
    return None


def probability(t,g,k,weight):
    return F(t*GRID+g*k*weight,(2*t+g)*GRID)


def draw(w,state,seed):
    t,g,k,seen = (state[key] for key in ("t","g","k","seen"))
    rng = Random(seed)
    if state["kind"]=="whole":
        return [seen.get(j,0) for j in range(len(w))]
    scale = GRID if k else 1
    return [seen[j] if j in seen else
            int(rng.randrange((2*t+g)*scale)<t*scale+g*k*weight)
            for j,weight in enumerate(w)]


def decide(weights,lengths,tau,width,evaluate,known=0,*,use_moment=False):
    w,l,t,g = inputs(weights,lengths,tau)
    h = index(known)
    if h<0 or type(width) is not int or width<1:
        raise ValueError("invalid initial positive mass or batch size")
    start = 0
    u,v = sum(w),sum(z*z for z in w)
    if use_moment:
        from .moment import check
        cube = sum(z**3 for z in w)
    def stopping_rule():
        stop = test(t,g,h,u,v)
        if stop or not use_moment:
            return stop
        return check(t,g,h,u,v,cube)
    ids = sorted(range(len(w)),key=lambda j:(F(l[j],w[j]),-w[j]))
    seen = {}
    def finish(stop):
        kind,k = stop
        return dict(kind=kind,t=t,g=g,k=k,h=h,u=u,v=v,seen=seen)
    stop = stopping_rule()
    if stop:
        return finish(stop)
    while start<len(ids):
        gap = t*u-g*h
        end = start
        while gap>0:
            gap -= (t+g)*w[ids[end]]
            end += 1
        end = min(len(ids),((end+width-1)//width)*width)
        groups = sorted(batches(ids[start:end],l,width,True),key=lambda js:-sum(w[j] for j in js))
        for js in groups:
            for j,b in zip(js,evaluate(js),strict=True):
                if b not in (0,1):
                    raise ValueError("invalid label")
                seen[j] = int(b)
                h += w[j]*int(b)
                u -= w[j]
                v -= w[j]**2
                if use_moment:
                    cube -= w[j]**3
            stop = stopping_rule()
            if stop:
                return finish(stop)
        start = end
    raise AssertionError("census")

