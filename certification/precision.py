"""Deterministic acquisition with a pathwise lower bound on precision."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt
from random import Random

from .commit import decide,Decision
from .priced import inputs


def precision_cap(pi,h,u):
    if pi is None:
        return u
    pi = F(str(pi))
    if not 0<pi<=1:
        raise ValueError("invalid precision floor")
    return min(u,h*(pi.denominator-pi.numerator)//pi.numerator)


def probability(t,g,h,u,v,cap):
    """Least q satisfying the one-sided sufficient F1 test, if feasible."""
    need = t*u-g*h
    if need<=0:
        return F(0)
    radius = 1+isqrt(2*v-1)
    mass = F(need,t+g)+radius
    if (2*t+g)*mass<=t*u and mass+radius<=cap:
        return mass/u
    return None


@dataclass
class Report:
    state: Decision
    w: tuple
    q: F
    cap: int

    def answer(self,seed):
        rng = Random(seed)
        chosen = []
        a = [self.state.observed.get(j,False) for j in range(len(self.w))]
        if self.q:
            for j in range(len(self.w)):
                if j not in self.state.observed and rng.randrange(self.q.denominator)<self.q.numerator:
                    chosen.append(j)
        clip = sum(self.w[j] for j in chosen)>self.cap
        if not clip:
            for j in chosen:
                a[j] = True
        return a,clip


def execute(weights,lengths,tau,width,read,pi):
    w,l,t,g = inputs(weights,lengths,tau)
    seen = {}
    h = tokens = paid = 0
    u,v = sum(w),sum(x*x for x in w)
    precision_cap(pi,0,u)

    class Done(Exception):
        pass

    def observe(js):
        nonlocal h,u,v,tokens,paid
        bits = tuple(read(js))
        if len(bits)!=len(js) or any(z not in (0,1) for z in bits):
            raise ValueError("invalid keys")
        paid += len(js)*max(l[j] for j in js)
        for j,y in zip(js,bits):
            seen[j] = bool(y)
            h += w[j]*int(y)
            u -= w[j]
            v -= w[j]**2
            tokens += l[j]
        cap = precision_cap(pi,h,u)
        q = probability(t,g,h,u,v,cap)
        if q is not None:
            state = Decision(seen,"coin" if q else "whole",t,g,len(w),paid,tokens,h,u,v)
            raise Done(Report(state,w,q,cap))
        return bits

    try:
        decide(w,l,tau,width,observe,mode="whole")
    except Done as stop:
        return stop.args[0]
    raise AssertionError("the deterministic certificate must terminate")
