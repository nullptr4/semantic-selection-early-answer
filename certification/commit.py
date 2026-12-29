"""Stop on a deterministic transcript before drawing any report coins."""
from dataclasses import dataclass
from fractions import Fraction as F
from random import Random

from .packing import batches
from .priced import inputs


def split_loss(t,g,w):
    a = t*w//(2*t+g)
    return min(max(t*k,t*w-(t+g)*k) for k in (a,a+1))


def eligible(t,g,h,u,v):
    """The Hoeffding radius uses log(20) < 3. Compare before squaring."""
    gap = (2*t+g)*g*h-t*t*u
    return gap>=0 and 2*gap*gap>=3*((2*t+g)*(t+g))**2*v


@dataclass
class Decision:
    observed: dict
    kind: str
    t: int
    g: int
    n: int
    padded: int
    tokens: int
    h: int
    u: int
    v: int

    def answer(self, seed):
        if self.kind=="split":
            raise ValueError("the split comparator reports rows, not whole keys")
        rng = Random(seed)
        return [self.observed[j] if j in self.observed else
                self.kind=="coin" and rng.randrange(2*self.t+self.g)<self.t
                for j in range(self.n)]


def decide(weights, lengths, tau, width, evaluate, *, mode="coin"):
    """Execute exactly the baseline block boundaries, changing only batch order."""
    if mode not in ("coin","whole","split") or type(width) is not int or width<1:
        raise ValueError("invalid rule")
    w,l,t,g = inputs(weights,lengths,tau)
    n = len(w)
    ids = sorted(range(n),key=lambda j:(F(l[j],w[j]),-w[j]))
    seen = {}
    u,v = sum(w),sum(x*x for x in w)
    remainder = sum(split_loss(t,g,x) for x in w) if mode=="split" else 0
    h = start = padded = tokens = 0
    while start<n:
        end = start
        gap = t*u-g*h
        while gap>0:
            gap -= (t+g)*w[ids[end]]
            end += 1
        end = min(n,((end+width-1)//width)*width)
        group = list(batches(ids[start:end],l,width,True))
        group.sort(key=lambda js:-sum(w[j] for j in js))
        for js in group:
            bits = tuple(evaluate(js))
            if len(bits)!=len(js) or any(b not in (0,1) for b in bits):
                raise ValueError("invalid key labels")
            padded += len(js)*max(l[j] for j in js)
            for j,b in zip(js,bits):
                seen[j] = bool(b)
                tokens += l[j]
                h += int(b)*w[j]
                u -= w[j]
                v -= w[j]**2
                if mode=="split":
                    remainder -= split_loss(t,g,w[j])
            if t*u<=g*h:
                reason = "whole"
            elif mode=="split" and remainder<=g*h:
                reason = "split"
            elif mode=="coin" and eligible(t,g,h,u,v):
                reason = "coin"
            else:
                continue
            return Decision(seen,reason,t,g,n,padded,tokens,h,u,v)
        start = end
    raise AssertionError("census must certify")
