"""Finite heterogeneous-cost bounds with rational allocations and outward radii."""
from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import isqrt, ceil
from operator import index


def radius(squares, risk):
    """Upper bound sqrt(sum_i a_i^2 log(1/risk)/2)."""
    if not 0 < risk < 1 or squares < 0:
        raise ValueError("invalid tail")
    if not squares:
        return F(0)
    with localcontext() as ctx:
        ctx.prec = 50
        r = Decimal(risk.denominator)/Decimal(risk.numerator)
        # Decimal.ln is correctly rounded. Move up after division and log.
        log_upper = F(r.next_plus().ln().next_plus())
    scale = 1 << 48
    a = squares*log_upper*scale**2/2
    return F(isqrt(a.numerator//a.denominator)+1,scale)


def allocation(weights, costs, target):
    """Least fractional cost, preferring cheaper keys at equal cost per row."""
    if not 0 <= target <= sum(weights):
        raise ValueError("target outside population")
    fractions = [F(0)]*len(weights)
    left = F(target)
    cost = F(0)
    order = sorted(range(len(weights)), key=lambda i: (costs[i]/F(weights[i]), costs[i]))
    for j in order:
        if not left:
            break
        fractions[j] = min(F(1),left/weights[j])
        left -= fractions[j]*weights[j]
        cost += fractions[j]*costs[j]
    return cost,tuple(fractions)


def window(weights,costs,known,tau,delta="1/20",gamma="1/10"):
    w = tuple(map(index,weights))
    c = tuple(F(str(x)) for x in costs)
    y = index(known)
    t,d,g = (F(str(value)) for value in (tau,delta,gamma))
    if not w or len(c)!=len(w) or min(w)<=0 or min(c)<=0 or y<0:
        raise ValueError("invalid join")
    if not (0<t<1 and 0<d<1 and 0<g<=1):
        raise ValueError("invalid contract")
    W,C = sum(w),sum(c)
    rho = t/(2-t)
    S = W-4*(1-t)*y/t**2
    norm = sum(v*v for v in w)
    def slack(u):
        return 2*(2-t)*radius(norm,u)/t**2
    lo = max(F(0),S-slack(g*(1-d)))
    hi = max(F(0),S+slack(d))
    lower = rho*allocation(w,c,lo)[0]
    center = rho*allocation(w,c,max(F(0),S))[0]
    upper = C
    probes = (F(1),)*len(w)
    coins = (F(0),)*len(w)
    if hi<=W:
        value,z = allocation(w,c,hi)
        prices = {v for v,a in zip(c,z) if a}
        cap = rho*value+max(prices,default=F(0))
        if len(prices)==1:
            unit = next(iter(prices))
            cap = ceil(rho*value/unit)*unit
        if cap<C:
            upper = cap
            probes = tuple(rho*a for a in z)
            coins = tuple((t-(2-t)*x)/(2*(1-x)) for x in probes)
    return dict(lower=lower,center=center,upper=upper,census=C,probes=probes,coins=coins)


def endpoints(a,b,u,v):
    """Both endpoints of the line ux+vy=ua+vb in the unit square."""
    if not (0<a<1 and 0<b<1 and min(u,v)>0):
        raise ValueError("need fractional coordinates and positive prices")
    total = u*a+v*b
    lo = max(F(0),(total-v)/u)
    hi = min(F(1),total/u)
    return (lo,(total-u*lo)/v),(hi,(total-u*hi)/v),(a-lo)/(hi-lo)


def round_probes(probabilities,costs,rng):
    """Pivots preserve expected marginals until the last fractional key is activated."""
    x = [F(str(p)) for p in probabilities]
    c = [F(str(v)) for v in costs]
    if len(x)!=len(c) or any(not 0<=p<=1 for p in x) or any(v<=0 for v in c):
        raise ValueError("invalid probes or prices")
    ids = [i for i,p in enumerate(x) if 0<p<1]
    while len(ids)>1:
        i,j = ids.pop(),ids.pop()
        lo,hi,p = endpoints(x[i],x[j],c[i],c[j])
        x[i],x[j] = hi if rng.randrange(p.denominator)<p.numerator else lo
        ids.extend(k for k in (i,j) if 0<x[k]<1)
    return tuple(bool(v) for v in x)
