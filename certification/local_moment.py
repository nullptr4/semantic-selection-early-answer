"""Whole-key moment lower bound and stronger split-key reporting policies."""
from collections import Counter
from decimal import Decimal, localcontext, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from functools import lru_cache

from .fanout import Q,S,ceildiv,key_policy,parameters,power


@lru_cache(32768)
def suffix(z,t,g,w,mode):
    """Return lower/upper report sizes, upper-size probability ticks, loss bound."""
    _,q,whole = key_policy(z,t,g,w)
    if mode == "whole":
        return 0,w,q,whole
    h = t*w//(2*t+g)
    a,b,c,d = (power(z,k) for k in (t*h,t*w-(t+g)*h,t*(h+1),t*w-(t+g)*(h+1)))
    if mode == "hybrid":
        det,j = min((max(a,b),h),(max(c,d),h+1))
        return (j,j,0,det) if det<=whole else (0,w,q,whole)
    if mode != "adjacent":
        raise ValueError("unsupported suffix")
    # Use outward-rounded factors for each value of the hidden key.
    # Evaluate the two ticks on either side of the equal-cost intersection.
    if a>=b:
        return h,h,0,a
    if c<=d:
        return h+1,h+1,0,d
    e = (b-a)*S//(b-a+c-d)
    cost,coin = min((ceildiv(max((S-v)*a+v*c,(S-v)*b+v*d),S),v) for v in (e,e+1))
    return h,h+1,coin,cost


def verify_plan(weights,y,tau,z,prefix_count,mode,exact=False):
    """Certify a largest-first prefix with the stated suffix. Risk is 1/20."""
    w,y,t,g = parameters(weights,y,tau)
    if z<=Q or not 0<=prefix_count<=len(w):
        raise ValueError("invalid certificate")
    prefix = sorted(range(len(w)),key=lambda j:(-w[j],j))
    probes = [0]*len(w)
    reports = [(0,0,0)]*len(w)
    total = Q
    deterministic_keys = 0
    for j in prefix[:prefix_count]:
        probes[j] = S if exact else key_policy(z,t,g,w[j])[0]
    for j in prefix[prefix_count:]:
        lo,hi,q,cost = suffix(z,t,g,w[j],mode)
        deterministic_keys += int(lo==hi or q in (0,S))
        reports[j] = (lo,hi,q)
        total = ceildiv(total*cost,Q)
    base = power(z,g*y,False)
    if total*20 > base:
        raise ValueError("insufficient prefix")
    return dict(budget=ceildiv(sum(probes),S),probes=probes,reports=reports,
                deterministic_keys=deterministic_keys,probability_bound=float(Fraction(total,base)))


def _log_ticks(num,den,upper):
    """Bound Q log(num/den). Decimal ln rounds to nearest, so widen one ulp."""
    with localcontext() as ctx:
        ctx.prec = 55
        ctx.rounding = ROUND_CEILING if upper else ROUND_FLOOR
        arg = Decimal(num)/Decimal(den)
        r = arg.ln()
        r = r.next_plus() if upper else r.next_minus()
        return int((r*Q).to_integral_value(rounding=ctx.rounding))


def item_floor(z,t,g,w):
    """Lower bounds on cap and zero-probe log loss in units of 1/Q."""
    U,V = power(z,t*w,False),power(z,-g*w,False)
    # Both quantities increase in U and V. Bound log(1+(U-1)^2/(2U-1-V)).
    cap = Q*(U-Q)//(U-V)
    extra = (U-Q)**2//(2*U-Q-V)
    return cap,max(0,_log_ticks(Q+extra,Q,False))


def local_dual(weights,y,tau,z,pivot):
    """A certified fixed-tilt lower bound within the whole-key product certificate.

    Use alpha=cap/log loss at a pivot as a dual multiplier. For any alpha>=0
    sum min(cap_j,alpha*loss_j) - alpha*allowance lower-bounds E[probes].
    """
    w,y,t,g = parameters(weights,y,tau)
    if z<=Q or pivot not in w:
        raise ValueError("invalid pivot")
    a,b = item_floor(z,t,g,pivot)
    if b==0:
        return Fraction(0)
    allowance = g*y*_log_ticks(z,Q,True)-_log_ticks(20,1,False)
    total = -a*allowance
    for size,count in Counter(w).items():
        cap,loss = item_floor(z,t,g,size)
        total += count*min(b*cap,a*loss)
    return max(Fraction(0),Fraction(total,b*Q))

