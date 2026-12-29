"""Uniform-in-tilt exclusion within the whole-key product moment certificate.

Interval endpoints are scaled by Q. A right endpoint of None means infinity.
For normalized log moments the relevant scale is 1/log(z), with z greater
than one, and tau=t/d. Lower endpoint z=1 uses its one-sided limit.
"""
from collections import Counter
from fractions import Fraction
from math import ceil
from functools import lru_cache
from .fanout import Q,S,power,ceildiv,key_policy,parameters
from .local_moment import item_floor,_log_ticks

LOG20 = _log_ticks(20,1,False)


@lru_cache(256)
def log_up(z):
    return _log_ticks(z,Q,True)


@lru_cache(65536)
def factor_floor(z,t,g,w):
    if z==Q:
        return Q*t//(t+g),Q*t*t*w//(2*t+g)
    x,L = item_floor(z,t,g,w)
    return x,Q*L//log_up(z)


def interval_bound(counts,y,t,g,left,right):
    """Return a rigorous lower bound on the needed mean budget on [left,right]."""
    if left<Q or (right is not None and right<=left):
        raise ValueError("bad interval")
    # Allow the largest possible normalized loss across this interval.
    allowance = g*y*Q - (0 if right is None else Q*LOG20//log_up(right))
    if allowance<0:
        return Fraction(1+sum(counts.values()))
    pairs = []
    for w,n in counts.items():
        cap,loss = factor_floor(left,t,g,w)
        if loss and cap:
            pairs.append((cap*n,loss*n))
    # Start with all caps paid. Fractionally remove purchases with the
    # largest saving per allowed loss first. No floating-point sorting.
    pairs.sort(key=lambda r:Fraction(*r),reverse=True)
    cost = sum(c for c,l in pairs)
    for c,l in pairs:
        if allowance<l:
            return Fraction(cost*l-allowance*c,l*Q)
        allowance -= l
        cost -= c
    return Fraction(0)


def prove(weights,y,tau,budget):
    """Prove no hard budget below 'budget' works anywhere in this certificate class."""
    w,y,t,g = parameters(weights,y,tau)
    counts = Counter(w)
    if budget==0:
        return dict(intervals=0,minimum='0')
    # Partition the positive half-line, first using coarse doubling, then
    # bisect only those intervals whose relaxed problem is inconclusive.
    min_lower = Fraction(len(w)+1)
    passed = 0
    def split(left,right,depth):
        nonlocal passed,min_lower
        v = interval_bound(counts,y,t,g,left,right)
        if v>budget-1:
            min_lower = min(v,min_lower)
            passed += 1
            return
        if depth>55 or (right is not None and right-left<=1):
            raise ArithmeticError(f"unresolved interval {left},{right}, lower={float(v)}")
        mid = (left+right)//2 if right is not None else Q+max(Q//(g*y+1),2*(left-Q))
        split(left,mid,depth+1)
        split(mid,right,depth+1)
    split(Q,None,0)
    assert ceil(min_lower)==budget
    return dict(intervals=passed,minimum=str(min_lower))


def boundary_plan(weights,y,tau,z,budget):
    """Try filling a single partial cap and report both rounded moment bounds."""
    w,y,t,g = parameters(weights,y,tau)
    remaining = budget*S
    product = Q
    boundary = None
    selections = []
    for j in sorted(range(len(w)),key=lambda k:-w[k]):
        cap,q,cost = key_policy(z,t,g,w[j])
        x = min(remaining,cap)
        remaining -= x
        if x==cap:
            q,cost = 0,Q
        elif x:
            U,V = power(z,t*w[j]),power(z,-g*w[j])
            # Conditional on a miss, randomize to equalize the two moments.
            numerator = (U-Q)*S-(U-V)*x
            denom = (S-x)*(2*U-Q-V)
            q = max(0,min(S,numerator*S//denom))
            neg = x*S*Q + (S-x)*((S-q)*Q+q*U)
            pos = x*S*V + (S-x)*((S-q)*U+q*V)
            cost = ceildiv(max(neg,pos),S*S)
            boundary = (w[j],x,q)
        selections.append((j,x,q))
        product = ceildiv(product*cost,Q)
    risk = Fraction(product,power(z,g*y,False))
    if not (remaining==0 and risk<=Fraction(1,20)):
        raise ValueError(f"infeasible plan {float(risk)}")
    return selections,boundary,risk

