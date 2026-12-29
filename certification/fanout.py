"""Hard-budget key selection and certificates in fixed-point integer arithmetic.

Q is the scale for exponential bounds. S is the scale for every coin or
inclusion probability. Inputs z and multiplier are exponential bases times Q.
No floating point is used in the verifier or in probability rounding.
"""
from fractions import Fraction
from functools import lru_cache
from operator import index

Q = 1 << 80
S = 1 << 40


def ceildiv(a,b):
    return -(-a//b)


def power(z,k,up=True):
    """Bound Q*(z/Q)^k on the chosen side. All factors are positive."""
    if z <= 0:
        raise ValueError("positive base required")
    div = ceildiv if up else int.__floordiv__
    if k < 0:
        z,k = div(Q*Q,z),-k
    v = Q
    while k:
        if k & 1:
            v = div(v*z,Q)
        k >>= 1
        if k:
            z = div(z*z,Q)
    return v


def parameters(weights,y,tau):
    w = tuple(map(index,weights))
    y,tau = index(y),Fraction(str(tau))
    if any(i<1 for i in w) or y<0 or not 0<tau<1:
        raise ValueError("invalid population")
    t,d = tau.numerator,tau.denominator
    return w,y,t,2*(d-t)


def deterministic(weights,y,tau,split):
    """Optimal deterministic hard budget, including unrestricted partial keys."""
    w,y,t,g = parameters(weights,y,tau)
    def loss(a):
        if not split:
            return t*a
        h = t*a//(2*t+g)
        return min(max(t*j,t*a-(t+g)*j) for j in (h,h+1))
    residual = sorted(map(loss,w))
    allowance = g*y
    for j,v in enumerate(residual):
        if v>allowance:
            return len(w)-j
        allowance -= v
    return 0


@lru_cache(65536)
def key_policy(z,t,g,w):
    # Worst exponential loss for a missed positive is A, for a hit is H.
    A,H = power(z,t*w),power(z,-g*w)
    prob = ceildiv(S*(A-Q),A-H)
    # Balance the two possible true values for keys outside the prefix.
    coin = S*(A-Q)//(2*A-Q-H)
    cost = ceildiv(max((S-coin)*Q+coin*A,(S-coin)*A+coin*H),S)
    assert 0 <= prob <= S and (S-prob)*A+prob*H <= S*Q
    return prob,coin,cost


def plan(weights,y,tau,z,delta=Fraction(1,20),exact_prefix=False):
    """Greedy largest fanouts first. Return a valid whole-key plan or None."""
    delta = Fraction(str(delta))
    w,y,t,g = parameters(weights,y,tau)
    if not 0<delta<1 or index(z)<=Q:
        raise ValueError("invalid risk or exponential base")
    order = sorted(range(len(w)),key=w.__getitem__)
    allowance = power(z,g*y,False)*delta.numerator//delta.denominator
    if allowance<Q:
        return None
    product = Q
    probes,coins = [0]*len(w),[0]*len(w)
    prefix = False
    for j in order:
        prob,coin,cost = key_policy(z,t,g,w[j])
        nxt = ceildiv(product*cost,Q)
        if prefix or nxt>allowance:
            prefix = True
            probes[j] = S if exact_prefix else prob
        else:
            coins[j] = coin
            product = nxt
    return dict(budget=ceildiv(sum(probes),S),probes=probes,coins=coins,
                z=z,risk_bound=float(Fraction(product,power(z,g*y,False))))


def lower_check(weights,y,tau,z,m,budget,gamma=Fraction(1,10),delta=Fraction(1,20)):
    """Check impossibility at a given budget using an independent product prior.

    At each weight choose a dyadic prior probability p. Bound both possible
    reports and the probed moment divided by the per-probe multiplier m/Q.
    Convexity includes split reports. The upper bound is compared strictly.
    """
    w,y,t,g = parameters(weights,y,tau)
    gamma,delta = Fraction(str(gamma)),Fraction(str(delta))
    if not (index(z)>Q and index(m)>=Q and 0<=index(budget)<=len(w)
            and 0<gamma<=1 and 0<delta<1):
        raise ValueError("invalid certificate")
    product = ceildiv(power(z,g*y)*power(m,budget),Q)
    cache = {}
    for size in w:
        if size not in cache:
            A,H = power(z,-t*size),power(z,g*size)
            # A and H bound positive-margin exponential factors for mistakes
            # and correct positive decisions respectively. p balances active lines.
            p = min(S*(Q-A)//(H+Q-2*A), S*Q*(m-Q)//(Q*(H-Q)+m*(Q-A)))
            neg = (S-p)*Q+p*A
            pos = (S-p)*A+p*H
            probe = ceildiv(((S-p)*Q+p*H)*Q,m)
            cache[size] = ceildiv(max(neg,pos,probe),S)
        product = ceildiv(product*cache[size],Q)
    bound = Fraction(product,Q)/(1-delta)
    return bound < gamma, bound


def pivot_step(a,b):
    """Move to an endpoint at fixed sum. The first marginal is preserved."""
    if not 0<a<S or not 0<b<S:
        raise ValueError("both coordinates must be fractional")
    lo,hi = max(0,a+b-S),min(S,a+b)
    return lo,hi,a-lo,hi-lo


def sample(probs,rng):
    """Randomized pairwise rounding. One dummy key enforces an integral total."""
    x = list(probs)+[(-sum(probs))%S]
    if any(not 0<=index(a)<=S for a in x):
        raise ValueError("invalid inclusion")
    ids = [i for i,a in enumerate(x) if 0<a<S]
    while len(ids)>=2:
        i,j = ids.pop(),ids.pop()
        low,high,num,den = pivot_step(x[i],x[j])
        v = high if rng.randrange(den)<num else low
        x[i],x[j] = v,x[i]+x[j]-v
        for k in i,j:
            if 0<x[k]<S:
                ids.append(k)
    assert not ids
    return [bool(a) for a in x[:-1]]

