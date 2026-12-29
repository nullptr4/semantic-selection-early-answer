"""Verifiable bounds on the probe budget for a uniformly available early answer.

All probabilities use exact integers. A probe reveals a single arbitrary bit.
There is no distributional assumption on the table in either contract.
"""
from fractions import Fraction
from math import comb
from operator import index

from .selection_frontier import weights


def _counts(n, y, b, target):
    n, y, b = map(index, (n,y,b))
    tau = Fraction(str(target))
    if not 0 <= b <= n or y < 0 or not 0 < tau < 1:
        raise ValueError("require 0 <= b <= n, nonnegative y and 0 < target < 1")
    return n,y,b,tau


def rates(known_ratio, target):
    """Limits for y/n -> known_ratio > 0, fixed risk and fixed positive coverage."""
    alpha,tau = map(lambda x: Fraction(str(x)), (known_ratio,target))
    if not alpha > 0 or not 0 < tau < 1:
        raise ValueError("require a positive limiting ratio and interior target")
    excess = max(Fraction(0),tau**2-4*(1-tau)*alpha)
    return excess/(2-tau)**2, excess/(tau*(2-tau))


def guess_rate(sample_fraction, target):
    """Probability of including each unseen row under the full-coverage construction."""
    beta,tau = map(lambda x: Fraction(str(x)), (sample_fraction,target))
    if not 0 <= beta <= 1 or not 0 < tau < 1:
        raise ValueError("invalid sample fraction or target")
    if beta == 1:
        return Fraction(0)
    return max(Fraction(0),tau/2-(1-tau)*beta/(1-beta))


def risk_profile(n, y, b, target, p):
    """Posterior risk minima at i=0,...,b, returned as numerators and denominator.

    Bucket each pair (FP,FN) by the first number of sampled positives at which
    it meets the target. Cost O((n-b)^3 + b(n-b+1)), memory O(n).
    """
    n,y,b,tau = _counts(n,y,b,target)
    p = Fraction(str(p))
    if not 0 < p < 1:
        raise ValueError("prior must have full support")
    u = n-b
    t,d = tau.numerator,tau.denominator
    a,c = p.numerator,p.denominator-p.numerator
    den = (a+c)**u
    best = [den]*(b+1)
    for h in range(u+1):
        first = [0]*(b+2)
        neg = list(weights(u-h,a,c))
        for fp,w in enumerate(weights(h,c,a)):
            shift = (2*d-t)*fp + 2*(d-t)-1
            for fn,v in enumerate(neg):
                i = (shift+t*fn)//(2*(d-t))-h-y
                first[min(b+1,max(0,i))] += w*v
        failing = den
        for i in range(b+1):
            failing -= first[i]
            best[i] = min(best[i],failing)
        assert failing == first[b+1]
    return best,den


def uniform_cap(n, y, b, target, p, delta, cutoff):
    """Universal upper bound on min_x P_x(E), also valid for the prior mean.

    For any c>delta, (c-delta)*P(E) <= E[(c-r_I)_+].
    The split index specifies c=r_cutoff. Choosing it requires no data.
    """
    p,delta = Fraction(str(p)),Fraction(str(delta))
    if not 0 < delta < 1 or not 0 <= index(cutoff) <= b:
        raise ValueError("invalid risk or cutoff")
    nums,den = risk_profile(n,y,b,target,p)
    c = Fraction(nums[cutoff],den)
    if c <= delta:
        raise ValueError("chosen cutoff has no positive excess risk")
    excess = sum(w*max(0,nums[cutoff]-r) for w,r in
                 zip(weights(b,p.numerator,p.denominator-p.numerator),nums,strict=True))
    return c,min(Fraction(1),Fraction(excess,den*p.denominator**b)/(c-delta))


def negative_risks(n, y, b, target):
    """Risk by K true positives when sampling b rows and rejecting all others."""
    n,y,b,tau = _counts(n,y,b,target)
    t,d = tau.numerator,tau.denominator
    u = n-b
    # Two lookups per support point. Denominator counts placements of K ones.
    left = [comb(u,m) for m in range(u+1)]
    right = [comb(b,i) for i in range(b+1)]
    risks = []
    for k in range(n+1):
        last = 2*(d-t)*(y+k)//(2*d-t)
        bad = sum(left[m]*right[k-m] for m in range(max(last+1,k-b),min(k,u)+1))
        risks.append(Fraction(bad,comb(n,k)))
    return risks

