"""Finite certificates for equal-weight residual keys. No dataset assumptions."""
from fractions import Fraction as F
from functools import lru_cache
from math import ceil,comb


@lru_cache(512)
def mass(n,b,k):
    """Positive keys observed out of k after b distinct probes."""
    return {i:F(comb(b,i)*comb(n-b,k-i),comb(n,k))
            for i in range(max(0,k+b-n),min(k,b)+1)}


def last_critical(tau):
    return ceil((2-tau)/(2*(1-tau)))-1


def sparse_rows(n,b,tau):
    """Action rows (observed i, guessed u, exposure vector, failure vector)."""
    top = min(n,last_critical(tau))
    for i in range(min(top,b)+1):
        for u in range(min(n-b,top-i+1)+1):
            e,l = [],[]
            for k in range(top+1):
                prob = mass(n,b,k).get(i,F(0))
                e.append(prob)
                # For these k every missing positive must be included. If so,
                # the answer may contain at most floor(2(1-tau)*k/tau) extras.
                ok = F(0)
                if prob and k-i<=u and tau*(k+i+u)<=2*k:
                    ok = F(comb(u,k-i),comb(n-b,k-i))
                l.append(prob*(1-ok))
            yield i,u,e,l


def dual(n,b,tau,delta,a,h):
    """Upper bound the maximal achievable coverage at cap b, even with guesses."""
    top = min(n,last_critical(tau))
    assert len(a)==len(h)==top+1 and min(a+h)>=0 and sum(a)>0
    best = [F(0)]*(min(b,top)+1)
    for i,u,e,l in sparse_rows(n,b,tau):
        best[i] = max(best[i],sum(x*r+y*(delta*r-s) for x,y,r,s in zip(a,h,e,l)))
    return sum(best)/sum(a)


def feasible(n,b,tau,delta,gamma):
    """Construct an increasing release schedule with no unverified positives."""
    top = min(n,last_critical(tau))
    eta = 2*(1-tau)/(2-tau)
    rates = [gamma]
    for k in range(1,top+1):
        p = mass(n,b,k)
        if k not in p:
            return None
        bad = sum(v*rates[i] for i,v in p.items() if i<k)
        rate = max(rates[-1],(1-delta)*bad/(delta*p[k]))
        if rate>1:
            return None
        rates.append(rate)
    # Above the critical layers, this increasing schedule cannot increase
    # conditional failure. Bound the ordinary hypergeometric tail exactly.
    peak = F(0)
    # No failure if eta*k >= n-b. For each fixed missed count threshold,
    # the tail increases with k, so evaluate only the largest k per block.
    for j in range(2,n-b+1):
        k = min(n,ceil(j/eta)-1)
        if k<=top or k*eta<j-1:
            continue
        tail = sum((v for i,v in mass(n,b,k).items() if k-i>=j),F(0))
        peak = max(peak,tail)
        if peak>delta:
            return None
    return rates,peak
