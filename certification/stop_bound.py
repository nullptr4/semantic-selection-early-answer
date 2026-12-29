"""Exact dual prices for deterministic acquisition. See coordination/stop_bounds.md."""
from fractions import Fraction as F
from math import isqrt
from .priced import inputs
from .commit import split_loss

GRID = 1 << 48


def _pivot(costs, gain, need):
    for j in sorted(range(len(costs)),key=lambda i:F(costs[i],gain[i])):
        need -= gain[j]
        if need<=0:
            return F(costs[j],gain[j])
    raise AssertionError("census cannot be infeasible")


def _dual(lam,costs,gain,need):
    return lam*need-sum(max(0,lam*v-c) for c,v in zip(costs,gain,strict=True))


def certificate(weights,lengths,tau,seen):
    """Only observed labels can enter the audit, even for competing plans.

    Budget and all returned values are measured in tokens. Scaling loss
    coefficients by (2t+g) times the denominator of tau keeps them integral.
    """
    w,c,t,g = inputs(weights,lengths,tau)
    scale = 2*t+g
    if 3*t<scale:
        raise ValueError("this lower bound requires tau >= 2/3")
    if any(type(j) is not int or not 0<=j<len(w) or v not in (0,1)
           for j,v in seen.items()):
        raise ValueError("invalid observation")
    extra = [scale*g*a*int(seen.get(i,1)) for i,a in enumerate(w)]
    def bound(loss):
        gain = [a+b for a,b in zip(loss,extra)]
        lam = _pivot(c,gain,sum(loss))
        return _dual(lam,c,gain,sum(loss))
    whole = bound([scale*t*a for a in w])
    split = bound([scale*split_loss(t,g,a) for a in w])
    base = [t*t*a for a in w]
    gain = [a+b for a,b in zip(base,extra)]
    lam = _pivot(c,gain,sum(base))
    relaxed = _dual(lam,c,gain,sum(base))
    # In these units beta^2=9*t^3*(scale-t)/64. Choose a direction
    # supported on keys with nonnegative slack, including pivot ties.
    active = [i for i,v in enumerate(gain) if lam*v<=c[i]]
    v2 = sum(w[i]**2 for i in active)
    beta2 = 9*t**3*(scale-t)
    k = isqrt((GRID*GRID*beta2)//(64*v2)) if v2 else 0
    assert 64*k*k*v2<=GRID*GRID*beta2
    step = F(k,GRID)
    adjusted = gain.copy()
    for j in active:
        adjusted[j] += step*w[j]**2
    need = sum(base)+step*v2
    pivot = _pivot(c,adjusted,need)
    lower = _dual(pivot,c,adjusted,need)
    assert lower>=_dual(lam,c,adjusted,need)>=relaxed
    return dict(whole=whole,split=split,relaxed=relaxed,random=lower,
                lam=lam,step=step,pivot=pivot)

