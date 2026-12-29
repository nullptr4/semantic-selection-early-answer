"""One fixed audit of the singleton tail for a rational F1 target at risk .05."""
from math import comb
from fractions import Fraction
from random import Random


def factors(tau):
    tau = Fraction(tau)
    if not 0<tau<1:
        raise ValueError("invalid F1 target")
    return tau.numerator,2*(tau.denominator-tau.numerator)


def allow(n,draw,x,known,tau="9/10"):
    t,g = factors(tau)
    # For a proposed positive tail after repair, failure is equivalent to
    # (t+g)*(K-x)>g*(known+n-x), where K counts all negative singleton keys.
    first = x+g*(known+n-x)//(t+g)+1
    if first>n:
        return True
    num = sum(comb(first,j)*comb(n-first,draw-j) for j in range(x+1))
    return 40*num<=comb(n,draw)


def schedule(w,seed,draw=80,tau="9/10"):
    t,g = factors(tau)
    heavy = sorted((i for i,v in enumerate(w) if v>1),key=lambda j:-w[j])
    tail = [i for i,v in enumerate(w) if v==1]
    if not 0<=draw<=len(tail):
        raise ValueError("invalid singleton sample")
    rng = Random(seed)
    picks = [tail.pop(rng.randrange((t+g)*size)//(t+g))
             for size in range(len(tail),len(tail)-draw,-1)]
    dropped = set(rng.sample(tail,g*len(tail)//(40*(t+g))))
    return heavy+picks+[i for i in tail if i not in dropped]


def one_shot(w,oracle,seed,draw=80,tau="9/10"):
    t,g = factors(tau)
    seq = schedule(w,seed,draw,tau)
    n = w.count(1)
    boundary = len(w)-n+draw
    answer = [False]*len(w)
    known = seen = errors = 0
    left = sum(w)
    for step,j in enumerate(seq,1):
        y = answer[j] = bool(oracle(j))
        left -= w[j]
        seen += w[j]*y
        if w[j]>1:
            known += w[j]*y
        else:
            errors += int(not y)
        if t*left<=g*seen:
            return answer,step,"certain",len(seq)
        if draw and step==boundary and allow(n,draw,errors,known,tau):
            sampled = set(seq[:step])
            return [v if i in sampled else True for i,v in enumerate(answer)],step,"audit",len(seq)
    return answer,len(seq),"finish",len(seq)
