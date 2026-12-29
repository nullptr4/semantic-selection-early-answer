"""Prepaid completion at a single client deadline. No hidden labels in admission."""
from bisect import bisect_right
from fractions import Fraction as F
from functools import cache
from itertools import accumulate
from random import Random

from certification.commit import decide


def charge(group,l):
    return len(group)*max((l[j] for j in group),default=0)


def pack(ids,l):
    ids = sorted(ids,key=lambda j:(l[j],j))
    return [ids[i:i+16] for i in range(0,len(ids),16)]


def stop(t,g,h,u,v):
    if t*u<=g*h:
        return "whole"
    gap = (2*t+g)*g*h-t*t*u
    if gap>=0 and 20*gap*gap>=37*((2*t+g)*(t+g))**2*v:
        return "coin"
    return None


@cache
def upper(k):
    # One look, two tails, 1/80 per tail. Round up to the next .001.
    low,high = 0,1000
    while high-low>1:
        p = (high+low)//2
        total = term = (1000-p)**256
        for j in range(k):
            term = term*(256-j)*p//((j+1)*(1000-p))
            total += term
        if 80*total<=1000**256:
            high = p
        else:
            low = p
    return high


def prefix_options(w,l,tau,fetch):
    """Replay across cutoffs. Each candidate sees only labels from its own prefix."""
    trace = []
    def read(js):
        bits = tuple(fetch(js))
        trace.append(tuple(zip(js,bits,strict=True)))
        return bits
    base = decide(w,l,tau,16,read)
    seen = {}
    h = paid = tokens = 0
    u,v = sum(w),sum(a*a for a in w)
    cursor = 0
    options = []
    # Never check after the original terminal batch.
    for group in trace:
        if cursor<=9 and len(seen)>=len(w)*cursor//10:
            while cursor<=9 and len(seen)>=len(w)*cursor//10:
                cursor += 1
            ids = [j for j in range(len(w)) if j not in seen]
            batches = pack(ids,l)
            batches.sort(key=lambda js:-F(sum(w[j] for j in js),charge(js,l)))
            need = paid
            left,square = u,v
            reserve = []
            for js in batches:
                reserve.append(js)
                need += charge(js,l)
                for j in js:
                    left -= w[j]
                    square -= w[j]**2
                if stop(base.t,base.g,h,left,square):
                    break
            assert stop(base.t,base.g,h,left,square)
            options.append(dict(paid=paid,tokens=tokens,need=need,h=h,u=u,v=v,
                                t=base.t,g=base.g,seen=seen.copy(),reserve=reserve,ids=ids,
                                ends=list(accumulate(w[j] for j in ids))))
        paid += charge([j for j,b in group],l)
        for j,b in group:
            seen[j] = b
            tokens += l[j]
            h += w[j]*b
            u -= w[j]
            v -= w[j]**2
    assert seen==base.observed and paid==base.padded and tokens==base.tokens
    return base,options


def complete(w,l,entry,budget,seed,fetch):
    seen = entry["seen"].copy()
    paid,tokens,h,u,v,t,g = (entry[k] for k in ("paid","tokens","h","u","v","t","g"))
    assert entry["need"]<=budget and entry["ends"][-1]==u
    rng = Random(seed)
    slots = [entry["ids"][bisect_right(entry["ends"],rng.randrange(u))] for _ in range(256)]
    chosen = set(slots)
    sample = pack(chosen,l)
    retained = [[j for j in js if j not in chosen] for js in entry["reserve"]]
    price = sum(charge(js,l) for js in sample)
    proposed = paid+price+sum(charge(js,l) for js in retained)
    accept = proposed<=budget

    def buy(js):
        nonlocal paid,tokens,h,u,v
        if not js:
            return
        paid += charge(js,l)
        assert paid<=budget
        for j,y in zip(js,fetch(js),strict=True):
            assert j not in seen and y in (0,1)
            seen[j] = y
            tokens += l[j]
            h += w[j]*y
            u -= w[j]
            v -= w[j]**2

    def finish(reason):
        coin = Random("finish-"+str(seed))
        output = [seen[j] if j in seen else int(reason=="include" or
                  (reason=="coin" and coin.randrange(2*t+g)<t)) for j in range(len(w))]
        return output,dict(reason=reason,padded=paid,tokens=tokens,keys=len(seen),
                           sample=accept,proposed=proposed)

    if accept:
        before,initial = h,u
        for js in sample:
            buy(js)
        k = sum(seen[j] for j in slots)
        if t*u<=g*h:
            return finish("whole")
        if t*(upper(k)*initial-1000*(h-before))<=1000*g*h:
            return finish("exclude")
        b = initial-u-(h-before)
        if (t+g)*upper(256-k)*initial<=1000*(g*(before+initial)+t*b):
            return finish("include")
        if stop(t,g,h,u,v):
            return finish(stop(t,g,h,u,v))
    for js in retained if accept else entry["reserve"]:
        buy(js)
        if stop(t,g,h,u,v):
            return finish(stop(t,g,h,u,v))
    raise AssertionError("invalid worst-case completion")

