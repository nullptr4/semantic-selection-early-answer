"""Anytime whole-key F1 checks, followed by one fixed-size uniform finish."""
from math import prod
from random import Random

from .fanout import parameters

BETS = (0,2,4,6,7)  # fractions in eighths of the null error probability


def certifies(history, threshold, risk_inverse=40):
    """Test the smallest unsafe initial weighted error total, by integers.

    Each entry is the remaining ticket sum BEFORE a random draw, total
    error tickets discovered before it (including forced keys), and the
    sampled error indicator. Impossible histories cannot disprove safety.
    """
    correct = []
    errors = 0
    for total,seen,bad in history:
        v = threshold-seen
        if v<0:
            raise ValueError("threshold below an earlier observation")
        if v>total or (v==total and not bad):
            return True
        if bad:
            errors += 1
        else:
            correct.append((total-v,v))
    den = (8**len(history))*prod(a for a,b in correct)
    num = sum(f**errors * prod(8*a+(8-f)*b for a,b in correct) for f in BETS)
    return num >= risk_inverse*len(BETS)*den


class Tickets:
    """Binary sum tree for exact weighted draws without replacement."""
    def __init__(self,counts):
        self.base = 1 << (len(counts)-1).bit_length()
        self.nodes = [0]*(2*self.base)
        self.nodes[self.base:self.base+len(counts)] = counts
        for j in range(self.base-1,0,-1):
            self.nodes[j] = self.nodes[2*j]+self.nodes[2*j+1]

    def pick(self,u):
        if not 0<=u<self.nodes[1]:
            raise ValueError("invalid ticket")
        j = 1
        while j<self.base:
            j *= 2
            if u>=self.nodes[j]:
                u -= self.nodes[j]
                j += 1
        return j-self.base

    def remove(self,i):
        j = self.base+i
        w = self.nodes[j]
        if not w:
            raise ValueError("key already removed")
        while j:
            self.nodes[j] -= w
            j //= 2


def execute(weights,proxy,oracle,tau,mode,seed):
    """Use oracle(j) once per inspected key. Return answer, probes, reason, cap."""
    w,_,t,g = parameters(weights,0,tau)
    n = len(w)
    continuation = mode in ("audit_stop","mixed_stop","uniform_stop")
    mode = mode.removesuffix("_stop") if continuation else mode
    ordered = mode in ("ordered","predicted")
    if n!=len(proxy) or mode not in ("ordered","predicted","audit","mixed","uniform"):
        raise ValueError("bad plan")
    rng = Random(seed)
    limit = n if ordered else (0 if mode=="uniform" else n//2)
    omit = g*(n-limit)//((t+g)*(20 if mode=="uniform" else 40))
    cap = n-omit
    ans = list(map(bool,proxy))
    cost = [(t+g if q else t)*v for q,v in zip(ans,w)]
    chosen = set()
    tree = Tickets(cost)
    order = iter(sorted(range(n),key=lambda i:-(cost[i] if mode=="predicted" else w[i])))
    history = []
    remaining = sum(w)
    reported = sum(v*q for v,q in zip(w,ans))
    seen = known = 0
    look = min(8,limit)
    for step in range(1,limit+1):
        forced = ordered or (mode=="mixed" and step%2==1)
        j = (next(i for i in order if i not in chosen) if forced
             else tree.pick(rng.randrange(tree.nodes[1])))
        truth = bool(oracle(j))
        bad = truth!=ans[j]
        if not forced:
            history.append((tree.nodes[1],seen,bad))
        tree.remove(j)
        chosen.add(j)
        remaining -= w[j]
        known += w[j]*truth
        seen += cost[j]*bad
        reported += w[j]*(truth-ans[j])
        ans[j] = truth
        if t*remaining<=g*known:
            return ans,step,"certain",cap
        if not ordered and step==look:
            if certifies(history,seen+g*reported+1):
                return ans,step,"audit",cap
            look = min(limit,(5*look+3)//4)
    unseen = [j for j in range(n) if j not in chosen]
    dropped = set(rng.sample(unseen,omit))
    for j in unseen:
        ans[j] = False
    if continuation:
        unseen.sort(key=lambda j:-w[j])
    for j in unseen:
        if j in dropped:
            continue
        ans[j] = bool(oracle(j))
        chosen.add(j)
        remaining -= w[j]
        known += w[j]*ans[j]
        if continuation and len(chosen)<cap and t*remaining<=g*known:
            return ans,len(chosen),"certain",cap
    return ans,cap,"finish",cap
