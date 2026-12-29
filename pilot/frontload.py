"""One statistical look funded by the original stop's risk and price margins."""
from bisect import bisect_right
from fractions import Fraction as F
from functools import cache
from itertools import accumulate
from math import comb
from random import Random

from certification.commit import decide
from certification.priced import inputs
from .reserve import charge, pack

DRAWS = 256
SEEDS = range(121200,121264)
ARMS = ("zero","five","open","census")


@cache
def max_negatives(tau,den):
    p = 2*(1-tau)/(2-tau)
    a,b = p.numerator,p.denominator
    total = 0
    for j in range(DRAWS+1):
        total += comb(DRAWS,j)*a**j*(b-a)**(DRAWS-j)
        if den*total > b**DRAWS:
            return j-1
    raise AssertionError("invalid risk")


def report(base,w,tau,seed):
    if base.kind=="whole":
        return [int(base.observed.get(j,0)) for j in range(len(w))]
    assert base.kind=="coin" and base.v
    gap = 2*(1-tau)*base.h-tau*tau*base.u/2
    maximum = max(w[j] for j in range(len(w)) if j not in base.observed)
    lam = min(gap/(tau*(2-tau)*base.v),F(2,maximum))
    assert 2*lam**2*tau**2*base.v>=3
    q,slope = tau/2,(1-tau)*lam
    den = q.denominator*slope.denominator
    intercept,step = int(q*den),int(slope*den)
    assert intercept+step*maximum<=den
    rng = Random("report-"+str(seed))
    return [int(base.observed[j]) if j in base.observed else
            int(rng.randrange(den)<intercept+step*a) for j,a in enumerate(w)]


class Plan:
    def __init__(self,w,l,tau):
        if not F(9,10)<=tau<=F(19,20):
            raise ValueError("unsupported F1 threshold")
        self.w,self.l,_,_ = inputs(w,l,tau)
        self.tau = tau
        self.mass = list(accumulate(self.w))
        self.prefix = []
        def optimistic(js):
            self.prefix.append(tuple(js))
            return [1]*len(js)
        self.minimum = decide(self.w,self.l,tau,16,optimistic).padded

    def proposal(self,seed):
        rng = Random(seed)
        ids = [bisect_right(self.mass,rng.randrange(self.mass[-1])) for _ in range(DRAWS)]
        sample = set(ids)
        groups = pack(sample,self.l)
        bill = sum(charge(g,self.l) for g in groups)
        replay = sum(charge([j for j in g if j not in sample],self.l) for g in self.prefix)
        return ids,groups,bill,replay

    def run(self,mode,seed,evaluate,*,replay_shadow=None):
        if mode not in ARMS:
            raise ValueError("unknown arm")
        ids,groups,a,r = self.proposal(seed)
        admitted = mode in ("open","census") or 100*(a+r)<=(105 if mode=="five" else 100)*self.minimum
        paid = tokens = 0
        seen = {}
        def fetch(js):
            nonlocal paid,tokens
            new = [j for j in js if j not in seen]
            if new:
                paid += charge(new,self.l)
                tokens += sum(self.l[j] for j in new)
                for j,bit in zip(new,evaluate(new),strict=True):
                    if bit not in (0,1):
                        raise ValueError("invalid label")
                    seen[j] = int(bit)
            return [seen[j] for j in js]

        def finish(ans,reason):
            return ans,dict(seed=seed,admit=admitted,reason=reason,first=a,reserve=r,
                            negatives=k,padded=paid,tokens=tokens,keys=len(seen))

        k = None
        if admitted:
            for g in groups:
                fetch(g)
            k = sum(1-seen[j] for j in ids)
            if k<=max_negatives(self.tau,20 if mode=="census" else 80):
                return finish([seen.get(j,1) for j in range(len(self.w))],"include")
        if mode=="census":
            for g in pack(set(range(len(self.w)))-seen.keys(),self.l):
                fetch(g)
            return finish([seen[j] for j in range(len(self.w))],"exact")
        if replay_shadow is None:
            base = decide(self.w,self.l,self.tau,16,fetch)
        else:
            base = replay_shadow(fetch)
        if mode in ("zero","five"):
            assert 100*paid<=(105 if mode=="five" else 100)*base.padded
        ans = report(base,self.w,self.tau,seed)
        for j,b in seen.items():
            ans[j] = b
        return finish(ans,base.kind)
