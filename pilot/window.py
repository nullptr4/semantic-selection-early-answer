"""Anytime probing followed by repairs under a fixed marginal risk and price cap."""
from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
from random import Random

from certification.commit import decide
from .frontload import Plan,report,charge,pack

ARMS = ("plain","credit","carry")
SEEDS = range(134600,134664)


def critical_size(n):
    lo,hi = 0,n
    while hi-lo>1:
        mid = (hi+lo)//2
        if mid**3>=n*n:
            hi = mid
        else:
            lo = mid
    return hi


def looks(m):
    k,j = 64,0
    while k<m:
        yield k,160*(j+1)*(j+2)
        k *= 2
        j += 1
    if m>0:
        yield m,160 if j else 80


@lru_cache(maxsize=16384)
def upper(k,neg,den):
    """Return numerator with denominator 16*k. Every comparison is integral."""
    assert 0<=neg<=k and k>=1 and den>=2
    grid = 16*k
    if neg==k:
        return grid
    lo,hi = 0,grid
    scale = grid**k
    while hi-lo>1:
        i = (lo+hi)//2
        term = acc = (grid-i)**k
        for j in range(neg):
            term = term*(k-j)*i//((j+1)*(grid-i))
            acc += term
        if acc*den<=scale:
            hi = i
        else:
            lo = i
    return hi


def needed(tau,W,k,neg,den):
    t,g = tau.numerator,2*(tau.denominator-tau.numerator)
    gap = (t+g)*upper(k,neg,den)-g*16*k
    return max(0,-(-W*gap//(16*k*t)))


class _Include(Exception):
    pass


class Window(Plan):
    def __init__(self,w,l,tau):
        super().__init__(w,l,tau)
        self.must = {j for g in self.prefix for j in g}
        u = sum(a*b for j,(a,b) in enumerate(zip(w,l)) if j not in self.must)
        self.m = critical_size(len(w))
        if u:
            self.m = min(self.m,self.minimum*self.mass[-1]//(20*u))

    def execute(self,arm,seed,evaluate,*,replay_shadow=None):
        if arm not in ARMS:
            raise ValueError("unknown arm")
        w,l,total = self.w,self.l,self.mass[-1]
        rng = Random(seed)
        seen = {}
        calls = cost = tokens = spent = negatives = last = 0
        target = total+1
        phase = "sample"
        def fetch(js):
            nonlocal calls,cost,tokens,negatives
            fresh = [j for j in js if j not in seen]
            if fresh:
                calls += 1
                cost += charge(fresh,l)
                tokens += sum(l[j] for j in fresh)
                for j,b in zip(fresh,evaluate(fresh),strict=True):
                    if b not in (0,1):
                        raise ValueError("nonbinary answer")
                    seen[j] = int(b)
                    negatives += w[j]*(1-int(b))
                if arm=="carry" and phase!="sample" and negatives>=target:
                    raise _Include
            return [seen[j] for j in js]

        def buy(keys):
            nonlocal spent
            forced = defaultdict(list)
            outside = []
            for j in sorted(set(keys)-seen.keys()):
                if j in self.must:
                    forced[l[j]].append(j)
                else:
                    outside.append(j)
            ext = pack(outside,l)
            amount = sum(charge(g,l) for g in ext)
            if 20*(spent+amount)>self.minimum:
                return False
            for group in forced.values():
                for i in range(0,len(group),16):
                    fetch(group[i:i+16])
            for g in ext:
                spent += charge(g,l)
                fetch(g)
            return True

        def finish(ans,reason):
            assert 20*spent<=self.minimum
            return ans,dict(seed=seed,reason=reason,padded=cost,tokens=tokens,calls=calls,keys=len(seen),
                            slots=last,target=target,negatives=negatives,external=spent)
        try:
            sample = []
            for k,den in looks(self.m):
                new = [bisect_right(self.mass,rng.randrange(total)) for _ in range(k-last)]
                if not buy(new):
                    break
                sample.extend(new)
                last = k
                bad = sum(1-seen[j] for j in sample)
                target = min(target,needed(self.tau,total,k,bad,den))
                if target<=(0 if arm=="plain" else negatives):
                    raise _Include
            if arm=="carry" and last and 0<20*(target-negatives)<=total:
                phase = "repair"
                rest = [j for j in range(len(w)) if j not in seen]
                Random("repair-"+str(seed)).shuffle(rest)
                for i in range(0,len(rest),16):
                    if not buy(rest[i:i+16]):
                        break
            phase = "shadow"
            base = (decide(w,l,self.tau,16,fetch) if replay_shadow is None else replay_shadow(fetch))
        except _Include:
            return finish([seen.get(j,1) for j in range(len(w))],phase)
        assert 100*(cost-base.padded)<=5*self.minimum
        ans = report(base,w,self.tau,seed)
        for j,b in seen.items():
            ans[j] = b
        return finish(ans,base.kind)
