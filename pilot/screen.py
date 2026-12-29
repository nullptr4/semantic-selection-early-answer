"""Early rejection using sampled keys Commit must acquire anyway."""
from collections import Counter, defaultdict

from certification.commit import decide
from .frontload import Plan, charge, pack, max_negatives, report


class Screen(Plan):
    def __init__(self,w,l,tau):
        super().__init__(w,l,tau)
        self.mandatory = {j for g in self.prefix for j in g}

    def order(self,ids):
        mult = Counter(ids)
        by_length = defaultdict(list)
        for j in mult:
            if j in self.mandatory:
                by_length[self.l[j]].append(j)
        def priority(g):
            return -sum(mult[j] for j in g)
        inside = [g for keys in by_length.values() for g in pack(keys,self.l)]
        outside = pack(set(mult)-self.mandatory,self.l)
        return mult,sorted(inside,key=priority),sorted(outside,key=priority)

    def run_screen(self,seed,premium,evaluate,*,replay_shadow=None):
        if premium not in (0,5):
            raise ValueError("premium must be 0 or 5")
        ids,_,_,r = self.proposal(seed)
        mult,inside,outside = self.order(ids)
        inside_bill = sum(charge(g,self.l) for g in inside)
        outside_bill = sum(charge(g,self.l) for g in outside)
        assert r+inside_bill<=self.minimum
        admit = 100*(r+inside_bill+outside_bill)<=(100+premium)*self.minimum
        limit = max_negatives(self.tau,80)
        active = admit or sum(mult[j] for g in outside for j in g)<=limit
        seen = {}
        cost = tokens = calls = draws = negatives = 0
        def fetch(g):
            nonlocal cost,tokens,calls
            keys = [j for j in g if j not in seen]
            if keys:
                calls += 1
                cost += charge(keys,self.l)
                tokens += sum(self.l[j] for j in keys)
                for j,y in zip(keys,evaluate(keys),strict=True):
                    if y not in (0,1):
                        raise ValueError("invalid label")
                    seen[j] = int(y)
            return [seen[j] for j in g]
        def finish(ans,reason):
            return ans,dict(seed=seed,padded=cost,tokens=tokens,calls=calls,reason=reason,
                            keys=len(seen),admit=admit,active=active,draws=draws,
                            negatives=negatives,external=external,prepaid=prepaid)
        external = prepaid = 0
        if active:
            for i,g in enumerate(inside+(outside if admit else [])):
                fetch(g)
                if i>=len(inside):
                    external += charge(g,self.l)
                else:
                    prepaid += charge(g,self.l)
                draws += sum(mult[j] for j in g)
                negatives += sum(mult[j]*(1-seen[j]) for j in g)
                if negatives>limit:
                    break
                if negatives+len(ids)-draws<=limit:
                    assert 100*cost<=(100+premium)*self.minimum
                    return finish([seen.get(j,1) for j in range(len(self.w))],"include")
        if replay_shadow is None:
            base = decide(self.w,self.l,self.tau,16,fetch)
        else:
            base = replay_shadow(fetch)
        assert 100*(cost-base.padded)<=premium*self.minimum
        ans = report(base,self.w,self.tau,seed)
        for j,y in seen.items():
            ans[j] = y
        return finish(ans,base.kind)
