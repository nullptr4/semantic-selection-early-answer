"""Guard the physical resources of the entire mandatory prefix simultaneously."""
from collections import Counter
from certification.commit import decide
from .frontload import Plan, charge, max_negatives, report


def prices(groups,l):
    return (sum(l[j] for g in groups for j in g),
            sum(charge(g,l) for g in groups),len(groups))


def affordable(paid,base):
    return all(100*x<=105*y for x,y in zip(paid,base,strict=True))


class MultiCost(Plan):
    def __init__(self,w,l,tau):
        super().__init__(w,l,tau)
        self.mandatory = frozenset(j for g in self.prefix for j in g)
        self.baseline = prices(self.prefix,self.l)
        self.sorted_p = sorted(self.mandatory,key=lambda j:(self.l[j],j))

    def reserve(self,mult):
        sampled = set(mult)
        extra = sampled-self.mandatory
        count = (len(self.mandatory)+len(extra)+15)//16
        raw = self.baseline[0]+sum(self.l[j] for j in extra)
        if not affordable((raw,raw,count),self.baseline):
            return None
        pool = [j for j in self.sorted_p if j not in sampled]

        def groups(keys):
            order = sorted(keys,key=lambda j:(self.l[j],j),reverse=True)
            return [order[i:i+16] for i in range(0,len(order),16)]

        def layouts():
            inside = sampled-extra
            n = (-len(inside))%16
            if n<=len(pool):
                m = n+(-len(extra))%16
                yield "staged",[inside.union(pool[:n]),extra.union(pool[n:m]),pool[m:]]
            n = (-len(sampled))%16
            yield "joint",[sampled.union(pool[:n]),pool[n:]]
            yield "union",[self.mandatory.union(extra)]

        for name,stages in layouts():
            early,late = [],[]
            for stage in stages:
                ready = []
                for g in groups(stage):
                    weight = sum(mult[j] for j in g)
                    if weight:
                        ready.append((weight,g))
                    else:
                        late.append(g)
                early.extend(g for _,g in sorted(ready,key=lambda pair:-pair[0]))
            plan = early+late
            bill = prices(plan,self.l)
            assert bill[0]==raw and bill[2]==count
            if affordable(bill,self.baseline):
                return name,plan,bill
        return None

    def execute(self,seed,evaluate,*,replay_shadow=None):
        ids,_,_,_ = self.proposal(seed)
        mult = Counter(ids)
        choice = self.reserve(mult)
        seen = {}
        paid = [0,0,0]
        layout = "skip"
        reserve = self.baseline
        k = n = 0

        def fetch(js):
            new = [j for j in js if j not in seen]
            if new:
                paid[0] += sum(self.l[j] for j in new)
                paid[1] += charge(new,self.l)
                paid[2] += 1
                for j,b in zip(new,evaluate(new),strict=True):
                    if b not in (0,1):
                        raise ValueError("invalid label")
                    seen[j] = int(b)
            return [seen[j] for j in js]

        def finish(ans,reason):
            return ans,dict(seed=seed,reason=reason,layout=layout,keys=len(seen),tokens=paid[0],
                            padded=paid[1],calls=paid[2],draws=n,negatives=k,reserve=list(reserve))

        if choice:
            layout,plan,reserve = choice
            limit = max_negatives(self.tau,80)
            for g in plan:
                if k>limit:
                    fetch([j for j in g if j in self.mandatory])
                    continue
                fetch(g)
                n += sum(mult[j] for j in g)
                k += sum(mult[j]*(1-seen[j]) for j in g)
                if k+len(ids)-n<=limit:
                    assert all(x<=y for x,y in zip(paid,reserve))
                    return finish([seen.get(j,1) for j in range(len(self.w))],"include")
            assert self.mandatory.issubset(seen) and k>limit
            assert all(x<=y for x,y in zip(paid,reserve))

        if replay_shadow is None:
            base = decide(self.w,self.l,self.tau,16,fetch)
        else:
            base = replay_shadow(fetch)
        ans = report(base,self.w,self.tau,seed)
        for j,b in seen.items():
            ans[j] = b
        return finish(ans,base.kind)
