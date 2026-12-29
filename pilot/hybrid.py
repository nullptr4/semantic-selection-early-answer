"""A random-probe plan with a pathwise price limit. See hybrid_protocol.md."""
from bisect import bisect_right
from itertools import accumulate
import json
from random import Random

from certification.packing import batches
from .pps import F, LOOKS, SAMPLES, OUT, ROOT, sha256, mean, upper, Counter

SEEDS = range(96300,96364)


def execute(w,l,tau,order,seed,premium,evaluate):
    n = len(w)
    rng = Random(seed)
    t,d = tau.numerator,2*(tau.denominator-tau.numerator)
    total = sum(w)
    u,v = total,sum(x*x for x in w)
    cost = tokens = h = shadow_cost = tried = accepted = 0
    pos = cursor = shadow_h = 0
    shadow_u = total
    seen = {}
    slots = [None]*SAMPLES
    residual = set(range(n))

    def bill(js):
        return len(js)*max((l[j] for j in js),default=0)

    def fetch(js):
        nonlocal cost,tokens,h,u,v
        if not js:
            return
        assert len(js)<=16 and not any(j in seen for j in js)
        cost += bill(js)
        tokens += sum(l[j] for j in js)
        for j,b in zip(js,evaluate(js),strict=True):
            seen[j] = b
            h += w[j]*b
            u -= w[j]
            v -= w[j]**2

    def finish(kind):
        report = Random(seed+1000000)
        result = [seen[j] if j in seen else kind=="include" or
                  (kind=="coin" and report.randrange(2*t+d)<t) for j in range(n)]
        assert 100*cost <= (100+premium)*shadow_cost
        return result,dict(seed=seed,padded=cost,tokens=tokens,keys=len(seen),
                           reason=kind,tried=tried,accepted=accepted,shadow=shadow_cost)

    def stop():
        if t*u<=d*h:
            return "certain"
        gap = (2*t+d)*d*h-t*t*u
        if gap>=0 and gap**2>=2*((2*t+d)*(t+d))**2*v:
            return "coin"

    while pos<n:
        end = pos
        need = t*shadow_u-d*shadow_h
        assert need>0
        while need>0:
            need -= (t+d)*w[order[end]]
            end += 1
        end = min(n,((end+15)//16)*16)
        groups = list(batches(order[pos:end],l,16,True))
        groups.sort(key=lambda g:-sum(w[j] for j in g))
        shadow_cost += sum(bill(g) for g in groups)
        for i,group in enumerate(groups):
            while cursor<len(LOOKS) and pos>=LOOKS[cursor]*n//1000:
                cursor += 1
                tried += 1
                ids = sorted(residual)
                mass = list(accumulate(w[j] for j in ids))
                assert mass[-1]==shadow_u
                for b,j in enumerate(slots):
                    if j not in residual:
                        slots[b] = ids[bisect_right(mass,rng.randrange(shadow_u))]
                sample = set(slots)
                fresh = sorted(sample.difference(seen),key=lambda j:(l[j],j))
                buy = [fresh[b:b+16] for b in range(0,len(fresh),16)]
                replay = sum(bill([j for j in g if j not in seen and j not in sample])
                             for g in groups[i:])
                if 100*(cost+sum(map(bill,buy))+replay)>(100+premium)*shadow_cost:
                    continue
                accepted += 1
                for js in buy:
                    fetch(js)
                a = sum(w[j]*seen[j] for j in sample)
                b = sum(w[j] for j in sample)-a
                k = sum(seen[j] for j in slots)
                if t*u<=d*h:
                    return finish("certain")
                if t*(upper(k,80)*shadow_u-1000*a)<=1000*d*(shadow_h+a):
                    return finish("exclude")
                if (t+d)*upper(SAMPLES-k,80)*shadow_u<=1000*(d*(shadow_h+shadow_u)+t*b):
                    return finish("include")
                if stop():
                    return finish(stop())
            fetch([j for j in group if j not in seen])
            if stop():
                return finish(stop())
            for j in group:
                shadow_h += w[j]*seen[j]
                shadow_u -= w[j]
                residual.remove(j)
            pos += len(group)
        assert pos==end
    raise AssertionError("census")


def study(data,cell,premium):
    w,l,y = (data[k] for k in ("weights","lengths","bits"))
    tau = F(data["tau"])
    assert sha256(bytes(y)).hexdigest()==cell["truth_sha"]==data["truth_sha"]
    order = sorted(range(len(w)),key=lambda j:(F(l[j],w[j]),-w[j]))
    rows = []
    for seed in SEEDS:
        paid = []
        def fetch(js):
            paid.append(tuple(js))
            return [y[j] for j in js]
        ans,r = execute(w,l,tau,order,seed,premium,fetch)
        keys = [j for g in paid for j in g]
        assert len(keys)==len(set(keys))==r["keys"]
        assert all(ans[j]==y[j] for j in keys)
        assert sum(len(g)*max(l[j] for j in g) for g in paid)==r["padded"]
        assert sum(l[j] for j in keys)==r["tokens"]
        r["tp"] = sum(a for a,b,c in zip(w,y,ans) if c and b)
        r["fp"] = sum(a for a,b,c in zip(w,y,ans) if c and not b)
        if seed%2:
            r["changed"] = sum(a for a,b,c in zip(w,last,ans) if b!=c)
        last = ans
        rows.append(r)
    return rows


def summarize(rows,cell,premium,pps):
    tau = F(cell["tau"])
    density = cell["prices"]["density"]["padded"]
    assert [r["seed"] for r in rows]==list(SEEDS)
    for r in rows:
        assert r["shadow"]<=density and 100*r["padded"]<=(100+premium)*r["shadow"]
        assert 0<r["tokens"]<=r["padded"] and r["keys"]<=cell["prices"]["exact"]["keys"]
        assert 0<=r["tp"]<=cell["positives"] and 0<=r["fp"]<=cell["rows"]-cell["positives"]
        assert 0<=r["accepted"]<=r["tried"]<=len(LOOKS)
    s = dict(reasons=dict(Counter(r["reason"] for r in rows)),
             misses=sum(2*r["tp"]<tau*(cell["positives"]+r["tp"]+r["fp"]) for r in rows),
             overruns=sum(r["padded"]>density for r in rows),
             max_ratio=max(r["padded"]/density for r in rows),
             fdr=mean(r["fp"]/max(1,r["tp"]+r["fp"]) for r in rows),
             churn=mean(r["changed"]/cell["rows"] for r in rows if "changed" in r))
    for price in ("padded","tokens"):
        for plan in ("density","coin"):
            s[price+"_vs_"+plan] = mean(r[price] for r in rows)/cell["prices"][plan][price]
        s[price+"_vs_pps"] = mean(r[price] for r in rows)/mean(r[price] for r in pps)
    return s


def main(check):
    assert __debug__
    path = OUT/"hybrid.json"
    results = {}
    pps = json.loads((OUT/"pps.json").read_bytes())
    if check:
        saved = json.loads(path.read_bytes())
    for src in ("flight","food"):
        cells = json.loads((OUT/"commit"/(src+".json")).read_bytes())["cells"]
        for tag,cell in sorted(cells.items()):
            name = src+"_"+tag
            for premium in (0,5):
                key = name+"_"+str(premium)
                if check:
                    rows = saved[key]["runs"]
                else:
                    data = ROOT/"pilot/data/prospective"/(name+".json")
                    rows = study(json.loads(data.read_bytes()),cell,premium)
                s = summarize(rows,cell,premium,pps[name]["runs"])
                results[key] = dict(summary=s,runs=rows)
                print(key,round(s["padded_vs_density"],4),s["overruns"],s["misses"],s["reasons"],flush=True)
    assert len(results)==16
    if check:
        assert saved==results
    else:
        path.write_text(json.dumps(results,sort_keys=True),encoding="utf8")


if __name__=="__main__":
    import sys
    main("--check" in sys.argv)

