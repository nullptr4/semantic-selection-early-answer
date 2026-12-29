"""Retrospective PPS benchmark. See pps_protocol.md."""
from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
from random import Random
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/pilot/price"
LOOKS = (*range(0, 901, 100), 950, 975)
SAMPLES = 256
SEEDS = range(95200, 95264)


@cache
def upper(k, tails=40):
    """Smallest grid upper limit. Invert the lower tail with integer arithmetic."""
    n = SAMPLES
    assert 0 <= k <= n
    low, high = 0, 1000
    while high-low > 1:
        p = (low+high)//2
        term = total = (1000-p)**n
        for j in range(k):
            term = term*(n-j)*p//((j+1)*(1000-p))
            total += term
        if total*tails*len(LOOKS) <= 1000**n:
            high = p
        else:
            low = p
    return high


def run(w, lengths, tau, order, seed, evaluate):
    rng = Random(seed)
    n = len(order)
    mass = list(accumulate((w[j] for j in order),initial=0))
    seen = {}
    cost = tokens = 0
    start = h = 0
    draws = [-1]*SAMPLES
    t, d = tau.numerator, 2*(tau.denominator-tau.numerator)

    def fetch(keys):
        nonlocal cost, tokens
        fresh = sorted(set(keys).difference(seen),key=lambda j:(lengths[j],j))
        for k in range(0,len(fresh),16):
            group = fresh[k:k+16]
            bits = tuple(evaluate(group))
            assert all(x in (0,1) for x in bits)
            seen.update(zip(group,bits,strict=True))
            cost += len(group)*lengths[group[-1]]
            tokens += sum(lengths[j] for j in group)

    def answer(reason):
        return (tuple(seen.get(j,reason=="include") for j in range(n)),
                dict(reason=reason,look=look,keys=len(seen),padded=cost,tokens=tokens))

    for look in (*LOOKS,1000):
        end = look*n//1000
        fetch(order[start:end])
        h += sum(w[j]*seen[j] for j in order[start:end])
        start = end
        u = mass[-1]-mass[end]
        held = {order[i] for i in draws if i>=end}
        a = sum(w[j]*seen[j] for j in held)
        if t*(u-sum(w[j] for j in held)) <= d*(h+a):
            return answer("certain")
        for i,x in enumerate(draws):
            if x<end:
                draws[i] = bisect_right(mass,rng.randrange(mass[end],mass[-1]))-1
        sample = {order[i] for i in draws}
        fetch(sample)
        a = sum(w[j]*seen[j] for j in sample)
        b = sum(w[j] for j in sample)-a
        assert len(seen)==end+len(sample)
        if t*(u-a-b) <= d*(h+a):
            return answer("certain")
        k = sum(seen[order[i]] for i in draws)
        if t*(upper(k)*u-1000*a) <= 1000*d*(h+a):
            return answer("exclude")
        if (t+d)*upper(SAMPLES-k)*u <= 1000*(d*(h+u)+t*b):
            return answer("include")
    raise AssertionError("census")


def study(data, cell):
    w,l,y = (data[k] for k in ("weights","lengths","bits"))
    tau = F(data["tau"])
    assert sha256(bytes(y)).hexdigest()==cell["truth_sha"]==data["truth_sha"]
    assert len(w)==len(l)==len(y) and min(w)>0 and min(l)>0
    order = sorted(range(len(w)),key=lambda j:(F(l[j],w[j]),-w[j]))
    rows = []
    for seed in SEEDS:
        paid = []
        def evaluate(js):
            paid.append(tuple(js))
            return [y[j] for j in js]
        ans, r = run(w,l,tau,order,seed,evaluate)
        keys = [j for group in paid for j in group]
        assert len(keys)==r["keys"]==len(set(keys))
        assert all(ans[j]==y[j] for j in keys)
        assert sum(len(g)*max(l[j] for j in g) for g in paid)==r["padded"]
        assert sum(l[j] for j in keys)==r["tokens"]
        hit = sum(a for a,b,c in zip(w,y,ans) if c and b)
        fp = sum(a for a,b,c in zip(w,y,ans) if c and not b)
        r.update(seed=seed,tp=hit,fp=fp)
        if seed%2:
            r["changed"] = sum(a for a,b,c in zip(w,last,ans) if b!=c)
        last = ans
        rows.append(r)
    return rows


def summarize(rows, cell):
    tau = F(cell["tau"])
    assert [r["seed"] for r in rows]==list(SEEDS)
    for r in rows:
        assert r["look"] in (*LOOKS,1000)
        assert 0<=r["tp"]<=cell["positives"] and 0<=r["fp"]<=cell["rows"]-cell["positives"]
        assert 0<r["tokens"]<=r["padded"] and r["keys"]<=cell["prices"]["exact"]["keys"]
        assert (r["reason"]!="exclude" and r["reason"]!="certain") or r["fp"]==0
        assert r["reason"]!="include" or r["tp"]==cell["positives"]
    s = dict(reasons=dict(Counter(r["reason"] for r in rows)),
             misses=sum(2*r["tp"]<tau*(cell["positives"]+r["tp"]+r["fp"]) for r in rows),
             fdr=mean(r["fp"]/max(1,r["tp"]+r["fp"]) for r in rows),
             churn=mean(r["changed"]/cell["rows"] for r in rows if "changed" in r))
    for price in ("padded","tokens"):
        for plan in ("density","coin"):
            s[price+"_vs_"+plan] = mean(r[price] for r in rows)/cell["prices"][plan][price]
    return s


def main(check):
    assert __debug__
    path = OUT/"pps.json"
    results = {}
    if check:
        saved = json.loads(path.read_bytes())
    for src in ("flight","food"):
        cells = json.loads((OUT/"commit"/(src+".json")).read_bytes())["cells"]
        for tag,cell in sorted(cells.items()):
            name = src+"_"+tag
            if check:
                rows = saved[name]["runs"]
            else:
                data = ROOT/"pilot/data/prospective"/(name+".json")
                rows = study(json.loads(data.read_bytes()),cell)
            s = summarize(rows,cell)
            results[name] = dict(summary=s,runs=rows)
            print(name,round(s["padded_vs_coin"],4),round(s["tokens_vs_coin"],4),s["misses"],s["reasons"])
    assert len(results)==8
    if check:
        assert saved==results
    else:
        path.write_text(json.dumps(results,sort_keys=True),encoding="utf8")


if __name__=="__main__":
    import sys
    main("--check" in sys.argv)

