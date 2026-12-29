"""Commit prices are fixed before a seed is used. See commit_protocol.md."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from certification.commit import decide
from certification.priced import lower_bound,run

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"pilot/data"
OUT = ROOT/"results/pilot/price/commit"
SEEDS = range(61200,61264)
CUTS = (80,90,100,110,125)


def cell(data):
    w,l,y = (data[k] for k in ("weights","lengths","bits"))
    assert sha256(bytes(y)).hexdigest()==data["truth_sha"]
    target = F(data["tau"] if "tau" in data else data["meta"]["tau"])
    total = sum(w)
    positives = sum(a*b for a,b in zip(w,y))
    calls = []
    def read(js):
        calls.append(tuple(js))
        return [y[j] for j in js]
    def bill():
        keys = [j for js in calls for j in js]
        assert len(keys)==len(set(keys))
        return dict(padded=sum(len(js)*max(l[j] for j in js) for js in calls),
                    tokens=sum(l[j] for j in keys),keys=len(keys))
    run(w,l,target,16,"exact",read)
    prices = {"exact":bill()}
    calls.clear()
    run(w,l,target,16,"density",read)
    prices["density"] = bill()
    mandatory = set(calls)
    for mode in ("whole","split","coin"):
        calls.clear()
        r = decide(w,l,target,16,read,mode=mode)
        assert set(calls)<=mandatory
        costs = prices[mode] = bill()
        assert r.padded==costs["padded"] and r.tokens==costs["tokens"]
        unseen = set(range(len(w))).difference(r.observed)
        assert sum(w[j] for j in unseen)==r.u
        assert sum(w[j]**2 for j in unseen)==r.v
        assert r.h==sum(w[j]*y[j] for j in r.observed)
        assert costs["keys"]==len(r.observed)
        if mode=="split":
            required = 0
            for j in unseen:
                x = int(target*w[j]/2)
                required += min(max(target*z,target*w[j]-(2-target)*z) for z in (x,x+1))
            assert required<=2*(1-target)*r.h
    for price in ("padded","tokens"):
        assert prices["coin"][price]<=prices["whole"][price]<=prices["density"][price]
    lb = lower_bound(w,l,target,r.observed)
    assert lb<=prices["whole"]["tokens"]
    q = target/2 if r.kind=="coin" else F(0)
    outcomes = []
    for seed in SEEDS:
        ans = r.answer(seed)
        assert all(ans[j]==y[j] for j in r.observed)
        hit = r.h+sum(w[j] for j in unseen if ans[j] and y[j])
        fp = sum(w[j] for j in unseen if ans[j] and not y[j])
        den = positives+hit+fp
        f1 = F(2*hit,den) if den else F(1)
        outcomes.append([seed,hit,fp,int(f1<target)])
    return dict(prices=prices,truth_sha=data["truth_sha"],rows=total,positives=positives,
                tau=str(target),kind=r.kind,h=r.h,u=r.u,v=r.v,lower=str(lb),
                expected_fp=str(q*(r.u-positives+r.h)/total),
                churn=str(2*q*(1-q)*r.u/total),outcomes=outcomes)


def aggregate(cells):
    rows = list(cells.values())
    prices = [r["prices"] for r in rows]
    report = dict(n=len(rows),random=sum(r["kind"]=="coin" for r in rows),
                  violations=sum(y[-1] for r in rows for y in r["outcomes"]),
                  below_lower=sum(r["prices"]["coin"]["padded"]<F(r["lower"]) for r in rows))
    for k in ("expected_fp","churn"):
        a = [float(F(r[k])) for r in rows]
        report[k] = [mean(a),max(a)]
    for price in ("padded","tokens"):
        result = {}
        for m in ("density","whole","split"):
            ratios = [p["coin"][price]/p[m][price] for p in prices]
            result[m] = dict(wins=sum(x<1 for x in ratios),losses=sum(x>1 for x in ratios),
                             mean=mean(ratios),median=median(ratios),worst=max(ratios))
        for cut in CUTS:
            result[cut] = {m:sum(100*p[m][price]<=cut*p["exact"][price] for p in prices)
                           for m in ("density","whole","split","coin")}
        report[price] = result
    return report


def study(name,inputs):
    rows = {tag:cell(data) for tag,data in inputs.items()}
    report = aggregate(rows)
    files = ["certification/commit.py","certification/priced.py","certification/packing.py",
             "certification/fanout.py","pilot/commit_study.py","pilot/commit_protocol.md"]
    digest = {k:sha256((ROOT/k).read_bytes()).hexdigest() for k in files}
    print(name,report["random"],report["below_lower"],report["violations"],
          [(m,round(report["padded"][m]["mean"],4),report["padded"][m]["wins"])
           for m in ("density","whole","split")],flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/(name+".json")).write_text(json.dumps(dict(files=digest,cells=rows,report=report)),
                                    encoding="utf8")
    return rows


if __name__=="__main__":
    assert __debug__
    collected = {}
    for name in ("sakila","news","hold","third","citation"):
        if name=="citation":
            inputs = {p.stem:json.loads(p.read_bytes()) for p in (DATA/"citation").glob("*.json")}
            assert len(inputs)==4
        else:
            inputs = json.loads((DATA/(name+"_price.json")).read_bytes())
        for k,v in study(name,inputs).items():
            collected[name+"/"+k] = v
    assert len(collected)==56
    print(aggregate(collected))
