"""Replay the two contracts. Never use outcomes from other budgets in planning."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from statistics import mean
from .client_plan import query,decide
from .service_study import snapshots,FILES,BASE,AUDIT,ROOT,load,save

SEED = 134600
CUTS = (80,90,100,110,125)


def audit(tag,c,x,info):
    w,l,y = (x[k] for k in ("weights","lengths","bits"))
    tau = F(c["tau"])
    assert sha256(bytes(y)).hexdigest()==c["truth_sha"]
    exact = c["prices"]["exact"]["padded"]
    trace = []
    def read(g):
        trace.append((tuple(g),len(g)*max(l[j] for j in g)))
        return [y[j] for j in g]
    stop = decide(w,l,tau,16,read)
    assert info["commit"]==stop.padded==sum(p for _,p in trace)
    base = stop.answer(SEED)
    answer,bill = query(iter(w),iter(l),tau,lambda g:[y[j] for j in g],contract="marginal",seed=SEED)
    ref = load(BASE/"window"/(tag+".json"))["result"]["runs"]["carry"][0]
    assert all(ref[k]==v for k,v in bill.items())
    tp = sum(v for v,z,b in zip(w,answer,y,strict=True) if z and b)
    fp = sum(v for v,z,b in zip(w,answer,y,strict=True) if z and not b)
    assert (tp,fp)==(ref["tp"],ref["fp"])
    L = F(info["geometry"]["floor"])
    def trial(budget):
        prefix = full = 0
        for g,p in trace:
            if full+p>budget:
                break
            full += p
            prefix += 1
        bought = []
        def probe(g):
            assert tuple(g)==trace[len(bought)][0]
            bought.append(len(g)*max(l[j] for j in g))
            return [y[j] for j in g]
        ans,z = query(iter(w),iter(l),tau,probe,contract="conditional",seed=SEED,budget=budget)
        assert sum(bought)==z["padded"]<=full<=budget
        assert len(bought)==z["calls"]<=prefix
        assert (ans is not None)==(stop.padded<=budget)
        assert (z["reason"]=="root")==(budget<L)
        if ans is not None:
            assert ans==base and z["padded"]==stop.padded
        return dict(budget=budget,base=full,price=z["padded"],base_calls=prefix,calls=z["calls"],
                    served=ans is not None,reason=z["reason"])
    assert trial((L.numerator-1)//L.denominator)["price"]==0
    assert not trial(stop.padded-1)["served"] and trial(stop.padded)["served"]
    return dict(census=exact,commit=stop.padded,cuts={str(v):trial(exact*v//100) for v in CUTS})


def summarize(cells,levels):
    pairs = [(z,z["cuts"][str(v)]) for z in cells.values() for v in levels]
    failed = [r for z,r in pairs if not r["served"]]
    saved = sum(r["base"]-r["price"] for z,r in pairs)
    return dict(n=len(pairs),rejected=len(failed),free=sum(r["price"]==0 for r in failed),
                free_baseline=sum(r["base"]==0 for r in failed),
                improved=sum(r["base"]>r["price"] for r in failed),
                paid_base=sum(r["base"] for z,r in pairs),paid=sum(r["price"] for z,r in pairs),
                rejected_price=sum(r["price"] for r in failed),rejected_base=sum(r["base"] for r in failed),
                saved=saved,normalized=mean((r["base"]-r["price"])/z["census"] for z,r in pairs),
                calls_saved=sum(r["base_calls"]-r["calls"] for z,r in pairs),
                reasons=dict(Counter(r["reason"] for r in failed)))


if __name__=="__main__":
    assert __debug__
    service = load(AUDIT/"service_floor.json")
    code = (*FILES,"pilot/client_protocol.md","pilot/client_plan.py","pilot/client_study.py",
            "pilot/frontload.py","pilot/reserve.py")
    result = dict(files={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in code},groups={})
    for group in ("prior","moma","decoder"):
        table = service["groups"][group]["cells"]
        rows = {tag:audit(tag,c,x,table[tag]) for tag,c,x,_,_ in snapshots(group)}
        assert rows.keys()==table.keys()
        summary = summarize(rows,CUTS)
        print(group,summary,flush=True)
        result["groups"][group] = dict(cells=rows,all=summary,
                                      by_cut={str(v):summarize(rows,[v]) for v in CUTS})
    path = AUDIT/"client_contracts.json"
    if path.exists():
        assert load(path)==result
    else:
        save(path,result)

