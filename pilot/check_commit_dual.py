"""Independent reconstruction of the measured batch trace and certificate price.

Only use the frozen census. Does not call any optimizer implementation.
"""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from random import Random
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"pilot/data"
OUT = ROOT/"results/pilot/price/commit"


def verify(raw,r):
    w,l,y = [raw[k] for k in ("weights","lengths","bits")]
    assert sha256(bytes(y)).hexdigest()==r["truth_sha"]
    n = len(w)
    tau = F(raw["tau"] if "tau" in raw else raw["meta"]["tau"])
    assert F(r["tau"])==tau
    d = 2*(1-tau)
    total = sum(w)
    assert total==r["rows"] and sum(a*b for a,b in zip(w,y))==r["positives"]
    order = sorted(range(n),key=lambda j:(-F(w[j],l[j]),-w[j],j))
    # Locate the end of each block without using observed answers inside it.
    batches = []
    start = 0
    deficit = tau*total
    while deficit>0:
        end = start
        possible = 0
        while (2-tau)*possible<deficit:
            possible += w[order[end]]
            end += 1
        stop = min(n,((end+15)//16)*16)
        part = order[start:stop]
        complete = len(part)//16*16
        sorted_ids = sorted(part[:complete],key=l.__getitem__)+part[complete:]
        groups = [sorted_ids[i:i+16] for i in range(0,len(part),16)]
        batches.extend(sorted(groups,key=lambda js:-sum(w[j] for j in js)))
        deficit -= sum((tau+d*y[j])*w[j] for j in part)
        start = stop
    assert sum(len(js)*max(l[j] for j in js) for js in batches)==r["prices"]["density"]["padded"]
    seen = set()
    h = paid = 0
    u = total
    v = sum(a*a for a in w)
    for js in batches:
        seen.update(js)
        paid += len(js)*max(l[j] for j in js)
        u -= sum(w[j] for j in js)
        v -= sum(w[j]**2 for j in js)
        h += sum(w[j]*y[j] for j in js)
        if d*h>=tau*u:
            method = "whole"
            break
        gap = d*h-tau*tau*u/2
        if gap>0 and 2*gap*gap>=3*(2-tau)**2*v:
            method = "coin"
            break
    assert (method,h,u,v,paid)==(r["kind"],r["h"],r["u"],r["v"],r["prices"]["coin"]["padded"])
    # Find a feasible fractional-cover dual variable and evaluate its objective.
    gains = [(tau+d*(y[j] if j in seen else 1))*w[j] for j in range(n)]
    left = tau*total
    for j in sorted(range(n),key=lambda k:-gains[k]/l[k]):
        left -= gains[j]
        if left<=0:
            multiplier = l[j]/gains[j]
            break
    dual = multiplier*tau*total-sum(max(0,multiplier*a-b) for a,b in zip(gains,l))
    assert dual==F(r["lower"])
    unqueried = [j for j in range(n) if j not in seen]
    for seed,tp,fp,bad in r["outcomes"]:
        rng = Random(seed)
        chosen = [j for j in unqueried if method=="coin" and
                  rng.randrange(2*tau.denominator)<tau.numerator]
        assert tp==h+sum(y[j]*w[j] for j in chosen)
        assert tp+fp==h+sum(w[j] for j in chosen)
        assert bad==(2*tp<tau*(tp+fp+r["positives"]))
    return paid<dual


if __name__=="__main__":
    assert __debug__
    for source in ("flight","food","sakila","news","hold","third","citation"):
        path = OUT/(source+".json")
        if not path.exists():
            print(source,"pending")
            continue
        rows = json.loads(path.read_bytes())["cells"]
        if source in ("flight","food"):
            cells = {k:json.loads((DATA/"prospective"/(source+"_"+k+".json")).read_bytes()) for k in rows}
        elif source=="citation":
            cells = {k:json.loads((DATA/"citation"/(k+".json")).read_bytes()) for k in rows}
        else:
            cells = json.loads((DATA/(source+"_price.json")).read_bytes())
        assert cells.keys()==rows.keys()
        print(source,len(rows),sum(verify(cells[k],r) for k,r in rows.items()),flush=True)
