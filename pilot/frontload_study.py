"""Paid input accounting for every fixed seed. No model execution, no manuscript."""
import sys
from fractions import Fraction as F
from hashlib import sha256
from math import comb
from statistics import mean

from certification.commit import decide
from . import frontload as fl, stop_diagnostics
from .check_challenges import references, load, ROOT, BASE, OUT
from .commit_study import DATA
from .prospective import save

FILES = ("pilot/frontload.py","pilot/frontload_protocol.md","pilot/frontload_study.py",
         "pilot/reserve.py","certification/commit.py","certification/packing.py",
         "certification/priced.py","coordination/frontload_proof.md")
DEST = BASE/"frontload"


def study(x,c):
    w,l,y = (x[k] for k in ("weights","lengths","bits"))
    tau = F(c["tau"])
    assert c["truth_sha"]==sha256(bytes(y)).hexdigest()
    assert sum(w)==c["rows"] and sum(a*b for a,b in zip(w,y))==c["positives"]
    plan = fl.Plan(w,l,tau)
    trace = []
    def shadow(js):
        trace.append(tuple(js))
        return [y[j] for j in js]
    base = decide(w,l,tau,16,shadow)
    assert trace[:len(plan.prefix)]==plan.prefix
    assert plan.minimum<=base.padded==c["prices"]["coin"]["padded"]
    def replay(fetch):
        for g in trace:
            assert fetch(g)==[y[j] for j in g]
        return base
    def run(m,seed,cached):
        seen = set()
        cost = tokens = 0
        def pull(g):
            nonlocal cost,tokens
            assert 1<=len(g)<=16 and not seen.intersection(g) and len(set(g))==len(g)
            cost += len(g)*max(l[j] for j in g)
            tokens += sum(l[j] for j in g)
            seen.update(g)
            return [y[j] for j in g]
        ans,r = plan.run(m,seed,pull,replay_shadow=replay if cached else None)
        assert len(seen)==r["keys"] and cost==r["padded"] and tokens==r["tokens"]
        assert all(ans[j]==y[j] for j in seen)
        hit = sum(a for a,b,z in zip(w,y,ans,strict=True) if b and z)
        fp = sum(a for a,b,z in zip(w,y,ans,strict=True) if not b and z)
        r.update(tp=hit,fp=fp,miss=int(2*hit<tau*(hit+fp+c["positives"])))
        return r
    runs = {}
    for m in fl.ARMS:
        rows = runs[m] = [run(m,seed,True) for seed in fl.SEEDS]
        assert rows[0]==run(m,fl.SEEDS.start,False)
    # Upper bound for the 5% single look, followed by one sorted cleanup.
    n = fl.DRAWS
    j = fl.max_negatives(tau,20)
    N,P = sum(w),c["positives"]
    fail = F(sum(comb(n,i)*(N-P)**i*P**(n-i) for i in range(j+1,n+1)),N**n)
    pad = 15*(max(l)-min(l))
    first = n*F(sum(a*b for a,b in zip(w,l)),N)+pad
    bound = min(len(w)*max(l),sum(l)+2*pad,first+fail*(sum(l)+pad))
    return dict(truth=c["truth_sha"],minimum=plan.minimum,coin=base.padded,
                density=c["prices"]["density"]["padded"],tau=str(tau),
                simple_upper=str(bound),max_negatives=[fl.max_negatives(tau,k) for k in (80,20)],runs=runs)


def summary(items):
    out = {}
    for m in fl.ARMS:
        pairs = [(r,z) for r in items for z in r["runs"][m]]
        out[m] = dict(n=len(pairs),admit=sum(z["admit"] for r,z in pairs),
                      release=sum(z["reason"]=="include" for r,z in pairs),
                      vs_commit=mean(z["padded"]/r["coin"] for r,z in pairs),
                      vs_density=mean(z["padded"]/r["density"] for r,z in pairs),
                      over=sum(z["padded"]>r["coin"] for r,z in pairs),
                      worst=max(z["padded"]/r["coin"] for r,z in pairs),
                      wins=sum(sum(z["padded"] for z in r["runs"][m])<64*r["coin"] for r in items),
                      misses=sum(z["miss"] for r,z in pairs),
                      fdp=mean(z["fp"]/max(1,z["tp"]+z["fp"]) for r,z in pairs))
    return out


def main(decoder):
    assert __debug__
    DEST.mkdir(exist_ok=True)
    files = {k:sha256((ROOT/k).read_bytes()).hexdigest() for k in FILES}
    groups = references() if not decoder else {"decoder":{k:load(BASE/"decoder_transfer"/(k+".json"))["cell"]
        for k in ("flight_person","food_plant","flight_coast","food_cooked")}}
    records = {}
    for src,refs in groups.items():
        if src=="movie":
            data = {k:load(DATA/("movie_"+k+".json")) for k in refs}
        elif src=="decoder":
            data = {k:load(DATA/"decoder"/(k+".json")) for k in refs}
        else:
            data = stop_diagnostics.read(src,refs)
        for k,c in refs.items():
            tag = src+"_"+k
            dst = DEST/(tag+".json")
            if not dst.exists():
                save(dst,dict(files=files,result=study(data[k],c)))
            row = load(dst)
            assert row["files"]==files and row["result"]["truth"]==c["truth_sha"]
            records[tag] = row["result"]
        print(src,len(records),flush=True)
    if decoder:
        result = {"decoder":summary(list(records.values()))}
    else:
        sub = [r for k,r in records.items() if k.startswith(("flight_","food_","movie_"))]
        assert (len(records),len(sub))==(68,12)
        result = dict(all68=summary(list(records.values())),paired=summary(sub))
    dest = OUT/("frontload_decoder.json" if decoder else "frontload.json")
    if dest.exists():
        assert load(dest)==result
    else:
        save(dest,result)
    print(result)


if __name__=="__main__":
    main("--decoder" in sys.argv)
