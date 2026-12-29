"""Frozen critical-window replay. No new model calls."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from statistics import mean
import sys
from .window import ARMS,SEEDS,Window,decide
from .screen_study import DIR,DATA,BASE,ROOT,OUT,save,load,stop_diagnostics,references,CODE

FILES = (*CODE,"pilot/window.py","pilot/window_protocol.md","pilot/window_study.py")


def study(x,c):
    w,l,y = (x[k] for k in ("weights","lengths","bits"))
    tau = F(c["tau"])
    assert sha256(bytes(y)).hexdigest()==c["truth_sha"]==x["truth_sha"]
    assert sum(w)==c["rows"] and sum(a*b for a,b in zip(w,y,strict=True))==c["positives"]
    plan = Window(w,l,tau)
    trace = []
    def observer(g):
        trace.append(tuple(g))
        return [y[j] for j in g]
    base = decide(w,l,tau,16,observer)
    assert base.padded==c["prices"]["coin"]["padded"]
    assert trace[:len(plan.prefix)]==plan.prefix
    def replay(fetch):
        for g in trace:
            assert fetch(g)==[y[j] for j in g]
        return base
    def one(arm,seed,cached):
        seen = set()
        cost = calls = tokens = 0
        def read(g):
            nonlocal cost,calls,tokens
            assert 0<len(g)<=16 and len(set(g))==len(g) and not seen.intersection(g)
            seen.update(g)
            cost += len(g)*max(l[j] for j in g)
            tokens += sum(l[j] for j in g)
            calls += 1
            return [y[j] for j in g]
        ans,r = plan.execute(arm,seed,read,replay_shadow=replay if cached else None)
        assert all(ans[j]==y[j] for j in seen)
        assert (len(seen),cost,calls,tokens)==(r["keys"],r["padded"],r["calls"],r["tokens"])
        assert 100*(cost-base.padded)<=5*plan.minimum
        tp = sum(a for a,b,z in zip(w,y,ans,strict=True) if b and z)
        fp = sum(a for a,b,z in zip(w,y,ans,strict=True) if not b and z)
        assert r["negatives"]==sum(w[j] for j in seen if not y[j])
        if r["reason"] in ("sample","repair","shadow"):
            assert r["negatives"]>=r["target"] and tp==c["positives"] and fp+tp+r["negatives"]==sum(w)
            assert arm!="plain" or r["target"]==0
        r.update(tp=tp,fp=fp,miss=int(2*tp<tau*(tp+fp+c["positives"])))
        return r
    runs = {a:[one(a,s,True) for s in SEEDS] for a in ARMS}
    for a in ARMS:
        assert one(a,SEEDS.start,False)==runs[a][0]
    return dict(truth=c["truth_sha"],m=plan.m,minimum=plan.minimum,base=base.padded,
                tokens=base.tokens,calls=len(trace),runs=runs)


def check(c,r,fixed,other):
    assert r["truth"]==c["truth_sha"] and r["base"]==c["prices"]["coin"]["padded"]
    assert len(fixed)==64 and (other is None or len(other)==64)
    stats = {}
    for a,rows in r["runs"].items():
        assert [z["seed"] for z in rows]==list(SEEDS)
        for z in rows:
            assert 0<z["tokens"]<=z["padded"] and 0<z["calls"]<=z["keys"]<=16*z["calls"]
            assert 20*z["external"]<=r["minimum"]<=r["base"]
            assert 20*(z["padded"]-r["base"])<=r["minimum"]
            assert z["miss"]==(2*z["tp"]<F(c["tau"])*(c["positives"]+z["tp"]+z["fp"]))
        avg = mean(z["padded"] for z in rows)
        stats[a] = dict(commit=avg/r["base"],screen=avg/mean(z["padded"] for z in fixed),
            pps=avg/mean(z["padded"] for z in other) if other else None,
            tokens=mean(z["tokens"] for z in rows)/r["tokens"],calls=mean(z["calls"] for z in rows)/r["calls"],
            fdp=mean(z["fp"]/max(1,z["tp"]+z["fp"]) for z in rows),
            worst=max(z["padded"] for z in rows)/r["base"],over=sum(z["padded"]>r["base"] for z in rows),
            misses=sum(z["miss"] for z in rows),stops=dict(Counter(z["reason"] for z in rows)))
    for credit,carry in zip(r["runs"]["credit"],r["runs"]["carry"],strict=True):
        if credit["reason"]=="sample":
            assert credit==carry
    return stats


def main(group):
    assert __debug__ and group in ("prior","moma","decoder")
    dst = BASE/"window"
    dst.mkdir(exist_ok=True)
    sources = {k:sha256((ROOT/k).read_bytes()).hexdigest() for k in FILES}
    if group=="prior":
        groups = references()
        pps = load(BASE/"price/pps.json")
    else:
        folder = BASE/("moma" if group=="moma" else "decoder_transfer")
        cases = list(load(folder/"frozen.json")["cases"]) if group=="moma" else [
            "flight_person","food_plant","flight_coast","food_cooked"]
        groups = {group:{k:load(folder/(k+".json"))["cell"] for k in cases}}
    cells = {}
    for src,refs in groups.items():
        if src=="movie":
            data = {k:load(DATA/("movie_"+k+".json")) for k in refs}
        elif src in ("moma","decoder"):
            data = {k:load(DATA/src/(k+".json")) for k in refs}
        else:
            data = stop_diagnostics.read(src,refs)
        for k,c in refs.items():
            tag = src+"_"+k
            path = dst/(tag+".json")
            if src=="moma":
                arms = load(folder/(k+".json"))["arms"]
                fixed,other = arms["screen"],arms["pps"]
            else:
                fixed = load(DIR/(tag+".json"))["result"]["runs"]["five"]
                if src in ("movie","decoder"):
                    refpath = BASE/"price/movie" if src=="movie" else folder
                    other = load(refpath/(k+".json"))["pps"]
                else:
                    other = pps.get(tag,{}).get("runs")
            if not path.exists():
                save(path,dict(files=sources,result=study(data[k],c)))
            raw = load(path)
            assert raw["files"]==sources
            cells[tag] = check(c,raw["result"],fixed,other)
            print(tag,*(round(cells[tag][a]["commit"],4) for a in ARMS),flush=True)
    assert len(cells)==(68 if group=="prior" else 4)
    result = {}
    for a in ARMS:
        v = [z[a] for z in cells.values()]
        p = [z["pps"] for z in v if z["pps"] is not None]
        result[a] = dict(n=len(v),pps_n=len(p),pps=mean(p),pps_wins=sum(q<1 for q in p),
            **{k:mean(z[k] for z in v) for k in ("commit","screen","tokens","calls","fdp")},
            **{k:sum(z[k] for z in v) for k in ("misses","over")},
            worst=max(z["worst"] for z in v),wins=sum(z["commit"]<1 for z in v),
            losses=sum(z["commit"]>1 for z in v),
            stops=dict(sum((Counter(z["stops"]) for z in v),Counter())))
    path = OUT/("window_"+group+".json")
    report = dict(cells=cells,summary=result)
    if path.exists():
        assert load(path)==report
    else:
        save(path,report)
    print(result)


if __name__=="__main__":
    main(sys.argv[1])

