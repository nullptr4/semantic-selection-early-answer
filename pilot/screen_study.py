"""Paired one-look screening replay. An explicit price for every nonempty batch."""
import sys
from fractions import Fraction as F
from hashlib import sha256
from statistics import mean
from certification.commit import decide
from .frontload_study import FILES, DEST, DATA, ROOT, OUT, BASE, load, save, stop_diagnostics, references
from .frontload import SEEDS
from .screen import Screen
from .check_challenges import hashes

CODE = (*FILES,"pilot/screen.py","pilot/screen_study.py","pilot/screen_protocol.md")
DIR = BASE/"screen"


def trial(x,c,previous):
    w,l,y = (x[k] for k in ("weights","lengths","bits"))
    tau = F(c["tau"])
    assert sha256(bytes(y)).hexdigest()==c["truth_sha"]==previous["truth"]
    plan = Screen(w,l,tau)
    trace = []
    def shadow(g):
        trace.append(tuple(g))
        return [y[j] for j in g]
    base = decide(w,l,tau,16,shadow)
    assert trace[:len(plan.prefix)]==plan.prefix
    assert previous["coin"]==base.padded and previous["minimum"]==plan.minimum
    def replay(fetch):
        for g in trace:
            assert fetch(g)==[y[j] for j in g]
        return base

    def run(seed,premium,cached):
        paid = set()
        cost = tokens = calls = 0
        def pull(g):
            nonlocal cost,tokens,calls
            assert 1<=len(g)<=16 and not paid.intersection(g) and len(set(g))==len(g)
            paid.update(g)
            cost += len(g)*max(l[j] for j in g)
            tokens += sum(l[j] for j in g)
            calls += 1
            return [y[j] for j in g]
        ans,r = plan.run_screen(seed,premium,pull,replay_shadow=replay if cached else None)
        assert (cost,tokens,calls,len(paid))==tuple(r[k] for k in ("padded","tokens","calls","keys"))
        assert 100*(cost-base.padded)<=premium*plan.minimum
        assert all(ans[j]==y[j] for j in paid)
        if not r["external"] and r["reason"]!="include":
            assert cost<=base.padded and tokens==base.tokens
        hit = sum(a for a,b,z in zip(w,y,ans,strict=True) if b and z)
        fp = sum(a for a,b,z in zip(w,y,ans,strict=True) if not b and z)
        r.update(tp=hit,fp=fp,miss=int(2*hit<tau*(hit+fp+c["positives"])))
        return r
    data = {}
    for m,premium in (("zero",0),("five",5)):
        rows = data[m] = [run(seed,premium,True) for seed in SEEDS]
        assert rows[0]==run(SEEDS.start,premium,False)
        for a,b in zip(rows,previous["runs"]["open"],strict=True):
            if a["reason"]=="include":
                assert b["reason"]=="include" and a["tp"]==c["positives"]
            elif a["admit"]:
                assert b["reason"]!="include"
    return dict(truth=c["truth_sha"],coin=base.padded,calls=len(trace),tokens=base.tokens,
                density=previous["density"],minimum=plan.minimum,runs=data)


def summarize(rows):
    result = {}
    for m in ("zero","five"):
        pairs = [(r,z) for r in rows for z in r["runs"][m]]
        result[m] = dict(n=len(pairs),over=sum(z["padded"]>r["coin"] for r,z in pairs),
                         active=sum(z["active"] for r,z in pairs),
                         external=sum(z["external"]>0 for r,z in pairs),
                         release=sum(z["reason"]=="include" for r,z in pairs),
                         misses=sum(z["miss"] for r,z in pairs),
                         fdp=mean(z["fp"]/max(1,z["tp"]+z["fp"]) for r,z in pairs),
                         wins=sum(sum(z["padded"] for z in r["runs"][m])<64*r["coin"] for r in rows),
                         losses=sum(sum(z["padded"] for z in r["runs"][m])>64*r["coin"] for r in rows),
                         worst=max(z["padded"]/r["coin"] for r,z in pairs),
                         density=mean(z["padded"]/r["density"] for r,z in pairs),
                         tokens=mean(z["tokens"]/r["tokens"] for r,z in pairs),
                         calls=mean(z["calls"]/r["calls"] for r,z in pairs),
                         cost={str(a):mean((z["padded"]+a*z["calls"])/(r["coin"]+a*r["calls"])
                                           for r,z in pairs) for a in (0,16,64,256)})
    return result


def main(decoder):
    assert __debug__
    DIR.mkdir(exist_ok=True)
    files = {k:sha256((ROOT/k).read_bytes()).hexdigest() for k in CODE}
    groups = references() if not decoder else {"decoder":{k:load(BASE/"decoder_transfer"/(k+".json"))["cell"]
        for k in ("flight_person","food_plant","flight_coast","food_cooked")}}
    results = {}
    for src,refs in groups.items():
        if src=="movie":
            data = {k:load(DATA/("movie_"+k+".json")) for k in refs}
        elif src=="decoder":
            data = {k:load(DATA/"decoder"/(k+".json")) for k in refs}
        else:
            data = stop_diagnostics.read(src,refs)
        for k,c in refs.items():
            tag = src+"_"+k
            old = load(DEST/(tag+".json"))
            hashes(old["files"])
            path = DIR/(tag+".json")
            if not path.exists():
                save(path,dict(files=files,result=trial(data[k],c,old["result"])))
            raw = load(path)
            assert files==raw["files"] and raw["result"]["truth"]==c["truth_sha"]
            results[tag] = raw["result"]
        print(src,len(results),flush=True)
    if decoder:
        result = {"decoder":summarize(list(results.values()))}
    else:
        sub = [r for k,r in results.items() if k.startswith(("flight_","food_","movie_"))]
        assert (len(results),len(sub))==(68,12)
        result = dict(all68=summarize(list(results.values())),paired=summarize(sub))
    dest = OUT/("screen_decoder.json" if decoder else "screen.json")
    if dest.exists():
        assert load(dest)==result
    else:
        save(dest,result)
    print(result)


if __name__=="__main__":
    main("--decoder" in sys.argv)
