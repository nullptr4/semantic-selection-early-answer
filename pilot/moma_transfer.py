"""Prospective, local-only MoMA contributor join. No visual objects or remote inference."""
from collections import Counter
from datetime import datetime
from fractions import Fraction as F
from hashlib import sha256, file_digest
from math import isfinite
from random import Random
import csv
import json
import sys
from time import sleep

from . import pps,hybrid,commit_study,check_commit_dual,prospective
from .check_challenges import load,BASE,ROOT,hashes
from .frontier import Frontier
from .frontload import Plan,SEEDS
from .screen import Screen
from .multicost import MultiCost
from .screen_study import CODE
from .prospective import save
from certification.commit import decide

RAW = ROOT/"pilot/data/moma"
OUT = BASE/"moma"
TASKS = {"person":("19/20","The credited creator is an individual person.",
                   "The credited creator is a company, institution or group."),
         "early":("9/10","The creator was active before 1950.",
                  "The creator began working after 1950.")}
CASES = [(kind,task) for kind in ("vector","nli") for task in TASKS]
INPUTS = {"Artists.csv":(1063116,"5274983c42b1a6b6fe9ccbaf0d6c499990f33dd5e2937ff1a0844dcfa14384a7"),
          "Artworks.csv":(73542143,"b9ac5a7b600fe6735d954bc6c52dd00b8be445831412f9ab45ef5c3c11cfabb2")}
FILES = (*CODE,"pilot/moma_protocol.md","pilot/moma_transfer.py","pilot/frontier.py",
         "pilot/multicost.py","pilot/multicost_protocol.md","pilot/pps.py","pilot/hybrid.py",
         "pilot/commit_study.py","pilot/check_commit_dual.py","pilot/prospective.py",
         "pilot/price_inputs.py","pilot/retail_cpu.py","pilot/join_cpu.py","certification/fanout.py")


def yield_to_timing():
    if "--avoid-timing" not in sys.argv:
        return
    if (ROOT/"pilot/data/decoder/food_cooked.json").exists():
        while not (BASE/"challenge_audit/screen_live.json").exists():
            sleep(60)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def project():
    for name,(size,sha) in INPUTS.items():
        path = RAW/name
        assert path.stat().st_size==size and digest(path)==sha
    artists = {}
    with (RAW/"Artists.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            key = int(row["ConstituentID"])
            assert key not in artists
            artists[key] = ". ".join(z.strip() for z in (row["DisplayName"],row["ArtistBio"]) if z.strip())
    counts = Counter()
    objects = set()
    empty = malformed = unmatched = slots = repeated = 0
    with (RAW/"Artworks.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            obj = int(row["ObjectID"])
            assert obj not in objects
            objects.add(obj)
            seen = set()
            for position,key in enumerate(row["ConstituentID"].split(",")):
                slots += 1
                if not key.strip():
                    empty += 1
                    continue
                if not key.strip().isdigit():
                    malformed += 1
                    continue
                k = int(key)
                if k not in artists:
                    unmatched += 1
                    continue
                repeated += k in seen
                seen.add(k)
                counts[k] += 1
    ids = sorted(counts)
    w = [counts[k] for k in ids]
    texts = [artists[k] for k in ids]
    assert slots==sum(w)+empty+malformed+unmatched and all(texts)
    summary = dict(artists=len(artists),objects=len(objects),keys=len(ids),distinct_text=len(set(texts)),
                   rows=sum(w),slots=slots,null=empty,malformed=malformed,unmatched=unmatched,
                   repeated_credit=repeated,projection=sha256(json.dumps([texts,w]).encode()).hexdigest())
    return texts,w,summary


def prepare(texts,w,summary):
    meta = dict(source=summary,files={p:digest(ROOT/p) for p in FILES},cases={})
    path = OUT/"frozen.json"
    if path.exists():
        frozen = load(path)
        assert frozen["files"]==meta["files"] and frozen["source"]==summary
        return frozen
    assert not list(RAW.glob("*.json")) and not list(RAW.glob("*.partial"))
    for kind,task in CASES:
        model = prospective.RetailModel(kind)
        model.pos = TASKS[task][1]
        lengths = list(map(len,model.encode(texts)))
        t = F(TASKS[task][0])
        f = Frontier(w,lengths,t)
        floor = F(9,10)*f.floor
        lo,hi = -1,sum(w)
        while hi-lo>1:
            mid = (lo+hi)//2
            if f.upper(mid)<floor:
                lo = mid
            else:
                hi = mid
        assert f.upper(hi)>=floor and (lo<0 or f.upper(lo)<floor)
        meta["cases"][kind+"_"+task] = dict(max_B=lo,floor=str(floor),model=model.sha,
            tau=str(t),length_sha=sha256(json.dumps(lengths).encode()).hexdigest())
        del model
    meta["locked"] = datetime.now().astimezone().isoformat()
    save(path,meta)
    return meta


def census(kind,task,texts,w,spec,lock):
    name = kind+"_"+task
    path = RAW/(name+".json")
    tmp = path.with_suffix(".partial")
    if not path.exists():
        model = prospective.RetailModel(kind)
        tau = prospective.select(model,TASKS[task])
        enc = model.encode(texts)
        lengths = list(map(len,enc))
        assert model.sha==spec["model"] and spec["tau"]==tau
        assert sha256(json.dumps(lengths).encode()).hexdigest()==spec["length_sha"]
        order = sorted(range(len(w)),key=lengths.__getitem__)
        raw = load(tmp) if tmp.exists() else dict(lock=lock,weights=w,lengths=lengths,tau=tau,
                start=datetime.now().astimezone().isoformat(),done=0,scores=[None]*len(w))
        assert raw["lock"]==lock and raw["weights"]==w and raw["lengths"]==lengths
        assert all((raw["scores"][j] is not None)==(i<raw["done"]) for i,j in enumerate(order))
        for i in range(raw["done"],len(w),16):
            if i%256==0:
                yield_to_timing()
            js = order[i:i+16]
            for j,s in zip(js,model.score([enc[k] for k in js]),strict=True):
                assert isfinite(s)
                raw["scores"][j] = float(s)
            raw["done"] += len(js)
            if raw["done"]%1024==0 or raw["done"]==len(w):
                save(tmp,raw)
                print(datetime.now().isoformat(timespec="seconds"),name,raw["done"],len(w),flush=True)
        margins = raw["scores"]
        y = raw["bits"] = [int(s>=0) for s in margins]
        rng = Random(131300)
        ranked = sorted(order,key=lambda j:abs(margins[j]))
        check = ranked[:32]+rng.sample(ranked[32:],32)
        rng.shuffle(check)
        changed = 0
        for i in range(0,len(check),5):
            js = check[i:i+5]
            for j,s in zip(js,model.score([enc[k] for k in js]),strict=True):
                assert isfinite(s)
                changed += (s>=0)!=y[j]
        raw.update(changed=changed,checks=len(check),truth_sha=sha256(bytes(y)).hexdigest())
        save(tmp,raw)
        tmp.replace(path)
    raw = load(path)
    assert raw["lock"]==lock and raw["weights"]==w
    assert raw["truth_sha"]==sha256(bytes(raw["bits"])).hexdigest()
    return raw


def study(raw,spec):
    c = commit_study.cell(raw)
    below = check_commit_dual.verify(raw,c)
    w,l,y = (raw[k] for k in ("weights","lengths","bits"))
    t = F(raw["tau"])
    f = Frontier(w,l,t)
    floor = F(spec["floor"])
    neg = sum(w)-c["positives"]
    assert floor==F(9,10)*f.floor and (neg<=spec["max_B"])==(f.upper(neg)<floor)
    trace = []
    def shadow(g):
        trace.append(tuple(g))
        return [y[j] for j in g]
    base = decide(w,l,t,16,shadow)
    def replay(read):
        for g in trace:
            assert read(g)==[y[j] for j in g]
        return base
    plans = (Plan(w,l,t),Screen(w,l,t),MultiCost(w,l,t))
    def simulate(mode,seed,cached):
        seen = set()
        padded = tokens = calls = 0
        def read(g):
            nonlocal padded,tokens,calls
            assert not seen.intersection(g) and 0<len(g)<=16 and len(set(g))==len(g)
            seen.update(g)
            padded += len(g)*max(l[j] for j in g)
            tokens += sum(l[j] for j in g)
            calls += 1
            return [y[j] for j in g]
        fn = replay if cached else None
        if mode=="census":
            ans,r = plans[0].run(mode,seed,read)
        elif mode=="screen":
            ans,r = plans[1].run_screen(seed,5,read,replay_shadow=fn)
        else:
            ans,r = plans[2].execute(seed,read,replay_shadow=fn)
        assert all(ans[j]==y[j] for j in seen)
        assert (padded,tokens,len(seen))==(r["padded"],r["tokens"],r["keys"])
        assert r.get("calls",calls)==calls
        if mode!="census":
            assert 100*padded<=105*base.padded
        if mode=="multicost":
            assert 100*tokens<=105*base.tokens and 100*calls<=105*len(trace)
        tp = sum(a for a,b,z in zip(w,y,ans,strict=True) if b and z)
        fp = sum(a for a,b,z in zip(w,y,ans,strict=True) if not b and z)
        r.update(tp=tp,fp=fp,calls=calls)
        return r
    arms = dict(pps=pps.study(raw,c),hybrid=hybrid.study(raw,c,5))
    for mode in ("census","screen","multicost"):
        rows = arms[mode] = [simulate(mode,s,True) for s in SEEDS]
        assert rows[0]==simulate(mode,SEEDS.start,False)
    return dict(cell=c,below=below,checks=raw["checks"],changed=raw["changed"],calls=len(trace),
                upper=str(f.upper(neg)),arms=arms,start=raw["start"],lock=raw["lock"])


def main():
    assert __debug__ and prospective.BATCH==16
    OUT.mkdir(exist_ok=True)
    texts,w,summary = project()
    print(summary,flush=True)
    if "--project" in sys.argv:
        return
    meta = prepare(texts,w,summary)
    lock = digest(OUT/"frozen.json")
    print(lock,meta["cases"],flush=True)
    if "--prepare" in sys.argv:
        return
    for kind,task in CASES:
        name = kind+"_"+task
        yield_to_timing()
        path = OUT/(name+".json")
        spec = meta["cases"][name]
        raw = census(kind,task,texts,w,spec,lock)
        yield_to_timing()
        if not path.exists():
            save(path,study(raw,spec))
        result = load(path)
        assert result["lock"]==lock and result["cell"]["truth_sha"]==raw["truth_sha"]
        print("completed",name,result["changed"],result["below"],flush=True)


if __name__=="__main__":
    main()
