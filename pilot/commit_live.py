"""Timed SQLite join execution on two public sources. See commit_live_protocol.md."""
from collections import Counter
from datetime import datetime
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isfinite
from random import Random
import sqlite3
from time import perf_counter, process_time
import psutil

from certification.commit import decide
from certification.priced import run
from .prospective import HERE, TASKS, select, project, RetailModel, BATCH, save
from .commit_study import ROOT, OUT

LIVE = OUT/"live"
ARMS = ("fanout","density","split","coin")
CODE = ("pilot/commit_live.py","pilot/commit_live_protocol.md","pilot/commit_study.py",
        "pilot/prospective.py","pilot/prospective_protocol.md","pilot/retail_cpu.py",
        "pilot/join_cpu.py","certification/commit.py","certification/priced.py",
        "certification/packing.py","certification/fanout.py")


def order(tag,i):
    a = list(ARMS)
    Random("order-"+tag).shuffle(a)
    return [a[(i+j)%4] for j in (0,1,3,2)]


def database(texts,facts):
    db = sqlite3.connect(":memory:")
    db.executescript("""create table item(k integer primary key, description text);
        create table fact(i integer primary key, k integer, ordinal integer);
        create table take(k integer primary key, m integer);""")
    db.executemany("insert into item values (?,?)",enumerate(texts))
    count = Counter()
    def rows():
        for i,k in facts:
            count[k] += 1
            yield i,k,count[k]
    db.executemany("insert into fact values(?,?,?)",rows())
    db.execute("create index grouped on fact(k,ordinal)")
    db.commit()
    return db


def query(db,model,target,mode,seed):
    psutil.cpu_percent(None)
    cpu = process_time()
    start = perf_counter()
    rows = db.execute("""select f.k,count(*),d.description from fact f join item d on d.k=f.k
                        group by f.k order by f.k""").fetchall()
    keys,w,texts = zip(*rows)
    assert keys==tuple(range(len(rows)))
    enc = model.encode(list(texts))
    lengths = list(map(len,enc))
    prep = perf_counter()-start
    seen = {}
    counters = dict(tokens=0,padded=0,batches=0,infer=0.)
    def read(js):
        items = [enc[j] for j in js]
        tic = perf_counter()
        scores = model.score(items)
        counters["infer"] += perf_counter()-tic
        counters["tokens"] += sum(lengths[j] for j in js)
        counters["padded"] += len(js)*max(lengths[j] for j in js)
        counters["batches"] += 1
        for j,v in zip(js,scores,strict=True):
            assert isfinite(v) and j not in seen
            seen[j] = int(v>=0)
        return [seen[j] for j in js]
    if mode in ("coin","split"):
        result = decide(w,lengths,target,BATCH,read,mode=mode)
        if result.kind=="split":
            t,g = result.t,result.g
            def take(j):
                if j in result.observed:
                    return w[j]*result.observed[j]
                m = t*w[j]//(2*t+g)
                return min((m,m+1),key=lambda z:max(t*z,t*w[j]-(t+g)*z))
            amounts = [take(j) for j in keys]
        else:
            amounts = [v*a for v,a in zip(w,result.answer(seed))]
    else:
        answers,_,_ = run(w,lengths,target,BATCH,mode,read)
        amounts = [v*a for v,a in zip(w,answers)]
    db.execute("delete from take")
    db.executemany("insert into take values(?,?)",((j,v) for j,v in enumerate(amounts) if v))
    identifiers = [i for i, in db.execute(
        "select f.i from fact f join take t on f.k=t.k where f.ordinal<=t.m order by f.i")]
    elapsed = perf_counter()-start
    cpu = process_time()-cpu
    background = max(0.,psutil.cpu_percent(None)-100*cpu/elapsed/psutil.cpu_count())
    counters.update(elapsed=elapsed,cpu=cpu,background=background,prep=prep,mode=mode,
                    seed=seed,keys=len(seen),returned=len(identifiers))
    return counters,seen,lengths,w,identifiers,amounts


def time_cell(source,name,model,db,facts,report,projection):
    tag = source+"_"+name
    ref = json.loads((HERE/(tag+".json")).read_bytes())
    y = ref["bits"]
    meta = ref["meta"]
    assert meta["projection"]==projection and model.sha==meta["graph"]
    assert sha256(bytes(y)).hexdigest()==ref["truth_sha"]==report["truth_sha"]
    target = F(select(model,TASKS[source][name.split("_")[1]]))
    assert F(ref["tau"])==target
    truth = {i for i,k in facts if y[k]}
    path = LIVE/(tag+".json")
    partial = path.with_suffix(".partial")
    config = dict(tag=tag,truth_sha=ref["truth_sha"],model=model.sha,projection=projection,
                  files={k:sha256((ROOT/k).read_bytes()).hexdigest() for k in CODE},
                  width=BATCH,threads=4,tau=str(target))
    session = dict(config=config,runs=[],warms=[])
    if path.exists() or partial.exists():
        session = json.loads((path if path.exists() else partial).read_bytes())
        assert session["config"]==config
    if path.exists():
        assert len(session["runs"])==16
        return

    def measure(mode,seed):
        stamp = datetime.now().astimezone().isoformat()
        r,seen,lens,w,ids,amounts = query(db,model,target,mode,seed)
        r["start"] = stamp
        assert lens==ref["lengths"] and list(w)==ref["weights"]
        drift = [j for j,b in seen.items() if b!=y[j]]
        if drift:
            save(path.with_suffix(".drift"),dict(config=config,mode=mode,n=len(drift),seed=seed))
            raise RuntimeError("predicate drift on "+tag)
        if mode in report["prices"]:
            for k in ("tokens","padded","keys"):
                assert r[k]==report["prices"][mode][k]
        assert len(ids)==len(set(ids))==sum(amounts)
        tp = len(truth.intersection(ids))
        assert tp==sum(a*b for a,b in zip(amounts,y))
        den = len(ids)+len(truth)
        score = F(2*tp,den) if den else F(1)
        assert mode=="coin" or score>=target
        assert mode!="exact" or score==1
        r.update(tp=tp,positive=len(truth),score=str(score),miss=score<target)
        print(tag,mode,seed,round(r["elapsed"],2),r["miss"],flush=True)
        return r

    session["warms"].append(measure("exact",0))
    save(partial,session)
    for i in range(4):
        for k,mode in enumerate(order(tag,i)):
            pos = i*4+k
            if pos<len(session["runs"]):
                old = session["runs"][pos]
                assert old["mode"]==mode and old["seed"]==72100+i
                continue
            session["runs"].append(measure(mode,72100+i))
            save(partial,session)
    partial.replace(path)


def main():
    assert __debug__
    LIVE.mkdir(parents=True,exist_ok=True)
    for source in TASKS:
        reports = json.loads((OUT/(source+".json")).read_bytes())["cells"]
        texts,w,facts = project(source)
        projection = sha256(json.dumps([texts,w]).encode()).hexdigest()
        db = database(texts,facts)
        for kind in ("vector","nli"):
            model = RetailModel(kind)
            for task in TASKS[source]:
                key = kind+"_"+task
                time_cell(source,key,model,db,facts,reports[key],projection)
        db.close()


if __name__=="__main__":
    main()
