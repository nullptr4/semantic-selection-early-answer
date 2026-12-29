"""SQLite + live local NLI, paired with screening and three complete control paths."""
from datetime import datetime
from fractions import Fraction as F
from hashlib import sha256
from math import isfinite
from random import Random
from time import perf_counter, process_time
import psutil

from . import movie_transfer as movie, prospective
from .commit_live import database
from .check_challenges import load, BASE, ROOT
from .screen import Screen
from .screen_study import CODE,DATA,save

DIR = BASE/"screen_live"
SETTINGS = ("movie_nli_children","movie_nli_suspense","food_nli_cooked","food_nli_plant",
            "flight_nli_person","flight_nli_coast")
ARMS = ("coin","pps","hybrid","screen")
FILES = sorted(set(CODE+movie.CODE+("pilot/screen_live.py","pilot/screen_live_protocol.md",
                                    "pilot/price_inputs.py")))


def sequence(tag):
    arms = list(ARMS)
    Random("screen-live-"+tag).shuffle(arms)
    return [(arms[(i+j)%4],128300+i) for i in range(4) for j in (0,1,3,2)]


def query(db,model,tau,mode,seed):
    if mode!="screen":
        return movie.query(db,model,tau,mode,seed)
    psutil.cpu_percent(None)
    cpu = process_time()
    start = perf_counter()
    rows = db.execute("""select f.k,count(*),d.description from fact f join item d on d.k=f.k
                        group by f.k order by f.k""").fetchall()
    keys,w,texts = zip(*rows)
    assert keys==tuple(range(len(rows)))
    enc = model.encode(list(texts))
    l = list(map(len,enc))
    seen = {}
    r = dict(mode=mode,seed=seed,prep=perf_counter()-start,tokens=0,padded=0,batches=0,infer=0.)
    def fetch(js):
        batch = [enc[j] for j in js]
        tic = perf_counter()
        scores = model.score(batch)
        r["infer"] += perf_counter()-tic
        r["padded"] += len(js)*max(l[j] for j in js)
        r["tokens"] += sum(l[j] for j in js)
        r["batches"] += 1
        for j,b in zip(js,scores,strict=True):
            assert isfinite(b) and j not in seen
            seen[j] = int(b>=0)
        return [seen[j] for j in js]
    ans,bill = Screen(w,l,tau).run_screen(seed,5,fetch)
    assert all(r[k]==bill[k] for k in ("tokens","padded"))
    assert len(seen)==bill["keys"] and bill["calls"]==r["batches"]
    r["reason"] = bill["reason"]
    db.execute("delete from take")
    db.executemany("insert into take values(?,?)",((j,w[j]) for j in keys if ans[j]))
    ids = [i for i, in db.execute(
        "select f.i from fact f join take t on f.k=t.k where f.ordinal<=t.m order by f.i")]
    elapsed = perf_counter()-start
    cpu = process_time()-cpu
    background = max(0.,psutil.cpu_percent(None)-100*cpu/elapsed/psutil.cpu_count())
    r.update(elapsed=elapsed,cpu=cpu,background=background,keys=len(seen),returned=len(ids))
    assert len(ids)==sum(a*b for a,b in zip(w,ans))
    return r,seen,l,w,ids,ans


def run_one(tag,db,w,facts,model,files):
    src,_,task = tag.split("_")
    path = DIR/(tag+".json")
    tmp = path.with_suffix(".partial")
    drift = path.with_suffix(".drift")
    raw = load(DATA/(tag+".json") if src=="movie" else DATA/"prospective"/(tag+".json"))
    prompts = movie.TASKS if src=="movie" else prospective.TASKS[src]
    tau = F(prospective.select(model,prompts[task]))
    y = raw["bits"]
    assert raw["weights"]==w and F(raw["tau"])==tau and sha256(bytes(y)).hexdigest()==raw["truth_sha"]
    assert model.sha==(raw["config"]["model"] if src=="movie" else raw["meta"]["graph"])
    config = dict(tag=tag,files=files,tau=str(tau),model=model.sha,truth=raw["truth_sha"])
    session = dict(config=config,warms=[],runs=[])
    if path.exists() or tmp.exists():
        session = load(path if path.exists() else tmp)
        assert session["config"]==config
        if path.exists():
            assert len(session["runs"])==16
            return
    if drift.exists():
        print("retaining drift",tag)
        return
    truth = {i for i,j in facts if y[j]}
    def measure(mode,seed):
        stamp = datetime.now().astimezone().isoformat()
        r,seen,l,weights,ids,ans = query(db,model,tau,mode,seed)
        r["end"] = datetime.now().astimezone().isoformat()
        assert l==raw["lengths"] and list(weights)==w
        changed = sum(b!=y[j] for j,b in seen.items())
        if changed:
            save(drift,dict(config=config,mode=mode,seed=seed,n=changed,start=stamp))
            return None
        assert ids==[i for i,j in facts if ans[j]]
        tp = len(truth.intersection(ids))
        assert tp==sum(a*b*c for a,b,c in zip(w,ans,y))
        den = len(ids)+len(truth)
        score = F(2*tp,den) if den else F(1)
        assert mode!="exact" or score==1
        r.update(tp=tp,positive=len(truth),score=str(score),miss=score<tau,start=stamp)
        print(tag,mode,seed,round(r["elapsed"],2),r["miss"],flush=True)
        return r
    warm = measure("exact",0)
    if warm is None:
        return
    session["warms"].append(warm)
    save(tmp,session)
    for i,(m,seed) in enumerate(sequence(tag)):
        if i<len(session["runs"]):
            old = session["runs"][i]
            assert (old["mode"],old["seed"])==(m,seed)
            continue
        result = measure(m,seed)
        if result is None:
            return
        session["runs"].append(result)
        save(tmp,session)
    tmp.replace(path)


def main():
    assert __debug__ and prospective.BATCH==16
    files = {k:sha256((ROOT/k).read_bytes()).hexdigest() for k in FILES}
    DIR.mkdir(exist_ok=True)
    model = prospective.RetailModel("nli")
    for src in ("movie","food","flight"):
        texts,w,facts = movie.project() if src=="movie" else prospective.project(src)
        assert all(facts[i][0]<facts[i+1][0] for i in range(len(facts)-1))
        db = database(texts,facts)
        try:
            for tag in SETTINGS:
                if tag.startswith(src+"_"):
                    run_one(tag,db,w,facts,model,files)
        finally:
            db.close()
    assert len(list(DIR.glob("*.json")))==6


if __name__=="__main__":
    main()
