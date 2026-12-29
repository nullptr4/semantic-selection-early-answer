"""Predeclared policy transfer. Data, labels and identifiers stay local."""
from collections import Counter
from datetime import datetime
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isfinite
from random import Random
from time import perf_counter,process_time
from zipfile import ZipFile

import psutil

from certification.commit import decide
from certification.priced import run
from . import pps, hybrid, commit_study
from .prospective import RetailModel, select, save, BATCH
from .commit_live import database, ROOT

DATA = ROOT/"pilot/data"
OUT = ROOT/"results/pilot/price/movie"
TASKS = {
    "children":("19/20","This movie is suitable for children and families.",
                "This movie is intended for a mature adult audience."),
    "suspense":("9/10","This movie features suspense, mystery or danger.",
                "This movie tells a lighthearted or romantic story.")}
ARMS = ("density","coin","pps","hybrid")
CODE = ("pilot/movie_transfer.py","pilot/movie_protocol.md","pilot/pps.py","pilot/hybrid.py",
        "pilot/commit_live.py","pilot/prospective.py","pilot/retail_cpu.py","pilot/join_cpu.py",
        "pilot/commit_study.py","certification/commit.py","certification/packing.py",
        "certification/priced.py","certification/fanout.py")


def project():
    path = DATA/"ml-1m.zip"
    assert sha256(path.read_bytes()).hexdigest()=="a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
    with ZipFile(path) as z:
        titles = {}
        for line in z.open("ml-1m/movies.dat"):
            mid,title,genres = line.decode("latin1").strip().split("::")
            assert int(mid) not in titles
            titles[int(mid)] = title+". "+genres.replace("|",", ")+"."
        ids = [int(row.split(b"::",2)[1]) for row in z.open("ml-1m/ratings.dat")]
    count = Counter(ids)
    keys = sorted(count)
    assert len(ids)==1000209 and len(keys)==3706
    mapping = {k:j for j,k in enumerate(keys)}
    return [titles[k] for k in keys],[count[k] for k in keys],[(i,mapping[k]) for i,k in enumerate(ids)]


def reference(tag,texts,w,model,config):
    path = DATA/("movie_"+tag+".json")
    if not path.exists():
        enc = model.encode(texts)
        lengths = list(map(len,enc))
        order = sorted(range(len(w)),key=lengths.__getitem__)
        bits = [None]*len(w)
        for start in range(0,len(w),BATCH):
            js = order[start:start+BATCH]
            scores = model.score([enc[j] for j in js])
            for j,value in zip(js,scores,strict=True):
                assert isfinite(value)
                bits[j] = int(value>=0)
        save(path,dict(config=config,bits=bits,weights=w,lengths=lengths,tau=config["tau"],
                       truth_sha=sha256(bytes(bits)).hexdigest()))
    r = json.loads(path.read_bytes())
    assert r["config"]==config and r["weights"]==w and sha256(bytes(r["bits"])).hexdigest()==r["truth_sha"]
    return r


def query(db,model,tau,mode,seed):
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
    if mode in ("exact","density"):
        ans,_,_ = run(w,l,tau,BATCH,mode,fetch)
    elif mode=="coin":
        ans = decide(w,l,tau,BATCH,fetch).answer(seed)
    else:
        order = sorted(keys,key=lambda j:(F(l[j],w[j]),-w[j]))
        if mode=="pps":
            ans,bill = pps.run(w,l,tau,order,seed,fetch)
        else:
            assert mode=="hybrid"
            ans,bill = hybrid.execute(w,l,tau,order,seed,5,fetch)
        assert all(r[k]==bill[k] for k in ("tokens","padded")) and len(seen)==bill["keys"]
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


def one(tag,db,texts,w,facts,model,tau):
    path = OUT/(tag+".json")
    tmp = path.with_suffix(".partial")
    config = dict(tag=tag,tau=str(tau),model=model.sha,
                  projection=sha256(json.dumps([texts,w]).encode()).hexdigest(),
                  files={k:sha256((ROOT/k).read_bytes()).hexdigest() for k in CODE})
    ref = reference(tag,texts,w,model,config)
    if path.exists() or tmp.exists():
        session = json.loads((path if path.exists() else tmp).read_bytes())
        assert session["config"]==config and session["cell"]["truth_sha"]==ref["truth_sha"]
        if path.exists():
            assert len(session["runs"])==16
            return
    else:
        cell = commit_study.cell(ref)
        session = dict(config=config,cell=cell,pps=pps.study(ref,cell),
                       hybrid=hybrid.study(ref,cell,5),warms=[],runs=[])
        save(tmp,session)
    y = ref["bits"]
    truth = {i for i,k in facts if y[k]}
    costs = session["cell"]["prices"]
    def measure(mode,seed):
        stamp = datetime.now().astimezone().isoformat()
        r,seen,l,weights,ids,ans = query(db,model,tau,mode,seed)
        assert l==ref["lengths"] and list(weights)==w
        drift = sum(b!=y[j] for j,b in seen.items())
        if drift:
            save(path.with_suffix(".drift"),dict(config=config,mode=mode,n=drift,seed=seed))
            raise RuntimeError("predicate drift on "+tag)
        if mode in costs:
            assert all(costs[mode][k]==r[k] for k in ("keys","tokens","padded"))
        if mode=="hybrid":
            assert 100*r["padded"]<=105*costs["density"]["padded"]
        assert len(set(ids))==len(ids)
        tp = len(truth.intersection(ids))
        assert tp==sum(a*b*c for a,b,c in zip(w,ans,y))
        den = len(ids)+len(truth)
        score = F(2*tp,den) if den else F(1)
        assert mode!="exact" or score==1
        assert mode!="density" or score>=tau
        r.update(tp=tp,positive=len(truth),score=str(score),miss=score<tau,start=stamp)
        print(tag,mode,seed,round(r["elapsed"],2),r["miss"],flush=True)
        return r
    session["warms"].append(measure("exact",0))
    save(tmp,session)
    arms = list(ARMS)
    Random("movie-"+tag).shuffle(arms)
    for i in range(4):
        for k,j in enumerate((0,1,3,2)):
            mode = arms[(i+j)%4]
            pos = 4*i+k
            if pos<len(session["runs"]):
                old = session["runs"][pos]
                assert old["mode"]==mode and old["seed"]==98200+i
                continue
            session["runs"].append(measure(mode,98200+i))
            save(tmp,session)
    tmp.replace(path)


if __name__=="__main__":
    assert __debug__ and BATCH==16
    OUT.mkdir(parents=True,exist_ok=True)
    texts,w,facts = project()
    print(len(texts),len(set(texts)),sum(w),flush=True)
    db = database(texts,facts)
    for kind in ("vector","nli"):
        model = RetailModel(kind)
        for task,prompt in TASKS.items():
            one(kind+"_"+task,db,texts,w,facts,model,F(select(model,prompt)))
    db.close()

