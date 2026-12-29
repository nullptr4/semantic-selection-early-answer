"""Cross-check each completed live timing against offline decisions and charges."""
from fractions import Fraction as F
from datetime import datetime
from hashlib import sha256
from statistics import median
import sys
from certification.commit import decide
from certification.priced import run
from . import hybrid, pps
from .window import Window
from .window_live import DIR,reference,SETTINGS,ARMS,sequence,load,save
from .check_challenges import hashes,OUT


def replay(x,tau,m,seed):
    w,l,y = (x[k] for k in ("weights","lengths","bits"))
    keys = set()
    counts = dict(tokens=0,padded=0,batches=0)
    def read(js):
        assert 0<len(js)<=16 and not keys.intersection(js) and len(set(js))==len(js)
        keys.update(js)
        counts["tokens"] += sum(l[j] for j in js)
        counts["padded"] += len(js)*max(l[j] for j in js)
        counts["batches"] += 1
        return [y[j] for j in js]
    if m=="exact":
        ans,_,_ = run(w,l,tau,16,m,read)
    elif m=="coin":
        ans = decide(w,l,tau,16,read).answer(seed)
    elif m in ("credit","carry"):
        ans,r = Window(w,l,tau).execute(m,seed,read)
        counts["reason"] = r["reason"]
    else:
        order = sorted(range(len(w)),key=lambda j:(F(l[j],w[j]),-w[j]))
        if m=="hybrid":
            ans,r = hybrid.execute(w,l,tau,order,seed,5,read)
        else:
            assert m=="pps"
            ans,r = pps.run(w,l,tau,order,seed,read)
        counts["reason"] = r["reason"]
    counts.update(keys=len(keys),returned=sum(a*b for a,b in zip(w,ans)),
                  positive=sum(a*b for a,b in zip(w,y)),tp=sum(a*b*c for a,b,c in zip(w,y,ans)))
    return counts


def audit(tag,s):
    cfg = s["config"]
    hashes(cfg["files"])
    raw = reference(tag)
    tau = F(cfg["tau"])
    assert cfg["tag"]==tag and F(raw["tau"])==tau
    assert sha256(bytes(raw["bits"])).hexdigest()==cfg["truth"]
    runs = s["runs"]
    assert [(r["mode"],r["seed"]) for r in runs]==sequence(tag)[:len(runs)]
    assert s["warms"] and all(r["mode"]=="exact" and r["score"]=="1" for r in s["warms"])
    for r in s["warms"]+runs:
        counts = replay(raw,tau,r["mode"],r["seed"])
        assert all(r[k]==v for k,v in counts.items())
        den = r["returned"]+r["positive"]
        score = F(2*r["tp"],den) if den else F(1)
        assert F(r["score"])==score and r["miss"]==(score<tau)
        assert r["cpu"]>0 and r["elapsed"]>=r["infer"]>0 and r["background"]>=0
        assert datetime.fromisoformat(r["start"])<=datetime.fromisoformat(r["end"])
    if len(runs)!=16:
        return {"completed":len(runs)}
    rounds = [{r["mode"]:r for r in runs[4*i:4*i+4]} for i in range(4)]
    assert all(100*g[a]["padded"]<=105*g["coin"]["padded"] for g in rounds for a in ("credit","carry"))
    out = {}
    for m in ARMS:
        rows = [g[m] for g in rounds]
        ratios = [g["carry"]["elapsed"]/g[m]["elapsed"] for g in rounds]
        out[m] = dict(time=median(r["elapsed"] for r in rows),carry_ratio=median(ratios),
                      round_ratios=ratios,cpu_ratio=median(g["carry"]["cpu"]/g[m]["cpu"] for g in rounds),
                      calls_ratio=median(g["carry"]["batches"]/g[m]["batches"] for g in rounds),
                      bill_ratio=median(g["carry"]["padded"]/g[m]["padded"] for g in rounds),
                      misses=sum(r["miss"] for r in rows),background_flags=sum(r["background"]>5 for r in rows))
    return out


def main(partial):
    assert __debug__
    rows = {}
    for tag in SETTINGS:
        path = DIR/(tag+".json")
        if not path.exists() and partial:
            path = path.with_suffix(".partial")
            if not path.exists():
                continue
        rows[tag] = audit(tag,load(path))
        print(tag,{k:round(v["carry_ratio"],4) if isinstance(v,dict) else v for k,v in rows[tag].items()})
    if not partial:
        assert all(set(r)==set(ARMS) for r in rows.values())
        assert not list(DIR.glob("*.drift")) and not list(DIR.glob("*.partial"))
        dst = OUT/"window_live.json"
        if dst.exists():
            assert load(dst)==rows
        else:
            save(dst,rows)


if __name__=="__main__":
    main("--partial" in sys.argv)


