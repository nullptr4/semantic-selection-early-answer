"""Independent timing block with Hybrid. Original window_live outputs stay read-only."""
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from random import Random
from statistics import median
from unittest.mock import patch
import sys
from . import window_live as live
from .check_window_live import replay, hashes, OUT
from .service_study import BASE, ROOT, load, save

DIR = BASE/"revision_live"
ARMS = ("coin","pps","hybrid","carry")
FILES = sorted(set(live.FILES+["pilot/"+f for f in ("revision_live.py","revision_protocol.md",
               "window_live.py","check_window_live.py","hybrid.py","pps.py","movie_transfer.py")]))


def sequence(tag):
    arms = list(ARMS)
    Random("revision-live-"+tag).shuffle(arms)
    return [(arms[(i+j)%4],139000+i) for i in range(4) for j in (0,1,3,2)]


def verify(tag):
    s=load(DIR/(tag+".json"))
    cfg=s["config"]
    hashes(cfg["files"])
    assert sorted(cfg["files"])==FILES
    raw=live.reference(tag)
    assert cfg["tag"]==tag and sha256(bytes(raw["bits"])).hexdigest()==cfg["truth"]
    tau=Fraction(cfg["tau"])
    assert tau==Fraction(raw["tau"])
    assert s["warms"] and all(r["mode"]=="exact" and r["score"]=="1" for r in s["warms"])
    assert [(r["mode"],r["seed"]) for r in s["runs"]]==sequence(tag)
    for r in s["warms"]+s["runs"]:
        expected=replay(raw,tau,r["mode"],r["seed"])
        assert all(r[k]==v for k,v in expected.items()), (tag,r["seed"],r["mode"])
        denom=r["positive"]+r["returned"]
        score=Fraction(2*r["tp"],denom) if denom else Fraction(1)
        assert score==Fraction(r["score"]) and (score<tau)==r["miss"]
        assert r["elapsed"]>=r["infer"]>0 and r["cpu"]>0 and r["background"]>=0
        assert datetime.fromisoformat(r["start"])<=datetime.fromisoformat(r["end"])
    rounds=[{r["mode"]:r for r in s["runs"] if r["seed"]==seed} for seed in range(139000,139004)]
    assert all(100*g["carry"]["padded"]<=105*g["coin"]["padded"] for g in rounds)
    result={}
    for mode in ARMS:
        rows=[g[mode] for g in rounds]
        result[mode]=dict(median_seconds=median(r["elapsed"] for r in rows),
            total_seconds=sum(r["elapsed"] for r in rows),misses=sum(r["miss"] for r in rows),
            flags=sum(r["background"]>5 for r in rows),
            wins=sum(g["carry"]["elapsed"]<g[mode]["elapsed"] for g in rounds),
            ratios={k:median(g["carry"][k]/g[mode][k] for g in rounds)
                    for k in ("elapsed","padded","batches","cpu")})
    return result


def check():
    assert not list(DIR.glob("*.partial")) and not list(DIR.glob("*.drift"))
    results={tag:verify(tag) for tag in live.SETTINGS}
    assert len(results)==10
    path=OUT/"revision_live.json"
    if path.exists():
        assert load(path)==results
    else:
        save(path,results)
    for mode in ARMS:
        rows=[z[mode] for z in results.values()]
        print(mode, {k:sum(z[k] for z in rows) for k in ("total_seconds","misses","flags","wins")},
              "paired median wins",sum(z["ratios"]["elapsed"]<1 for z in rows))


if __name__=="__main__":
    assert __debug__
    if "--check" not in sys.argv:
        with patch.multiple(live,DIR=DIR,ARMS=ARMS,FILES=FILES,sequence=sequence):
            live.main()
    check()

