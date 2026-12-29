"""Fill the entire missing block in the closed comparison, with the original methods."""
from fractions import Fraction
from hashlib import sha256
from statistics import mean
from . import pps, hybrid
from .service_study import snapshots, BASE, ROOT, AUDIT, load, save

DIR = BASE/"revision_replay"
FILES = ["pilot/"+name for name in ("revision_replay.py","revision_protocol.md","pps.py",
         "hybrid.py","service_study.py","check_window_counts.py")]


def main():
    assert __debug__
    DIR.mkdir(exist_ok=True)
    hashes = {name:sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES}
    rows = load(ROOT/"coordination/closed_counts.json")["prior"]
    bands = load(AUDIT/"service_floor.json")["groups"]["prior"]["cells"]
    pending = set()
    for tag,c,x,old,_ in snapshots("prior"):
        if old is not None:
            assert set(("pps","hybrid")) <= rows[tag].keys()
            continue
        assert "pps" not in rows[tag] and "hybrid" not in rows[tag]
        pending.add(tag)
        out = DIR/(tag+".json")
        assert sha256(bytes(x["bits"])).hexdigest()==c["truth_sha"]
        config = dict(files=hashes,truth=c["truth_sha"],setting=tag,tau=c["tau"])
        data = dict(x,tau=c["tau"],truth_sha=c["truth_sha"])
        if out.exists():
            result=load(out)
            assert result["config"]==config
        else:
            result=dict(config=config,pps=pps.study(data,c),hybrid=hybrid.study(data,c,5))
        for arm,stats in (("pps",pps.summarize(result["pps"],c)),
                          ("hybrid",hybrid.summarize(result["hybrid"],c,5,result["pps"]))):
            runs=result[arm]
            assert len(runs)==64
            misses=sum(2*r["tp"]<Fraction(c["tau"])*(r["tp"]+r["fp"]+c["positives"]) for r in runs)
            cost=mean(r["padded"] for r in runs)
            assert stats["misses"]==misses and stats["padded_vs_density"]==cost/c["prices"]["density"]["padded"]
            rows[tag][arm]=dict(padded=cost,misses=misses,ratio=stats["padded_vs_density"])
        if not out.exists():
            save(out,result)
        print(tag,*(f"{k} {rows[tag][k]['ratio']:.4f}" for k in ("carry","pps","hybrid")),flush=True)
    assert len(pending)==56 and len(rows)==68 and pending=={p.stem for p in DIR.glob("*.json")}
    def stratum(k):
        g=bands[k]["geometry"]
        return "band" if g["in_band"] else "below" if Fraction(g["theta"])<Fraction(g["gamma"]) else "above"
    def source(k):
        a=k.split("_")[0]
        return "news" if a in ("news","hold","third") else a
    def summary(z):
        return {a:dict(n=len(z),price=mean(r[a]["ratio"] for r in z),
                misses=sum(r[a]["misses"] for r in z),
                wins=sum(r["carry"]["padded"]<r[a]["padded"] for r in z),
                mean_ratio=mean(r["carry"]["padded"]/r[a]["padded"] for r in z),
                pooled=sum(r["carry"]["padded"] for r in z)/sum(r[a]["padded"] for r in z))
                for a in ("coin","credit","carry","pps","hybrid")}
    tables={"all":summary(list(rows.values()))}
    for group in (stratum,source):
        for key in sorted(set(map(group,rows))):
            tables[key]=summary([r for k,r in rows.items() if group(k)==key])
    assert tables["band"]["pps"]["n"]==22
    report=dict(cells=rows,groups=tables)
    dst=AUDIT/"revision_replay.json"
    if dst.exists():
        assert load(dst)==report
    else:
        save(dst,report)
    print("Verified",len(pending),"additional settings",flush=True)


if __name__=="__main__":
    main()

