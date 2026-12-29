"""Independent count audit of R56. Does not invoke an executor, a model or LaTeX."""
from collections import Counter
from datetime import datetime
from fractions import Fraction as F
from hashlib import sha256
from math import isclose
from statistics import mean, median
import json
import sys
from pilot.check_window_counts import ROOT, BASE, AUDIT, load, references

HERE = ROOT/"coordination"
METHODS = ("coin","credit","carry","pps","hybrid")


def compare(a,b):
    assert a.keys()==b.keys(),(a.keys(),b.keys())
    for k,x in a.items():
        if isinstance(x,dict):
            compare(x,b[k])
        elif isinstance(x,float):
            assert isclose(x,b[k],abs_tol=1e-12,rel_tol=1e-12),(k,x,b[k])
        else:
            assert x==b[k],(k,x,b[k])


def budgets(service):
    result={}
    for name,cuts in (("revision_budget",range(10,71,10)),("client_contracts",(80,90,100,110,125))):
        log=load(AUDIT/(name+".json"))
        assert all(sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in log["files"].items())
        events=[]
        for group,block in log["groups"].items():
            ref=service[group]["cells"]
            assert block["cells"].keys()==ref.keys()
            for tag,c in block["cells"].items():
                assert c["commit"]==ref[tag]["commit"]
                floor=F(ref[tag]["geometry"]["floor"])
                assert set(map(int,c["cuts"]))==set(cuts)
                for percent in cuts:
                    t=c["cuts"][str(percent)]
                    assert t["budget"]==c["census"]*percent//100
                    assert (t["reason"]=="root")== (t["budget"]<floor)
                    assert t["served"]==(c["commit"]<=t["budget"])
                    assert 0<=t["price"]<=t["base"]<=t["budget"]
                    assert 0<=t["calls"]<=t["base_calls"]
                    if t["served"]:
                        assert t["price"]==t["base"]==c["commit"] and t["calls"]==t["base_calls"]
                    elif t["reason"]=="batch":
                        assert t["price"]==t["base"]
                    elif t["reason"]=="root":
                        assert t["price"]==0 and t["calls"]==0
                    else:
                        assert t["reason"] in ("prefix","continuation")
                    events.append(dict(t,group=group,tag=tag,pct=percent,saved=t["base"]-t["price"]))
        assert len(events)==76*len(cuts)
        def report(rows):
            failed=[r for r in rows if not r["served"]]
            total=sum(r["base"] for r in rows)
            rejected=sum(r["base"] for r in failed)
            saved=sum(r["saved"] for r in rows)
            return dict(n=len(rows),served=len(rows)-len(failed),free=sum(not r["calls"] for r in failed),
                improved=sum(r["saved"]>0 for r in failed),base=total,rejected_base=rejected,saved=saved,
                reduction=saved/total,rejected_reduction=saved/rejected if rejected else None,
                calls_saved=sum(r["base_calls"]-r["calls"] for r in rows),
                reasons=dict(Counter(r["reason"] for r in failed)),
                by_reason={key:sum(r["saved"] for r in failed if r["reason"]==key)
                           for key in ("root","prefix","continuation","batch")})
        result[name]={"all":report(events)}
        for field,keys in (("group",log["groups"]),("pct",cuts)):
            for k in keys:
                aggregate=report([e for e in events if e[field]==k])
                result[name][str(k)]=aggregate
                if field=="group":
                    src=log["groups"][k]["all"]
                    assert src["paid_base"]==aggregate["base"]
                    assert aggregate["served"]==src["n"]-src["rejected"]
                    for metric in ("n","improved","free","saved","calls_saved","reasons","rejected_base"):
                        assert aggregate[metric]==src[metric]
        print(name,result[name]["all"])
    return result


def replays(service):
    old=load(HERE/"closed_counts.json")["prior"]
    revised=load(AUDIT/"revision_replay.json")
    new=revised["cells"]
    assert new.keys()==old.keys()==service["prior"]["cells"].keys()
    for tag,arms in old.items():
        for a,r in arms.items():
            assert new[tag][a]==r
    groups={"all":[]}
    cost={}
    fixed=load(BASE/"price/hybrid.json")
    for tag,c,original,_ in references("prior"):
        row=new[tag]
        src=tag.split("_")[0]
        g=service["prior"]["cells"][tag]["geometry"]
        band="band" if g["in_band"] else ("below" if F(g["theta"])<F(g["gamma"]) else "above")
        source="news" if src in ("news","hold","third") else src
        for key in ("all",source,band):
            groups.setdefault(key,[]).append(tag)
        if original is None:
            d=load(BASE/"revision_replay"/(tag+".json"))
            assert d["config"]["truth"]==c["truth_sha"] and d["config"]["setting"]==tag
            assert all(sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in d["config"]["files"].items())
            arms={"pps":d["pps"],"hybrid":d["hybrid"]}
        else:
            h=load(BASE/"price/movie"/(tag[6:]+".json"))["hybrid"] if src=="movie" else fixed[tag+"_5"]["runs"]
            arms={"pps":original,"hybrid":h}
        win=load(BASE/"window"/(tag+".json"))["result"]
        assert win["truth"]==c["truth_sha"] and win["base"]==row["coin"]["padded"]
        arms.update({a:win["runs"][a] for a in ("carry","credit")})
        density=c["prices"]["density"]["padded"]
        cost[tag]={}
        for a,records in arms.items():
            start={"pps":95200,"hybrid":96300}.get(a,134600)
            assert [x["seed"] for x in records]==list(range(start,start+64))
            misses=0
            for x in records:
                assert 0<=x["tp"]<=c["positives"] and 0<=x["fp"]<=c["rows"]-c["positives"]
                assert 0<x["tokens"]<=x["padded"]
                misses+=2*x["tp"]<F(c["tau"])*(x["tp"]+x["fp"]+c["positives"])
                if a=="hybrid":
                    assert 100*x["padded"]<=105*x["shadow"]<=105*density
                if a in ("carry","credit"):
                    assert 100*x["padded"]<=105*win["base"]
            price=mean(r["padded"] for r in records)
            assert misses==row[a]["misses"] and price==row[a]["padded"]
            assert price/density==row[a]["ratio"]
            cost[tag][a]=dict(over_commit=sum(100*r["padded"]>105*win["base"] for r in records),
                peak=max(r["padded"] for r in records)/win["base"],over_density=sum(r["padded"]>density for r in records))
    assert len(groups["all"])==len(set(groups["all"]))==68
    assert len(groups["band"])==22 and len(set(groups["band"]) & set(groups["news"]))==21
    def summarize(tags,a):
        x=[new[t]["carry"]["padded"] for t in tags]
        y=[new[t][a]["padded"] for t in tags]
        return dict(n=len(tags),price=mean(new[t][a]["ratio"] for t in tags),
            misses=sum(new[t][a]["misses"] for t in tags),mean_ratio=mean(i/j for i,j in zip(x,y)),
            pooled=sum(x)/sum(y),wins=sum(i<j for i,j in zip(x,y)))
    report={k:{a:summarize(tags,a) for a in METHODS} for k,tags in groups.items()}
    compare(report,revised["groups"])
    cap={a:dict(over_commit=sum(r[a]["over_commit"] for r in cost.values()),
                settings=sum(r[a]["over_commit"]>0 for r in cost.values()),
                over_density=sum(r[a]["over_density"] for r in cost.values()),
                peak=max(r[a]["peak"] for r in cost.values())) for a in arms}
    print("Pathwise price contrasts to 1.05 Commit",cap)
    return dict(groups=report,cap=cap)



def live():
    base=BASE/"revision_live"
    summary=load(AUDIT/"revision_live.json")
    assert not list(base.glob("*.partial")) and not list(base.glob("*.drift"))
    assert sorted(p.stem for p in base.glob("*.json"))==sorted(summary) and len(summary)==10
    totals=[]
    arms=("carry","hybrid","coin","pps")
    seeds=range(139000,139004)
    for tag,stats in summary.items():
        session=load(base/(tag+".json"))
        rows=session["runs"]
        assert len(rows)==16
        assert all(sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in session["config"]["files"].items())
        pairs={(r["mode"],r["seed"]):r for r in rows}
        assert len(pairs)==16
        order=[[r["mode"] for r in rows if r["seed"]==i] for i in seeds]
        assert all(sorted(pos)==sorted(arms) for pos in zip(*order))
        assert len({(u,v) for row in order for u,v in zip(row,row[1:])})==12
        for r in rows:
            denom=r["positive"]+r["returned"]
            score=F(2*r["tp"],denom) if denom else F(1)
            assert F(r["score"])==score and r["miss"]==(score<F(session["config"]["tau"]))
        for a in arms:
            seq=[pairs[a,i] for i in seeds]
            expected=dict(total_seconds=sum(r["elapsed"] for r in seq),median_seconds=median(r["elapsed"] for r in seq),
                wins=sum(pairs["carry",i]["elapsed"]<pairs[a,i]["elapsed"] for i in seeds),
                misses=sum(r["miss"] for r in seq),flags=sum(r["background"]>5 for r in seq),
                ratios={k:median(pairs["carry",i][k]/pairs[a,i][k] for i in seeds)
                        for k in ("elapsed","padded","batches","cpu")})
            compare(expected,stats[a])
        totals.extend(rows)
    assert len(totals)==160
    result=dict(first=min(r["start"] for r in totals),last=max(r["end"] for r in totals),
                max_clock_gap=max(abs((datetime.fromisoformat(r["end"])-datetime.fromisoformat(r["start"])).total_seconds()
                                      -r["elapsed"]) for r in totals))
    for a in arms:
        cells=[v[a] for v in summary.values()]
        result[a]={k:sum(r[k] for r in cells) for k in ("total_seconds","wins","flags","misses")}
        result[a]["setting_wins"]=sum(r["ratios"]["elapsed"]<1 for r in cells)
    print("Independent timing verification",result)
    return result


if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in ([],["--counts"])
    service=load(AUDIT/"service_floor.json")["groups"]
    result={"budgets":budgets(service),"replay":replays(service)}
    suffix="_counts"
    if sys.argv[1:]==[]:
        result["live"]=live()
        suffix=""
    file=HERE/("revision_verified"+suffix+".json")
    if file.exists():
        assert load(file)==result
    else:
        file.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    print(file.name,sha256(file.read_bytes()).hexdigest())

