"""Recount paired price and release contrasts using only aggregate results."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"results/pilot"
AUDIT = BASE/"challenge_audit"
ARMS = ("plain","credit","carry")


def load(path):
    return json.loads(path.read_bytes())


def references(group):
    if group!="prior":
        folder = BASE/("moma" if group=="moma" else "decoder_transfer")
        for p in sorted(folder.glob("*.json")):
            if p.stem=="frozen":
                continue
            x = load(p)
            yield group+"_"+p.stem,x["cell"],x.get("arms",x)["pps"],x.get("arms",{}).get("screen")
        return
    pairs = load(BASE/"price/pps.json")
    for src in ("flight","food","sakila","news","hold","third","citation"):
        for k,c in load(BASE/"price/commit"/(src+".json"))["cells"].items():
            tag = src+"_"+k
            yield tag,c,pairs.get(tag,{}).get("runs"),None
    for p in sorted((BASE/"price/movie").glob("*.json")):
        x = load(p)
        yield "movie_"+p.stem,x["cell"],x["pps"],None


def recount(group):
    x = load(AUDIT/("window_"+group+".json"))
    table = {}
    for tag,c,pps,screen in references(group):
        raw = load(BASE/"window"/(tag+".json"))
        for path,digest in raw["files"].items():
            assert sha256((ROOT/path).read_bytes()).hexdigest()==digest
        r = raw["result"]
        assert tag not in table and r["truth"]==c["truth_sha"]
        assert r["base"]==c["prices"]["coin"]["padded"]
        tau = F(c["tau"])
        pos = c["positives"]
        if screen is None:
            screen = load(BASE/"screen"/(tag+".json"))["result"]["runs"]["five"]
        assert len(screen)==64 and (pps is None or len(pps)==64)
        value = {}
        for arm in ARMS:
            z = r["runs"][arm]
            assert [q["seed"] for q in z]==list(range(134600,134664))
            d = x["cells"][tag][arm]
            for q in z:
                assert 0<=q["tp"]<=pos and 0<=q["fp"]<=c["rows"]-pos
                assert q["miss"]==int(2*q["tp"]<tau*(pos+q["tp"]+q["fp"]))
                assert 0<q["tokens"]<=q["padded"]<=r["base"]+r["minimum"]//20
                assert 0<=q["external"]<=r["minimum"]//20 and q["slots"]<=r["m"]
                if q["reason"] not in ("whole","coin"):
                    assert q["reason"]=="sample" or (arm=="carry" and q["reason"] in ("repair","shadow"))
                    assert q["slots"]>0 and q["tp"]==pos and q["negatives"]>=q["target"]
                    assert q["fp"]+pos+q["negatives"]==c["rows"]
                    assert arm!="plain" or q["target"]==0
            value[arm] = sum(q["padded"] for q in z)
            assert d["stops"]==Counter(q["reason"] for q in z)
            assert d["misses"]==sum(q["miss"] for q in z)
            assert d["over"]==sum(q["padded"]>r["base"] for q in z)
            assert d["commit"]==value[arm]/(64*r["base"])
            assert d["screen"]==value[arm]/sum(q["padded"] for q in screen)
            assert d["pps"]==(value[arm]/sum(q["padded"] for q in pps) if pps else None)
        paired = list(zip(*(r["runs"][a] for a in ARMS),strict=True))
        for a,b,d in paired:
            if a["reason"]=="sample":
                assert b["reason"]=="sample" and b["slots"]<=a["slots"]
            if b["reason"]=="sample":
                assert b==d
            else:
                assert b["slots"]==d["slots"] and b["target"]==d["target"]
        table[tag] = dict(credit_minus_plain=(value["credit"]-value["plain"])/(64*r["base"]),
                          carry_minus_credit=(value["carry"]-value["credit"])/(64*r["base"]),
                          repair_wins=sum(d["padded"]<b["padded"] for a,b,d in paired),
                          repair_losses=sum(d["padded"]>b["padded"] for a,b,d in paired),
                          ratio=x["cells"][tag]["carry"]["commit"],
                          prevalence=pos/c["rows"],tau=float(tau))
    assert table.keys()==x["cells"].keys() and len(table)==(68 if group=="prior" else 4)
    for a in ARMS:
        d = x["summary"][a]
        assert d["misses"]==sum(t[a]["misses"] for t in x["cells"].values())
        assert d["commit"]==mean(t[a]["commit"] for t in x["cells"].values())
        assert d["pps_n"]==(12 if group=="prior" else 4)
    print(group,len(table),sum(d["repair_wins"] for d in table.values()),
          sum(d["repair_losses"] for d in table.values()))
    return table


if __name__=="__main__":
    assert __debug__
    result = {group:recount(group) for group in ("prior","moma","decoder")}
    path = AUDIT/"window_contrasts.json"
    if path.exists():
        assert load(path)==result
    else:
        path.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf8")

