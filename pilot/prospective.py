"""Read two public joins and score the fixed reference. No archive extraction."""
from collections import Counter
import csv
from hashlib import sha256
from io import TextIOWrapper
import json
from math import isfinite
from zipfile import ZipFile
from .commit_study import DATA, study, OUT
from .price_inputs import BATCH,RetailModel

HERE = DATA/"prospective"
FILES = {"sr28asc.zip":"8308fd1d224ef1e5331093748007180da01a7ac713cbac6a1f5bc2a03e1ee70a",
         "routes.dat":"bd373706238134f619c624c606dccc74c05c2582a977c489c81de501735f2390",
         "airports.dat":"9387cdb38df5bd664da823f8ccb69fdd9b33a1888f5b7cca09c34a3cd9ff59f9"}
TASKS = {
    "flight":{
        "person":("19/20","The airport is named in honor of a person.",
                  "The airport is named for a place or geographic feature."),
        "coast":("9/10","The destination is on an island or near the coast.",
                 "The destination is in the interior of a continent.")},
    "food":{
        "cooked":("9/10","The food has been cooked or prepared.",
                  "The food is a raw unprocessed ingredient."),
        "plant":("19/20","The main ingredient comes from plants.",
                 "The main ingredient is meat, fish, dairy or eggs.")}
}


def checked(name):
    p = HERE/name
    assert sha256(p.read_bytes()).hexdigest()==FILES[name]
    return p


def project(source):
    dims = {}
    facts = []
    missing = null = 0
    if source=="flight":
        with checked("airports.dat").open(encoding="utf8",newline="") as f:
            for row in csv.reader(f):
                k = int(row[0])
                assert k not in dims
                dims[k] = ", ".join(x for x in row[1:4] if x and x!=r"\N")
        with checked("routes.dat").open(encoding="utf8",newline="") as f:
            for i,row in enumerate(csv.reader(f)):
                if row[5]==r"\N":
                    null += 1
                elif int(row[5]) not in dims:
                    missing += 1
                else:
                    facts.append((i,int(row[5])))
        assert len(facts)+missing+null==67663
    elif source=="food":
        with ZipFile(checked("sr28asc.zip")) as z:
            with TextIOWrapper(z.open("FOOD_DES.txt"),encoding="latin1",newline="") as f:
                for row in csv.reader(f,delimiter="^",quotechar="~"):
                    k = int(row[0])
                    assert k not in dims and len(row[0])==5
                    dims[k] = row[2]
            with TextIOWrapper(z.open("NUT_DATA.txt"),encoding="latin1",newline="") as f:
                pairs = set()
                for i,row in enumerate(csv.reader(f,delimiter="^",quotechar="~")):
                    k = int(row[0])
                    assert k in dims and (k,row[1]) not in pairs
                    pairs.add((k,row[1]))
                    facts.append((i,k))
    else:
        raise ValueError(source)
    counts = Counter(k for i,k in facts)
    ids = sorted(counts)
    index = {k:j for j,k in enumerate(ids)}
    texts = [dims[k] for k in ids]
    assert all(texts)
    print(source,len(facts),len(ids),"distinct text",len(set(texts)),
          "null",null,"unmatched",missing,flush=True)
    return texts,[counts[k] for k in ids],[(i,index[k]) for i,k in facts]


def select(model,prompt):
    tau,model.pos,neg = prompt
    if model.vector:
        model.anchors = model.forward(model.encode([model.pos,neg]))
    return tau


def save(path,data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data,separators=(",",":")),encoding="utf8")
    tmp.replace(path)


def census(source):
    texts,w,_ = project(source)
    projection = sha256(json.dumps([texts,w]).encode()).hexdigest()
    cells = {}
    for kind in ("vector","nli"):
        model = RetailModel(kind)
        for task,prompt in TASKS[source].items():
            tau = select(model,prompt)
            name = kind+"_"+task
            path = HERE/(source+"_"+name+".json")
            meta = dict(graph=model.sha,width=BATCH,projection=projection,prompt=list(prompt),
                        protocol=sha256((HERE.parents[1]/"prospective_protocol.md").read_bytes()).hexdigest(),
                        script=sha256(open(__file__,"rb").read()).hexdigest())
            if path.exists():
                record = json.loads(path.read_bytes())
                assert record["meta"]==meta and record["weights"]==w and record["tau"]==tau
            else:
                enc = model.encode(texts)
                lengths = list(map(len,enc))
                idx = sorted(range(len(w)),key=lengths.__getitem__)
                bits = [None]*len(idx)
                gap = float("inf")
                for i in range(0,len(idx),BATCH):
                    js = idx[i:i+BATCH]
                    for j,z in zip(js,model.score([enc[k] for k in js]),strict=True):
                        assert isfinite(z)
                        bits[j] = int(z>=0)
                        gap = min(gap,abs(float(z)))
                record = dict(meta=meta,weights=w,lengths=lengths,bits=bits,tau=tau,
                              gap=gap,truth_sha=sha256(bytes(bits)).hexdigest())
                save(path,record)
            assert record["truth_sha"]==sha256(bytes(record["bits"])).hexdigest()
            cells[name]=record
            print(source,name,sum(record["bits"]),record["gap"],flush=True)
    study(source,cells)


if __name__=="__main__":
    assert __debug__
    for src in TASKS:
        census(src)
