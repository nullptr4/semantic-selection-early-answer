"""New inputs and independent reference census. See price_protocol.md."""
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
import re
import sqlite3
import sys
from .retail_cpu import BATCH, RetailModel
from .retail_data import digest, ROOT

DATA = ROOT/"pilot/data"
OUTPUT = ROOT/"results/pilot/price"
SAKILA = "4d69a56acbd3f60501e45737353707df0cf51fdb7fcab65cc9db3a72c8c85f34"
PROMPTS = {
    "action": ("9/10","This film involves action or adventure.",
               "This film is a quiet drama about everyday life."),
    "family": ("19/20","This film is about family relationships.",
               "This film is about work or conflict between strangers."),
    "change": ("9/10","The headline reports a change or new development.",
               "The headline describes a stable situation or background information."),
    "risk": ("19/20","The headline describes a threat or risk.",
             "The headline describes a benefit or achievement."),
}


def sakila():
    raw = (DATA/"sakila.sql").read_bytes()
    assert sha256(raw).hexdigest() == SAKILA
    db = sqlite3.connect(":memory:")
    db.executescript("""create table film(id integer primary key,title,description);
        create table inventory(id integer primary key, film integer);
        create table rental(id integer primary key, inventory integer);""")
    # Parse literal fields only. Do not execute downloaded SQL.
    for table,cols,n in (("film",(0,1,2),1000),("inventory",(0,1),4581),("rental",(0,2),16044)):
        lines = re.findall(rb"Insert into "+table.encode()+rb"\n [^\n]+\nValues\n\(([^\n]+)\)\n;",raw)
        assert len(lines)==n, (table,len(lines))
        values = csv.reader((v.decode('latin1') for v in lines),quotechar="'")
        db.executemany("insert into "+table+" values("+",".join("?" for _ in cols)+")",
                       (tuple(row[i] for i in cols) for row in values))
    rows = db.execute("""select f.id,f.title||'. '||f.description,count(*)
        from rental r join inventory i on r.inventory=i.id join film f on f.id=i.film
        group by f.id order by f.id""").fetchall()
    assert sum(r[2] for r in rows)==16044 and len(rows)==958
    return dict(source=SAKILA,regions={"film":[[digest(s),s,w,0] for _,s,w in rows]})


def load(source):
    if source == "sakila":
        return sakila()
    if source != "news":
        raise ValueError(source)
    return json.loads((DATA/"news_counts.json").read_bytes())


def select(model, task):
    tau,model.pos,negative = PROMPTS[task]
    if model.vector:
        model.anchors = model.forward(model.encode([model.pos,negative]))
    return Fraction(tau)


def census(source):
    src = load(source)
    tasks = ("action","family") if source=="sakila" else ("change","risk")
    cells = {}
    for kind in ("vector","nli"):
        model = RetailModel(kind)
        for task in tasks:
            tau = select(model,task)
            for region,rows in sorted(src["regions"].items()):
                name = "_".join((kind,region,task))
                encoded = model.encode([r[1] for r in rows])
                lengths = list(map(len,encoded))
                order = sorted(range(len(rows)), key=lengths.__getitem__)
                scores = [None]*len(rows)
                for i in range(0,len(rows),BATCH):
                    js = order[i:i+BATCH]
                    for j,x in zip(js,model.score([encoded[j] for j in js]),strict=True):
                        assert isfinite(x)
                        scores[j] = float(x)
                bits = [int(x>=0) for x in scores]
                cells[name] = dict(weights=[r[2] for r in rows],lengths=lengths,bits=bits,
                    truth_sha=sha256(bytes(bits)).hexdigest(),model_sha=model.sha,
                    source=src["source"],tau=str(tau),gap=min(map(abs,scores)))
                print(name,len(bits),sum(bits),cells[name]["truth_sha"][:12],flush=True)
    (DATA/(source+"_price.json")).write_text(json.dumps(cells),encoding="utf8")


if __name__=="__main__":
    census(sys.argv[1])
