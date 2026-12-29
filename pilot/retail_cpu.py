"""Frozen prospective test on UCI Online Retail, protocol in retail_protocol.md."""
from .join_cpu import Model, BATCH, ROOT, np, ort, tokenizers
from .retail_data import OUT,digest
from certification.repair import execute,Tickets
from certification.singleton import one_shot,schedule,factors

from datetime import datetime
from fractions import Fraction as F
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sqlite3
from time import perf_counter,process_time
import psutil

DIR = ROOT/"results/pilot/retail"
TASKS = dict(home=("9/10","This item is used in the home.",
                   "This item is used outdoors or away from home."),
             kitchen=("19/20","This item is used for cooking, dining, or serving food.",
                      "This item is for decoration or personal use outside the kitchen."))
ARMS = ["exact","ordered","mixed","single"]
ROUNDS = 12


class RetailModel(Model):
    def encode(self,texts):
        pairs = texts if self.vector else [(s,self.pos) for s in texts]
        return self.tokenizer.encode_batch(pairs)

    def select_task(self,task):
        tau,self.pos,neg = TASKS[task]
        if self.vector:
            self.anchors = self.forward(self.encode([self.pos,neg]))
        return F(tau)


def arm_order(cell,idx):
    # Each of the four rows in a block contains each plan once.
    names = ARMS.copy()
    Random(20261224+cell*10+idx//4).shuffle(names)
    return [names[(k+idx)%4] for k in (0,1,3,2)]


def database(records):
    db = sqlite3.connect(":memory:")
    db.executescript("""create table sales(rowid integer primary key,k integer,bulk integer);
        create table product(k integer primary key,description text not null);
        create table accepted(k integer primary key);""")
    for j,(key,text,count,bulk) in enumerate(records):
        assert digest(text)==key and count>0
        db.execute("insert into product values(?,?)",(j,text))
        db.executemany("insert into sales(k,bulk) values(?,?)",((j,int(i>=count)) for i in range(count+bulk)))
    db.execute("create index saleskey on sales(bulk,k)")
    db.commit()
    return db


def sequence(w,mode,seed,tau):
    if mode=="single":
        return schedule(w,seed,w.count(1)//4,tau)
    order = sorted(range(len(w)),key=lambda j:-w[j])
    if mode=="ordered":
        return order
    assert mode=="mixed"
    t,g = factors(tau)
    tree = Tickets([(t+g)*k for k in w])
    rng = Random(seed)
    descending = iter(order)
    seq,used = [],set()
    for i in range(len(w)//2):
        j = tree.pick(rng.randrange(tree.nodes[1])) if i%2 else next(x for x in descending if x not in used)
        used.add(j)
        seq.append(j)
        tree.remove(j)
    unseen = [i for i in range(len(w)) if i not in used]
    reserve = set(rng.sample(unseen,g*len(unseen)//(40*(t+g))))
    return seq+[j for j in order if j not in used and j not in reserve]


def apply(w,oracle,mode,seed,tau):
    if mode=="single":
        return one_shot(w,oracle,seed,w.count(1)//4,tau)
    return execute(w,[mode=="mixed"]*len(w),oracle,tau,"mixed_stop" if mode=="mixed" else "ordered",seed)


def query(db,model,mode,seed,tau):
    psutil.cpu_percent(None)
    c0 = process_time()
    t0 = perf_counter()
    keys,w = zip(*db.execute("select k,count(*) from sales where bulk=0 group by k order by k"))
    assert keys==tuple(range(512))
    ticks = dict(infer=0.,padded=0,tokens=0,batches=0)
    seen = {}
    cursor = 0
    def inputs(js):
        return model.encode([db.execute("select description from product where k=?",(j,)).fetchone()[0] for j in js])
    def batch(js,items):
        t = perf_counter()
        scores = model.score(items)
        ticks["infer"]+=perf_counter()-t
        ticks["padded"]+=max(map(len,items))*len(items)
        ticks["tokens"]+=sum(map(len,items))
        ticks["batches"]+=1
        for j,x in zip(js,scores,strict=True):
            assert j not in seen and np.isfinite(x)
            seen[j] = bool(x>=0)
    if mode=="exact":
        all_items = inputs(keys)
        order = sorted(keys,key=lambda j:len(all_items[j]))
        for start in range(0,len(keys),BATCH):
            js = order[start:start+BATCH]
            batch(js,[all_items[j] for j in js])
        answers = [seen[j] for j in keys]
        count,why,cap = len(w),"exact",len(w)
    else:
        order = sequence(w,mode,seed,tau)
        def oracle(j):
            nonlocal cursor
            assert j==order[cursor]
            if cursor%BATCH==0:
                js = order[cursor:cursor+BATCH]
                batch(js,inputs(js))
            cursor+=1
            return seen[j]
        answers,count,why,cap = apply(w,oracle,mode,seed,tau)
        assert count==cursor and cap==len(order)
    db.execute("delete from accepted")
    db.executemany("insert into accepted values(?)",((j,) for j,y in enumerate(answers) if y))
    rows = [v for v, in db.execute("""select rowid from sales s
        where s.bulk=1 or exists (select 1 from accepted a where a.k=s.k) order by rowid""")]
    elapsed = perf_counter()-t0
    used = process_time()-c0
    background = max(0.,psutil.cpu_percent(None)-100*used/elapsed/psutil.cpu_count())
    assert len(seen)==min(cap,((count+BATCH-1)//BATCH)*BATCH)
    return dict(mode=mode,seed=seed,elapsed=elapsed,process_s=used,background=background,
                charged=len(seen),logical=count,cap=cap,trigger=why,returned=len(rows),**ticks),answers,seen,rows


def run_cell(model,cell,kind,region,task,source,setup):
    name = f"{kind}_{region}_{task}"
    final = DIR/(name+".json")
    if final.exists():
        print("Preserved",name,flush=True)
        return
    partial = final.with_suffix(".partial")
    records = source["regions"][region]
    db = database(records)
    w = tuple(r[2] for r in records)
    bulk = sum(r[3] for r in records)
    tau = model.select_task(task)
    warm,truth,_,out = query(db,model,"exact",-1,tau)
    residual = {i for i, in db.execute("select rowid from sales where bulk=0")}
    yes = set(out)&residual
    assert sum(v*x for v,x in zip(w,truth))==len(yes)
    report = dict(cell=cell,kind=kind,region=region,task=task,threshold=str(tau),model_sha=model.sha,
                  setup=setup,source=source["source"],overlap=source["overlap"],warm=warm,
                  keys=len(w),singletons=w.count(1),residual=sum(w),bulk=bulk,positives=len(yes),
                  positive_keys=sum(truth),truth_sha=sha256(bytes(truth)).hexdigest(),
                  start=datetime.now().astimezone().isoformat(),runs=[])
    if partial.exists():
        prev = json.loads(partial.read_text())
        for field in ("truth_sha","model_sha","source","threshold","cell"):
            assert prev[field]==report[field]
        assert len(prev["runs"])%4==0
        report = prev
        report.setdefault("resumed_after",[]).append(len(report["runs"]))
    print(name,"start",len(yes),sum(w),w.count(1),round(warm["elapsed"],2),flush=True)
    for idx in range(len(report["runs"])//4,ROUNDS):
        seed = 8200+idx
        for arm in arm_order(cell,idx):
            row,a,inspected,ids = query(db,model,arm,seed,tau)
            assert all(v==truth[j] for j,v in inspected.items()),"Batch-dependent membership"
            if arm=="exact":
                assert out==ids
            else:
                assert apply(w,truth.__getitem__,arm,seed,tau)==(a,row["logical"],row["trigger"],row["cap"])
            got = set(ids)&residual
            tp = len(got&yes)
            assert len(ids)==bulk+len(got) and len(got)==sum(v*x for v,x in zip(w,a))
            assert tp==sum(v*x*y for v,x,y in zip(w,a,truth))
            score = F(2*tp,len(yes)+len(got)) if yes or got else F(1)
            row.update(tp=tp,score=str(score),violation=score<tau,agree=True)
            report["runs"].append(row)
        tmp = partial.with_suffix(".writing")
        tmp.write_text(json.dumps(report,indent=2))
        tmp.replace(partial)
        print(name,idx,[(r["mode"],round(r["elapsed"],3),r["charged"]) for r in report["runs"][-4:]],flush=True)
    partial.rename(final)
    db.close()


def main():
    source = json.loads(OUT.read_text(encoding="utf8"))
    DIR.mkdir(parents=True,exist_ok=True)
    for m,kind in enumerate(("vector","nli")):
        start = perf_counter()
        model = RetailModel(kind)
        setup = dict(init_s=perf_counter()-start,ort=ort.__version__,sqlite=sqlite3.sqlite_version,
                     tokenizer=tokenizers.__version__,batch=BATCH,threads=4,pid=os.getpid(),
                     protocol_sha=sha256((ROOT/"pilot/retail_protocol.md").read_bytes()).hexdigest(),
                     script_sha=sha256(Path(__file__).read_bytes()).hexdigest())
        for j,(region,task) in enumerate((("UK","home"),("other","kitchen"),("other","home"),("UK","kitchen"))):
            run_cell(model,4*m+j,kind,region,task,source,setup)
        del model


if __name__=="__main__":
    main()
