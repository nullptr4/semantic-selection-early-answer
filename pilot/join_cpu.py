"""Local, uncached predicate execution. See join_cpu_protocol.md."""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"

from collections import Counter
from datetime import datetime
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
import re
import sqlite3
from statistics import median
import sys
from time import perf_counter

import numpy as np
import onnxruntime as ort
import tokenizers

from certification.repair import execute,Tickets
from certification.singleton import schedule,one_shot
from pilot.fetch_join_model import DIR,ROOT,REV,verify,FILES

VECTOR_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
VECTOR_DIR = Path.home()/".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"/VECTOR_REV
POS = "This product is an electrical or motorized appliance rather than a passive replacement part or filter."
NEG = "This product is a passive replacement part, filter, hose, gasket, or manual accessory."
DATA = ROOT/"agy/R01/data"
BATCH = 16
PLANS = ["exact","ordered","mixed_stop"]
TAU = Fraction(9,10)


def load():
    # Filter the dimension by the development keys before decoding descriptions.
    rows = []
    with (DATA/"natural_dist_3k.jsonl").open(encoding="utf8") as f:
        for i,line in enumerate(f):
            r = json.loads(line)
            rows.append((i,r["parent_asin"],int(r["rating"])))
    wanted = {r[1] for r in rows}
    assert len(rows)==3000 and len(wanted)==1083
    products = []
    key = re.compile(rb'"parent_asin"\s*:\s*"([A-Za-z0-9]+)"')
    with (DATA/"products_meta_all.jsonl").open("rb") as f:
        for raw in f:
            m = key.search(raw)
            if m and m[1].decode() in wanted:
                p = json.loads(raw)
                assert p["parent_asin"]==m[1].decode()
                products.append((p["parent_asin"],p["product_text"][:320]))
    assert len(products)==len(wanted)
    db = sqlite3.connect(":memory:")
    db.executescript("""create table reviews(id integer primary key,k text,rating integer);
        create table products(k text primary key,description text);
        create table accepted(k text primary key);""")
    db.executemany("insert into reviews values(?,?,?)",rows)
    db.executemany("insert into products values(?,?)",products)
    db.execute("create index by_key on reviews(k,rating)")
    db.commit()
    return db


def grouped(db):
    keys,w = zip(*db.execute("""select k,count(*) from reviews
        where rating>2 group by k order by k"""))
    assert len(w)==973 and sum(w)==2582
    return keys,w


def materialize(db,keys,answers):
    db.execute("delete from accepted")
    db.executemany("insert into accepted values(?)",((k,) for k,y in zip(keys,answers) if y))
    return [i for i, in db.execute("""select id from reviews left join accepted using(k)
        where rating<=2 or accepted.k is not null order by id""")]


def order(w,mode,seed):
    seq = sorted(range(len(w)),key=lambda i:-w[i])
    if mode=="ordered":
        return seq
    if mode=="single":
        return schedule(w,seed)
    assert mode=="mixed_stop"
    random = Random(seed)
    tree = Tickets([11*v for v in w])
    out,used = [],set()
    it = iter(seq)
    for step in range(len(w)//2):
        j = (tree.pick(random.randrange(tree.nodes[1])) if step%2
             else next(i for i in it if i not in used))
        tree.remove(j)
        used.add(j)
        out.append(j)
    left = [i for i in range(len(w)) if i not in used]
    dropped = set(random.sample(left,2*len(left)//(11*40)))
    return out+[j for j in seq if j not in used and j not in dropped]


class Model:
    def __init__(self,kind):
        self.vector = kind=="vector"
        folder = VECTOR_DIR if self.vector else DIR
        graph = folder/("onnx/model.onnx" if self.vector else "model.onnx")
        if not self.vector:
            for name,args in FILES.items():
                verify(DIR/Path(name).name,*args)
        with graph.open("rb") as f:
            self.sha = hashlib.file_digest(f,"sha256").hexdigest()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning","0")
        self.model = ort.InferenceSession(str(graph),opts,providers=["CPUExecutionProvider"])
        self.tokenizer = tokenizers.Tokenizer.from_file(str(folder/"tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=112)
        self.pad = self.tokenizer.token_to_id("[PAD]" if self.vector else "<pad>")
        assert self.pad is not None
        self.inputs = [v.name for v in self.model.get_inputs()]
        if self.vector:
            self.anchors = self.forward(self.encode([POS,NEG]))

    def encode(self,texts):
        return self.tokenizer.encode_batch(texts if self.vector else [(s,POS) for s in texts])

    def forward(self,items):
        n = max(map(len,items))
        ids = np.full((len(items),n),self.pad,dtype=np.int64)
        mask = np.zeros_like(ids)
        typ = np.zeros_like(ids)
        for i,item in enumerate(items):
            ids[i,:len(item)] = item.ids
            mask[i,:len(item)] = 1
            typ[i,:len(item)] = item.type_ids
        values = dict(input_ids=ids,attention_mask=mask,token_type_ids=typ)
        out = self.model.run(None,{k:values[k] for k in self.inputs})[0]
        if not self.vector:
            return out[:,1]-out[:,0]
        summed = (out*mask[:,:,None].astype(np.float32)).sum(axis=1)
        return summed/np.linalg.norm(summed,axis=1,keepdims=True)

    def score(self,items):
        x = self.forward(items)
        return x@(self.anchors[0]-self.anchors[1]) if self.vector else x


def policy(w,oracle,mode,seed):
    if mode=="single":
        return one_shot(w,oracle,seed)
    return execute(w,[mode=="mixed_stop"]*len(w),oracle,TAU,mode,seed)


def run(db,model,mode,seed):
    start = perf_counter()
    keys,w = grouped(db)
    values = {}
    margins = {}
    batches = padded = tokens = cursor = 0
    infer = 0.
    def read(js):
        texts = [db.execute("select description from products where k=?",(keys[j],)).fetchone()[0] for j in js]
        return model.encode(texts)
    def evaluate(js,items):
        nonlocal batches,padded,tokens,infer
        t = perf_counter()
        scores = model.score(items)
        infer += perf_counter()-t
        batches += 1
        padded += max(map(len,items))*len(items)
        tokens += sum(map(len,items))
        for j,s in zip(js,scores,strict=True):
            assert j not in values and np.isfinite(s)
            values[j] = bool(s>=0)
            margins[j] = float(abs(s))
    if mode=="exact":
        enc = read(range(len(w)))
        sequence = sorted(range(len(w)),key=lambda j:len(enc[j]))
        for i in range(0,len(w),BATCH):
            js = sequence[i:i+BATCH]
            evaluate(js,[enc[j] for j in js])
        a = [values[j] for j in range(len(w))]
        count,why,cap = len(w),"exact",len(w)
    else:
        sequence = order(w,mode,seed)
        def oracle(j):
            nonlocal cursor
            assert sequence[cursor]==j
            if cursor%BATCH==0:
                js = sequence[cursor:cursor+BATCH]
                evaluate(js,read(js))
            cursor += 1
            return values[j]
        a,count,why,cap = policy(w,oracle,mode,seed)
        assert count==cursor and cap==len(sequence)
    rows = materialize(db,keys,a)
    elapsed = perf_counter()-start
    assert count<=len(values)<=min(cap,count+BATCH-1)
    record = dict(mode=mode,seed=seed,elapsed=elapsed,inference=infer,consumed=count,
                  charged=len(values),batches=batches,tokens=tokens,padded=padded,trigger=why,
                  cap=cap,output=len(rows),min_gap=min(margins.values()))
    return record,a,values,rows


def main(kind,supplement=False):
    assert kind in ("vector","nli")
    suffix = "_control" if supplement else ""
    base = ROOT/f"results/pilot/join_cpu_{kind}{suffix}.json"
    if base.exists():
        raise FileExistsError("Do not overwrite the frozen measurements")
    db,model = load(),Model(kind)
    keys,w = grouped(db)
    warm,truth,_,ids = run(db,model,"exact",-1)
    print("warm",kind,warm,flush=True)
    report = dict(kind=kind,model_sha=model.sha,revision=VECTOR_REV if model.vector else REV,
                  start=datetime.now().astimezone().isoformat(),threads=4,batch=BATCH,
                  sqlite=sqlite3.sqlite_version,ort=ort.__version__,tokenizers=tokenizers.__version__,
                  n=len(keys),positive_keys=sum(truth),warm=warm,runs=[])
    residual = {i for i, in db.execute("select id from reviews where rating>2")}
    yes = set(ids)&residual
    plans = ["single","mixed_stop"] if supplement else PLANS
    for i in range(3):
        j = i%len(plans)
        for mode in plans[j:]+plans[:j]:
            seed = 7100+i
            rec,a,observed,out = run(db,model,mode,seed)
            assert all(v==truth[j] for j,v in observed.items())
            if mode!="exact":
                ans,c,why,cap = policy(w,truth.__getitem__,mode,seed)
                assert a==ans and (c,why,cap)==(rec["consumed"],rec["trigger"],rec["cap"])
            else:
                assert a==truth and out==ids
            got = set(out)&residual
            score = Fraction(2*len(yes&got),len(yes)+len(got)) if yes or got else Fraction(1)
            assert sum(v for v,r in zip(w,a) if r)==len(got) and len(out)==418+len(got)
            assert sum(v for v,r,s in zip(w,a,truth) if r and s)==len(yes&got)
            rec.update(f1=str(score),violation=score<TAU,agree=True)
            report["runs"].append(rec)
            base.with_suffix(".partial").write_text(json.dumps(report,indent=2))
            print(kind,mode,i,round(rec["elapsed"],3),rec["charged"],rec["padded"],float(score),flush=True)
    if kind=="nli":
        with gzip.open(ROOT/"agy/R01/results/traces/trace_products_P.json.gz") as f:
            ref=json.load(f)["by_asin"]
        report["original_differences"]=sum(bool(ref[k]["oracle_bool"])!=v for k,v in zip(keys,truth))
    report["medians"]={m:median(r["elapsed"] for r in report["runs"] if r["mode"]==m) for m in plans}
    print(report["medians"],report.get("original_differences"),flush=True)
    report["end"]=datetime.now().astimezone().isoformat()
    base.with_suffix(".partial").write_text(json.dumps(report,indent=2))
    base.with_suffix(".partial").rename(base)
    db.close()


if __name__=="__main__":
    main(sys.argv[1],"--control" in sys.argv)
