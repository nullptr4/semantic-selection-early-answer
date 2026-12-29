"""Tighter budgets with the unchanged deterministic client. No new model execution."""
from hashlib import sha256
from unittest.mock import patch
from . import client_study as client
from .service_study import ROOT, AUDIT, load, save, snapshots

CUTS = (10,20,30,40,50,60,70)


def main():
    assert __debug__
    original=load(AUDIT/"client_contracts.json")
    service=load(AUDIT/"service_floor.json")["groups"]
    files=original["files"]
    assert all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in files.items())
    for name in ("pilot/revision_budget.py","pilot/revision_protocol.md"):
        files[name]=sha256((ROOT/name).read_bytes()).hexdigest()
    results={"files":files,"groups":{}}
    with patch.object(client,"CUTS",CUTS):
        for group in ("prior","moma","decoder"):
            table=service[group]["cells"]
            rows={tag:client.audit(tag,c,x,table[tag]) for tag,c,x,_,_ in snapshots(group)}
            assert rows.keys()==table.keys()
            for k,r in rows.items():
                old=original["groups"][group]["cells"][k]
                assert (r["census"],r["commit"])==(old["census"],old["commit"])
            summary=client.summarize(rows,CUTS)
            print(group,summary,flush=True)
            results["groups"][group]=dict(cells=rows,all=summary,
                by_cut={str(v):client.summarize(rows,[v]) for v in CUTS})
    dst=AUDIT/"revision_budget.json"
    if dst.exists():
        assert load(dst)==results
    else:
        save(dst,results)


if __name__=="__main__":
    main()

