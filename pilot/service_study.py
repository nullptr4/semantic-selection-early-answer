"""Finite post hoc audit of marginal releases versus conditional service floors."""
from fractions import Fraction as F
from hashlib import sha256
from statistics import mean,median
from certification.stop_bound import certificate
from .check_window_counts import ROOT,BASE,AUDIT,load,references
from .window import critical_size
from .screen_study import DATA,stop_diagnostics,save

FILES = ("pilot/service_study.py","pilot/service_protocol.md","pilot/check_window_counts.py",
         "pilot/window.py","certification/stop_bound.py","certification/priced.py",
         "certification/commit.py","certification/fanout.py","certification/packing.py")


def geometry(w,c,tau):
    n,W = len(w),sum(w)
    q = tau/2
    gamma = tau/(2-tau)
    target = gamma**2*W
    pairs = sorted(zip(w,c,strict=True),key=lambda z:F(z[1],z[0]))
    remaining = target
    price = F(0)
    for weight,cost in pairs:
        take = min(remaining,weight)
        price += take*F(cost,weight)
        remaining -= take
        if not remaining:
            break
    assert remaining==0
    bounds = certificate(w,c,tau,{})
    assert bounds["relaxed"]==price<=bounds["random"]
    v = sum(a*a for a in w)
    variance = q*(1-q)*(2-tau)**2*v
    risk = {}
    for scale in (F(1,2),F(9,10)):
        budget = int(price*scale)
        left = budget
        mass = F(0)
        for weight,cost in pairs:
            take = min(left,cost)
            mass += take*F(weight,cost)
            left -= take
            if not left:
                break
        gap = tau*q*(W-mass)-2*(1-tau)*mass
        assert left==0 and gap>0
        risk[str(scale)] = dict(budget=budget,mass=str(mass),
                                lower=str(max(F(1,12),gap**2/(gap**2+variance))))
    top = sorted(w,reverse=True)
    mass = 0
    for k,g in enumerate(top,1):
        mass += g
        if mass>=target:
            break
    assert mass-g<target<=mass
    m = critical_size(n)
    return dict(n=n,total=W,top=top[0],one_percent=sum(top[:n//100]),pilot=m,
                pilot_mass=sum(top[:m]),head_count=k,squares=v,effective=W**2/v,
                floor=str(price),whole_key_floor=str(bounds["random"]),risk=risk)


def stats(rows,c,geo):
    assert len(rows)==64
    tau = F(c["tau"])
    L,R = F(geo["floor"]),F(geo["whole_key_floor"])
    base = c["prices"]["coin"]["padded"]
    paid = [z["padded"] for z in rows]
    errors = [2*z["tp"]<tau*(c["positives"]+z["tp"]+z["fp"]) for z in rows]
    return dict(under=sum(p<L for p in paid),under_whole=sum(p<R for p in paid),
                misses=sum(errors),under_misses=sum(e and p<L for e,p in zip(errors,paid)),
                mean_under=sum(paid)<64*L,
                gross=sum(max(0,base-p) for p in paid)/(64*base),
                extra=sum(max(0,p-base) for p in paid)/(64*base),
                savings_under=sum(base-p for p in paid if p<L)/(64*base),
                depth=float(sum(max(0,L-p) for p in paid)/(64*base)))


def cell(tag,c,raw,pps,screen):
    assert sha256(bytes(raw["bits"])).hexdigest()==c["truth_sha"]
    w = raw["weights"]
    assert sum(w)==c["rows"] and sum(a*b for a,b in zip(w,raw["bits"],strict=True))==c["positives"]
    tau = F(c["tau"])
    gamma = tau/(2-tau)
    geo = geometry(w,raw["lengths"],tau)
    h = F(c["positives"],c["rows"])-gamma
    geo.update(in_band=0<=h and h**3*len(w)<=1,theta=str(h+gamma),gamma=str(gamma))
    win = load(BASE/"window"/(tag+".json"))["result"]
    base = c["prices"]["coin"]["padded"]
    assert base==win["base"] and base>=F(geo["whole_key_floor"])
    arms = dict(win["runs"])
    arms["screen"] = screen or load(BASE/"screen"/(tag+".json"))["result"]["runs"]["five"]
    if pps:
        arms["pps"] = pps
    results = {a:stats(rows,c,geo) for a,rows in arms.items()}
    # Commit has one price irrespective of report randomness. No error estimate is inferred here.
    stages = {}
    for stage in ("sample","repair","shadow","whole","coin"):
        rows = [z for z in arms["carry"] if z["reason"]==stage]
        if stage not in ("whole","coin"):
            for z in rows:
                assert z["tp"]==c["positives"] and z["fp"]+z["tp"]+z["negatives"]==sum(w)
                assert z["miss"]==(z["negatives"]<sum(w)-c["positives"]/gamma)
        stages[stage] = dict(n=len(rows),miss=sum(z["miss"] for z in rows),
                             under=sum(z["padded"]<F(geo["floor"]) for z in rows))
    assert sum(z["n"] for z in stages.values())==64
    return dict(geometry=geo,commit=base,arms=results,stages=stages)


def snapshots(group):
    cache = {}
    for tag,c,pps,screen in references(group):
        src,k = tag.split("_",1)
        if src=="movie":
            raw = load(DATA/(tag+".json"))
        elif src in ("moma","decoder"):
            raw = load(DATA/src/(k+".json"))
        elif src in ("flight","food","citation"):
            raw = stop_diagnostics.read(src,[k])[k]
        else:
            if src not in cache:
                cache[src] = stop_diagnostics.read(src,[k])
            raw = cache[src][k]
        yield tag,c,raw,pps,screen


def study(group):
    cells = {tag:cell(tag,c,raw,pps,screen) for tag,c,raw,pps,screen in snapshots(group)}
    assert len(cells)==(68 if group=="prior" else 4)
    g = [r["geometry"] for r in cells.values()]
    summary = dict(settings=len(g),band=sum(r["in_band"] for r in g),
                   head_in_pilot=sum(r["head_count"]<=r["pilot"] for r in g),
                   median_head_share=median(r["head_count"]/r["n"] for r in g),
                   median_worst_error_lb={s:median(float(F(r["risk"][s]["lower"])) for r in g)
                                          for s in ("1/2","9/10")})
    summary["stages"] = {a:{k:sum(t["stages"][a][k] for t in cells.values()) for k in ("n","miss","under")}
                         for a in ("sample","repair","shadow","whole","coin")}
    for a in ("plain","credit","carry","screen","pps"):
        vals = [t["arms"][a] for t in cells.values() if a in t["arms"]]
        summary[a] = dict(settings=len(vals),any_under=sum(t["under"]>0 for t in vals),
                          **{k:sum(t[k] for t in vals) for k in ("under","under_whole","misses","under_misses","mean_under")},
                          **{k:mean(t[k] for t in vals) for k in ("gross","extra","savings_under","depth")})
    print(group,summary,flush=True)
    return dict(cells=cells,summary=summary)


if __name__=="__main__":
    assert __debug__
    path = AUDIT/"service_floor.json"
    output = dict(files={k:sha256((ROOT/k).read_bytes()).hexdigest() for k in FILES},
                  groups={g:study(g) for g in ("prior","moma","decoder")})
    if path.exists():
        assert load(path)==output
    else:
        save(path,output)

