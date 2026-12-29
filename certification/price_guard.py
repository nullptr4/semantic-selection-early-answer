"""An optional worst-case safeguard for compulsory packing. No unqueried labels required."""
from fractions import Fraction as F
from .priced import inputs, lower_bound, run
from .credit import volume


class _Switch(Exception):
    pass


def guarded(weights,lengths,tau,width,evaluate,factor=F(3,2)):
    """Budget the packed prefix against a lower bound, then use capped singleton gains."""
    w,l,t,g = inputs(weights,lengths,tau)
    factor = F(str(factor))
    if factor<0:
        raise ValueError("negative expansion")
    budget = factor*lower_bound(w,l,tau,{})
    seen = {}
    paid = 0
    def fetch(js):
        nonlocal paid
        labels = tuple(evaluate(js))
        if len(labels)!=len(js) or any(v not in (0,1) for v in labels):
            raise ValueError("invalid response")
        paid += volume(js,l)
        seen.update(zip(js,labels))
        return labels
    def bounded(js):
        if paid+volume(js,l)>budget:
            raise _Switch
        return fetch(js)
    try:
        a,_,_ = run(w,l,tau,width,"density",bounded)
        return a,paid,False
    except _Switch:
        pass
    need = t*sum(w)-sum((t+g*int(v))*w[j] for j,v in seen.items())
    remaining = set(range(len(w)))-seen.keys()
    # Large weights cannot buy more than the remaining deficit. Among the
    # saturated keys only the cheapest one matters. Keep two sorted streams.
    density = sorted(remaining,key=lambda j:(F(l[j],w[j]),-w[j],j))
    mass = sorted(remaining,key=lambda j:(w[j],-j))
    cheap = None
    next_id = 0
    switched_at = paid
    while need>0:
        while mass and t*w[mass[-1]]>=need:
            j = mass.pop()
            if j not in remaining:
                continue
            if cheap is None or (l[j],j)<(l[cheap],cheap):
                cheap = j
        while next_id<len(density) and t*w[density[next_id]]>=need:
            next_id+=1
        j = density[next_id] if next_id<len(density) else None
        # Buy a guaranteed finish once it costs no more than the singleton
        # work so far. Otherwise a chain of shrinking deficits can be costly.
        if cheap is not None and (l[cheap]<=paid-switched_at or j is None or
                                  need*l[j]>=t*w[j]*l[cheap]):
            j = cheap
        else:
            next_id+=1
        bit, = fetch([j])
        need -= (t+g*int(bit))*w[j]
        remaining.remove(j)
        while mass and mass[-1] not in remaining:
            mass.pop()
    return [bool(seen.get(j,0)) for j in range(len(w))],paid,True
