"""Certificate-directed execution on a residual join. Labels enter via evaluate only."""
from fractions import Fraction
from operator import index

from .fanout import parameters
from .packing import scan, batches

ARMS = ("exact", "fanout", "short", "batch", "naive", "density")


def inputs(weights, lengths, tau):
    w, _, t, g = parameters(weights, 0, tau)
    lengths = tuple(map(index, lengths))
    if not w or len(w) != len(lengths) or min(lengths) <= 0:
        raise ValueError("one positive price per key required")
    return w, lengths, t, g


def lower_bound(weights, lengths, tau, seen):
    """Minimum fractional price with every still hidden gain set to its maximum."""
    w, lengths, t, g = inputs(weights, lengths, tau)
    if any(j not in range(len(w)) or v not in (0, 1) for j,v in seen.items()):
        raise ValueError("invalid transcript")
    gain = [(t+g*int(seen.get(j, 1)))*v for j,v in enumerate(w)]
    need = t*sum(w)
    cost = 0
    for j in sorted(range(len(w)), key=lambda j: Fraction(lengths[j], gain[j])):
        if gain[j] >= need:
            return cost+Fraction(lengths[j]*need, gain[j])
        need -= gain[j]
        cost += lengths[j]
    raise AssertionError("infeasible census")


def run(weights, lengths, tau, width, mode, evaluate):
    """evaluate receives the charged batch of IDs and returns bits in that order."""
    w, lengths, t, g = inputs(weights, lengths, tau)
    if mode not in ARMS or type(width) is not int or width < 1:
        raise ValueError("invalid plan or batch width")
    n = len(w)
    ids = list(range(n))
    if mode == "exact":
        ids.sort(key=lengths.__getitem__)
    elif mode in ("batch", "short"):
        ids.sort(key=lambda j: (lengths[j],-w[j]))
    elif mode == "fanout":
        ids.sort(key=lambda j: -w[j])
    else:
        ids.sort(key=lambda j: (Fraction(lengths[j],w[j]),-w[j]))

    answer = [False]*n
    deficit = t*sum(w)
    paid = 0

    def fetch(group):
        nonlocal paid
        labels = tuple(evaluate(group))
        if len(labels) != len(group) or any(x not in (0,1) for x in labels):
            raise ValueError("invalid evaluation")
        paid += len(group)
        return dict(zip(group, labels))

    if mode in ("batch","exact"):
        groups = list(batches(ids,lengths,width,False))
        if mode == "batch":
            groups.sort(key=lambda js: Fraction(len(js)*max(lengths[j] for j in js),
                                                 sum(w[j] for j in js)))
        for group in groups:
            for j,v in fetch(group).items():
                answer[j] = bool(v)
                deficit -= (t+g*int(v))*w[j]
            if deficit <= 0 and mode != "exact":
                break
        return answer,paid,paid

    # Before the next possible stop, collect only mandatory physical batches.
    start = 0
    while start < n:
        optimistic = deficit
        end = start
        while optimistic > 0:
            optimistic -= (t+g)*w[ids[end]]
            end += 1
        end = min(n, ((end+width-1)//width)*width)
        labels = {}
        for group in batches(ids[start:end],lengths,width,mode in ("density","fanout")):
            labels.update(fetch(group))
        for pos in range(start,end):
            j = ids[pos]
            answer[j] = bool(labels[j])
            deficit -= (t+g*int(answer[j]))*w[j]
            if deficit <= 0:
                return answer,pos+1,paid
        start = end
    raise AssertionError("infeasible census")
