"""Select the client contract before any labels are observed."""
from fractions import Fraction as F
from operator import index
from certification.commit import decide
from certification.priced import inputs
from .window import Window


class _Decline(Exception):
    pass


def dual(w,l,t,g):
    """Root lower numerator, denominator, optimistic credits, negative debits."""
    a,d = t*t,(2*t+g)*g
    need = a*sum(w)
    remaining = need
    for j in sorted(range(len(w)),key=lambda i:F(l[i],w[i])):
        remaining -= (a+d)*w[j]
        if remaining<=0:
            break
    p,q = l[j],(a+d)*w[j]
    optimistic = [p*(a+d)*v for v in w]
    credit = [min(q*c,v) for c,v in zip(l,optimistic,strict=True)]
    bound = p*need-sum(optimistic)+sum(credit)
    return bound,q,credit,[p*d*v for v in w]


def query(weights,lengths,tau,evaluate,*,contract,seed,budget=None):
    """Return (whole-key answer or None, accounting). Seed represents fresh query coins."""
    tau = F(str(tau))
    if not F(9,10)<=tau<=F(19,20):
        raise ValueError("unsupported threshold")
    w,l,t,g = inputs(weights,lengths,tau)
    if contract=="marginal":
        if budget is not None:
            raise ValueError("a price deadline requires the conditional contract")
        return Window(w,l,tau).execute("carry",seed,evaluate)
    if contract!="conditional" or budget is None or isinstance(budget,bool) or index(budget)<0:
        raise ValueError("specify a contract and a nonnegative integer conditional budget")
    budget = index(budget)
    lower,q,credit,debit = dual(w,l,t,g)
    cap = budget*q
    cost = calls = tokens = keys = 0

    def read(group):
        nonlocal lower,cost,calls,tokens,keys
        if lower>cap:
            raise _Decline("prefix")
        bill = len(group)*max(l[j] for j in group)
        if cost+bill>budget:
            raise _Decline("batch")
        delta = q*bill-sum(credit[j] for j in group)
        assert delta>=0
        if lower+delta>cap:
            raise _Decline("continuation")
        bits = tuple(evaluate(group))
        calls += 1
        keys += len(group)
        cost += bill
        tokens += sum(l[j] for j in group)
        lower += delta+sum(debit[j] for j,y in zip(group,bits,strict=True) if not y)
        return bits

    try:
        if lower>cap:
            raise _Decline("root")
        stop = decide(w,l,tau,16,read)
    except _Decline as why:
        ans,reason = None,str(why)
    else:
        assert lower<=q*cost and cost==stop.padded and tokens==stop.tokens
        ans,reason = stop.answer(seed),stop.kind
    return ans,dict(padded=cost,calls=calls,tokens=tokens,keys=keys,reason=reason,seed=seed)

