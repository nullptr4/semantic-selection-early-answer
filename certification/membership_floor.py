"""Expected probe floors for uniform high-probability F1 contracts."""
from fractions import Fraction
from operator import index
from certification.having_floor import family_floor


def direction_floor(positives, eligible, direction, target="0.95", delta="0.05"):
    """One disjoint family of single-row flips, up or down.

    For every eligible row, one block changes only that row's answer. All
    combinations must be feasible with the same public planning information.
    Blocks from different families must also be disjoint before summing bounds.
    """
    p,m = index(positives), index(eligible)
    t,d = Fraction(str(target)), Fraction(str(delta))
    if direction not in ("add","remove") or min(m,p)<0 or (direction=="remove" and m>p):
        raise ValueError("invalid family")
    if not 0<t<=1 or not 0<=d<Fraction(1,2):
        raise ValueError("invalid F1 contract")
    q = t if direction=="add" else 2-t
    k = int(2*(1-t)*p/q)
    if m <= k:
        return Fraction(0)
    # A successful report can already disagree on at most k eligible rows.
    # Conservatively count these disagreements as extra free hits.
    return max(Fraction(0), family_floor(m,k+1,d)-(1-d)*k)


def query_floor(query,n,p,enabled=None,target="0.95",delta="0.05"):
    """Q1=AB, Q2=A~C, Q3=AB or D, Q7=P(key)A~C, distinct review facts.

    Q7 considers only review facts on P=True products, ignoring product
    probes. Q3 can admit a negative row either via AB or via D.
    """
    n,p=index(n),index(p)
    if query not in ("Q1","Q2","Q3","Q7"):
        raise ValueError("unsupported query")
    size=index(enabled) if query=="Q7" else n
    if not 0<=p<=size<=n:
        raise ValueError("inconsistent counts")
    add=direction_floor(p,size-p,"add",target,delta)
    drop=direction_floor(p,p,"remove",target,delta)
    return 2*add+drop if query=="Q3" else add+2*drop

