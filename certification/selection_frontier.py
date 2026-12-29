"""Exact finite certificates for conditional F1 risk. No solver needed to verify."""
from fractions import Fraction
from math import comb
from operator import index


def weights(n, a, b):
    """Unnormalized Binomial(n, a/(a+b)) probabilities."""
    val = b**n
    yield val
    for i in range(n):
        val = val*(n-i)*a//((i+1)*b)
        yield val


def posterior_floor(u, known, target, p):
    """Minimum failure probability and attaining report size under iid residual bits."""
    u, known = index(u), index(known)
    tau, p = Fraction(str(target)), Fraction(str(p))
    if u < 0 or known < 0 or not 0 < tau <= 1 or not 0 < p < 1:
        raise ValueError("invalid posterior parameters")
    a, b = p.numerator, p.denominator-p.numerator
    t, d = tau.numerator, tau.denominator
    risks = []
    for h in range(u+1):
        # Among h reported positives and u-h negatives, FP and FN are independent.
        tail = list(weights(u-h,a,b)) + [0]
        for j in range(u-h,0,-1):
            tail[j-1] += tail[j]
        bad = 0
        for fp, mass in enumerate(weights(h,b,a)):
            allowed = (2*(d-t)*(known+h)-(2*d-t)*fp)//t
            bad += mass*tail[min(u-h+1,max(0,allowed+1))]
        risks.append(bad)
    return Fraction(min(risks),(a+b)**u), risks.index(min(risks))


def mixture_risks(u, known, target, tickets):
    """Failure probability for each possible count of true positives in u rows."""
    u, known = index(u), index(known)
    tau = Fraction(str(target))
    if u < 0 or known < 0 or not 0 < tau <= 1 or not tickets:
        raise ValueError("invalid mixture parameters")
    t, d = tau.numerator, tau.denominator
    counts = [0]*(u+1)
    for h, w in tickets.items():
        if not 0 <= index(h) <= u or index(w) <= 0:
            raise ValueError("invalid ticket")
        left = [comb(h,i) for i in range(h+1)]
        right = [comb(u-h,i) for i in range(u-h+1)]
        for m in range(u+1):
            # For a fixed report, count true sets with overlap j. By symmetry
            # the same fraction applies to a uniform report and fixed truth.
            last = (t*(m+h)-2*(d-t)*known-1)//(2*d)
            counts[m] += w*sum(left[j]*right[m-j] for j in
                               range(max(0,m+h-u),min(last,m,h)+1))
    return [Fraction(x,comb(u,m)*sum(tickets.values())) for m,x in enumerate(counts)]


def coverage_bounds(n, y, target, budget, positives, p, split, risk):
    """Bound gate probability pointwise and averaged over a fixed-count slice.

    Under iid(p) averaging, all transcripts with <= split observed positives
    incur excess risk of at least r-risk. The other transcripts can supply
    at most risk times the binomial upper tail in compensation.
    """
    n,y,b,k,s = map(index,(n,y,budget,positives,split))
    p, delta = Fraction(str(p)), Fraction(str(risk))
    if not 0 <= k <= s < b <= n or y < 0 or not 0 < p <= Fraction(1,2) or not 0 < delta < 1:
        raise ValueError("requires positives <= split < budget <= n and p <= 1/2")
    r, _ = posterior_floor(n-b,y+s,target,p)
    if r <= delta:
        raise ValueError("the specified split does not separate risks")
    a, d = p.numerator, p.denominator
    tail = sum(v for i,v in enumerate(weights(b,a,d-a)) if i>s)
    cap = delta*tail/(r-delta)
    # Every early transcript on one fixed input has mass >= this divided by d**b.
    point = a**k*(d-a)**(b-k)
    # Under uniform placements of k positives, the path probability for one
    # ordered sequence with i observed positives is C(n-b,k-i)/C(n,k).
    slice_ratio = min(Fraction(a**i*(d-a)**(b-i)*comb(n,k),comb(n-b,k-i))
                      for i in range(max(0,k+b-n),k+1))
    return r, min(Fraction(1),cap/point), min(Fraction(1),cap/slice_ratio)

