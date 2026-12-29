# Service Availability Upper Bound (Theorem 3.3)

Below the conditional price floor, a valid executor must decline every input. What can an optimizer conclude above that floor if clients ask for a minimum probability of timely service on every input?

Use the active notation q=tau/2, a=tau*q, d=2(1-tau), gamma=tau/(2-tau), delta=.05 (valid generally for delta < 1/12), and tau in [2/3, 1) (the fourth-moment constant c=1/12 requires tau >= 1 - 1/sqrt(3) approx .42265). Assume fixed binary key labels y in {0,1}^n, known nonnegative fanouts w_i with W=sum w_i > 0, additive distinct-key lower prices ell_i > 0 such that every served acquisition set S on E_B satisfies sum_{i in S} ell_i <= B, and no free observations correlated with Y beyond fixed metadata. Take Q to be the product law with independent Bernoulli(q) key labels. This is a mathematical witness only. Let A(B) be the maximum over policies satisfying the pointwise conditional guarantee of the Q-average probability of service by B. In particular any feasible minimum service probability across all inputs is at most A(B). Do not identify Q with a workload distribution. A low upper bound is a one-sided certificate of infeasibility for a uniform promise. It does not certify feasibility when large, and it does not license discarding an individual feasible request.

1. Condition on the independent random tape and on the paid transcript. Correct known labels. If dH < aU, the existing fourth-moment argument bounds conditional miss probability below by c=1/12 under Q. The pointwise contract integrated over Q thus yields

    (1-12 delta) Pr(E_B) <= Pr(E_B and aS+dH >= aW)

where S=W-U is acquired mass and H acquired positive mass. This step accounts for service selection. A lower bound on conditional error at a bad transcript could not by itself rule out that transcript.

2. On every tape, reveal fresh keys sequentially, expanding each batch in a fixed order, stopping at the earliest of the on-time report event E_B, policy abort, or the last step before exceeding B, and padding stopped paths by null steps (so at most n steps occur and (S,H) matches Step 1 even for anytime policies). Each choice is predictable and each fresh label under Q has probability q. Let M_i(t)=exp(t a w_i)(1-q+q exp(t d w_i)). For t>0 the product of exp(t(a+dY_i)w_i)/M_i(t) over acquired keys is a mean-one martingale on at most n steps. Define K(t,B) as the fractional knapsack maximum of sum x_i log M_i(t) over affordable keys {i : ell_i <= B} with sum x_i ell_i <= B and 0<=x_i<=1 (setting x_i=0 when ell_i > B is a valid strict tightening because no feasible integer acquisition set can include an unaffordable key). Any served acquisition set is feasible. Consequently

    A(B) <= min(1, inf_{t>0} exp(K(t,B)-t aW)/(1-12 delta)).

For every chosen t a metadata-only upper bound takes one sort. The infimum is optional. For numeric certification an implementation needs outward rounding. No logarithm approximation is used in the measured client.

3. A simpler bound uses S_B for maximal fractional affordable mass and V_B for maximal fractional affordable sum of squared fanouts, from two separate knapsacks restricted to affordable keys {i : ell_i <= B}. Hoeffding's lemma gives log M_i(t) <= t(a+dq)w_i + t^2 d^2 w_i^2/8. For G=aW-(a+dq) S_B > 0 and V_B>0,

    A(B) <= min(1, exp(-2 G^2/(d^2 V_B))/(1-12 delta)).

If B=0 the original floor already applies. This bound vanishes when S_B/W stays below gamma by a fixed gap and the effective count W^2/sum w_i^2 diverges. In contrast the first service floor only requires mass gamma^2 W. In billing units, these two mass cuts need not have the same ratio as the two masses.

4. For equal unit fanouts and prices, k=floor(beta n) probes, gamma^2 < beta < gamma, the exponent is sharp for A, the average under Q. Put r=a(1-beta)/(d beta) in (q,1). The martingale bound with K=k log M gives

    lim -(1/n) log A(k) = beta KL(Bern(r) || Bern(q)).

For achievability, probe a fixed k-key prefix and serve only if dH >= a(n-k)+(2-tau)sqrt(3(n-k)/2), with independent Bernoulli(q) inclusion on the tail (for general delta < 1/12, replace 3 by ln(1/delta)). This is the existing Commit sufficient test, applied once. Service is deterministic on each input. The report failure is at most exp(-3)<.05 for each input served. Under Q, H is Bin(k,q). The threshold divided by k is r+O(n^(-1/2)) and below one eventually. The binomial point probability at its ceiling gives the matching exponent by Stirling. For beta>gamma the same construction has Q-average service tending to one. This does not provide positive minimum coverage across labelings: by comparing the all-zero labeling against single-positive labelings e_j on unit keys (for delta < 1/2), any adaptive policy obeys p_min(k) <= (delta/(1-2 delta)) * k/(n-k), which stays strictly below 1 for all beta < 18/19 approx .9474 at delta=.05 (e.g., <= .3148 at beta=.85). No endpoint claim at beta=gamma^2. For physical batching, equal lengths imply padded price equals distinct count only under length-only intra-batch padding and no duplicate probes. This argument need not reproduce the exact physical Commit batch order.

5. A finite, illustration-only instance with unit fanouts w_i=1 and unit prices ell_i=1. tau=.90, n=10000, B=7500, delta=.05. The fractional mass floor is about 6694.2 (integer ceiling 6695), yet G=4050-.495*7500=337.5. The simple upper bound is min(1, 2.5 exp(-759.375)) = 2.5 exp(-759.375) (exact Step 2 martingale gives exponent 770.315). A request for at least 1% availability on every input is infeasible, even though the first floor alone permits planning to continue. This conclusion follows from a worst-input certificate, not a prediction of observed availability.
