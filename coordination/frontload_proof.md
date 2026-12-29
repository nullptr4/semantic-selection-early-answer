# Can an optimizer buy random evidence without giving up the original Commit cost ceiling?

Research note, 24 Dec. Assume exact fixed reference labels, positive integral weights and prompt lengths, no previously known positives, batch limit 16, and 0.90 <= tau <= 0.95. A result is required on completion. Target failure at most .05 for each fixed input, averaged over both sampling and reporting. The billing unit is padded input tokens. This is not a guarantee conditional on an arbitrary earlier deadline.

## The two resources the optimizer can certify

1. Price. Run the deterministic Commit controller on an all-positive simulation without using the reference model. Let P be the sequence of physical batches through this simulated stop and C0 its bill. They are a mandatory prefix of Commit on every completion. Its first block is fixed by metadata. Even its deterministic exclusion condition holds at that block end under all-positive answers since every probe attains the optimistic decrease used to size that block. The physical batch order in this block is fixed. At each boundary H under all positives is maximal with U,V fixed. Both tests are monotone in H. No actual completion can stop earlier or reorder these batches.

Draw 256 iid keys proportional to weight, before any actual probes. Pack unique sampled keys S by increasing length. Denote the sample bill by A, and the bill on P after erasing S inside each physical batch by R. Admit precisely if A+R <= (1+rho) C0, otherwise buy nothing. The criterion uses no labels. On a failed statistical attempt, replay the original Commit shadow order and decisions with sampled answers cached. Each later batch after P can only get cheaper by erasure. If original bill C >= C0 then the realized bill is at most A+R+C-C0 <= C+rho C0 <= (1+rho) C. Statistical early return costs only A. This is per realization and input. It uses the actual Commit bill as comparator, not the potentially more costly deterministic zero-error plan.

2. Risk. Even without changing when Commit stops, its transcript can certify a lower failure probability than exp(-3). Use the notation of tilt_bounds.md. On the deterministic exclusion branch use exact exclusion. Otherwise G=dH-aU >= (2-tau) sqrt(3 V/2), V>0. Fix

    lambda = min(G/(s V), 2/max_unseen_weight)
    p_i = q + (1-tau) lambda w_i.

Then lambda >= sqrt(3/2)/(tau sqrt(V)) by the original stopping inequality and max_weight <= sqrt(V), and every p_i <= q+2(1-tau) <= .65. The tangent argument in tilt_bounds.md gives failure at most exp(-2 lambda² s V) <= exp(-3(2-tau)/tau) <= exp(-63/19) < .0375. The last inequality follows already by summing the first 10 positive terms of the exponential series at 63/19. Use fresh independent report randomness on every fallback, whether or not admission succeeded. Repairing all sampled keys to their exact answers cannot reduce F1. Formally couple to the independent report on the original unprobed tail first, then repair. The original shadow prefix for a fixed table is independent of sampling.

## One paid statistical attempt

Let p be the full-table negative mass fraction and p0=d/(tau+d). Predicting all positive achieves F1 at least tau whenever p <= p0. Repairing sampled negatives only helps. Let K count negatives over the 256 draws with multiplicity. If admitted and Pr[Bin(256,p0) <= K] <= 1/80, issue that inclusion report with repaired samples. If p>p0, probability of a false release is <=1/80 by stochastic monotonicity, even if admission selects the sample. Do not condition the binomial test on admission. In all other cases resume the shadow plan. By the union bound and the previous paragraph failure is below .05. The policy needs no estimates of prevalence or model accuracy. It is deliberately asymmetric; unfavorable and intermediate selectivities may waste the entire premium. All claims require ideal independent draws. Recorded seed experiments are empirical accounting checks.

This construction spends the improvement in the fixed-transcript risk bound on an earlier attempt instead of on a slightly smaller stopping radius. The cost check uses an optimistic shadow prefix and a cached physical schedule. The hard ceiling can be set to zero extra cost or an explicit premium. Conditional risk at any earlier budget remains unproved.
