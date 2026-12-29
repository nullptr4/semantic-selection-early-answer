# The Price of an Early Answer in Semantic Selection

This supplement provides the policy implementations, a numerical audit of the paper and a separate recipe for rebuilding the retail example. The default audit works offline with Python 3.11 or later and the standard library. It was tested with CPython 3.14.3 on Windows. Extract the archive without changing line endings and run from its root.

## Quick start

    python -B verify.py

The script checks SHA256SUMS, independently aggregates the experimental records, checks the manuscript tables against those aggregates. A successful run ends with "All checks passed". Assertions must be enabled. For all 98 unit tests, install SciPy in your environment (tested with 1.17.1) and run the extended audit.

    python -B verify.py --tests

The following individual commands help localize any failure. Only the third command needs SciPy.

    python -B -S -m coordination.reconcile_revision
    python -B -I -S coordination/check_paper_numbers.py
    python -B -m unittest discover -s certification -t . -p "test_*.py"

## What the audit checks

* **Figure 1 and the availability bound.** The script checks the finite probability calculation, the numerical certificate and the integer heavy-key construction. In the retail trace, 84 of 4,096 candidate answers miss the target. Of those, 15 are over budget and replaced by exact answers. The 69 remaining misses give 1.68% of all final answers and 9.90% of the 697 answers served directly. The audit recalculates these events from per-run counts and checks the trace digest against the retail kit.
* **Marginal policies.** The 68 earlier settings each have 64 draws per randomized policy. The audit reconstructs padded costs, cap violations and misses for Carry, Credit, PPS and Hybrid. It also checks Plain, Credit and Carry on all 76 settings, including the two transfer groups. In the earlier group, Carry exceeds 105% of Commit on zero draws and uses the extra random repair phase to release four times. The internal arm name "coin" denotes Commit. Compare settings across samplers. Different samplers can use different seed sequences.
* **Conditional policies.** The audit checks coverage and costs at every cutoff against the baseline. Savings are 119,920 of 15,275,520 padded tokens on the original 380 pairs and 5,763,632 of 13,209,424 on the exploratory 532 pairs. These grids cover different budget regimes and should be reported separately.
* **Execution.** The main SQLite series contains 160 measurements. The audit checks the round order, scores, times and costs against the recorded setting summaries. Aggregate times are 619.17 s for Hybrid, 665.46 s for PPS, 761.61 s for Carry and 919.77 s for Commit. The independent series with Credit is checked separately.

## Files and scope

The certification directory contains the core algorithms and tests. The pilot directory contains experiment code and the protocols referenced by the frozen records. The results/pilot directory holds per-run counts, aggregate measurements and separate study kits. The paper directory contains the three LaTeX files read by the audit. Compile the paper from the separate manuscript source package.

To regenerate the vector figures, use a working copy with Matplotlib installed. Run each command from this root.

    python -B coordination/marginal_trap_chart.py
    python -B pilot/conditional_figure.py
    python -B coordination/price_chart.py
    python -B coordination/budget_chart.py

For a fresh retail run, extract results/pilot/retail_replication.zip into a separate empty folder and follow its README. This optional run requires additional packages, public data and model downloads. It reproduces the local cascade variant used for this diagnostic. The other ZIPs under results/pilot contain the original boundary, stopping, resource and service studies. Extract each separately, as their file names overlap. The top-level audit includes the later expanded comparison and is the reference for the current manuscript.

The default audit starts from recorded outcomes and cannot reproduce original machine timings or rerun all predicate calls. Source records, per-key labels and model weights are excluded. Proxy comparisons and selected transfer baselines are checked against aggregate summaries. The scripts do not constitute a formal proof of the theorems. Record-level time measurements depend on the hardware and concurrent load. Transfer settings and partitions sharing a source are dependent observations.
