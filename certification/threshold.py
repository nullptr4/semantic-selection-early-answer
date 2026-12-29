"""Compile the delayed 10% launch test to one positive-mass threshold.

The ordinary Launch class is the reference implementation. This version
retains its trials, fallback order, fixed-point arithmetic and stopping
rules. No cumulative work or labels are shared between queries.
"""
from .launch import Launch


class CompiledLaunch:
    def __init__(self, plan, budget, eighths, fixed=False):
        rule = Launch(plan, budget, eighths, fixed)
        self.plan = plan
        self.budget = rule.budget
        self.priority = rule.priority
        self.prefix = rule.prefix
        self.fixed = fixed
        self.block_mass = sum(plan.w[j] for j in plan.index)
        self.rest = sum(plan.w) - self.block_mass
        # Each boundary from the first compulsory block onward costs
        # strictly more than its predecessor. P0 may be indivisible by 10.
        self.cap = self.budget - (plan.first + 9)//10
        self.disabled = max(self.budget + 1, rule.bounds[-1][1])
        self.minimum = None
        for deficit, price in reversed(rule.bounds[len(plan.groups)-1:]):
            if price <= self.cap:
                self.minimum = (deficit + plan.g - 1)//plan.g
                break

    def execute(self, seed, evaluate):
        gate = _Execution(self)

        def observe(js):
            values = tuple(evaluate(js))
            gate.record(js, values)
            return values

        return gate.execute(seed, observe)


class _Execution(Launch):
    """One execution. The callback records all labels just before ingestion."""
    def __init__(self, rule):
        self.rule = rule
        self.priority = rule.priority
        self.budget = rule.budget
        self.plan = rule.plan
        self.delayed = True
        self.required = len(rule.prefix)
        self.in_block = self.positive = self.fixed_positive = 0

    def record(self, js, values):
        for j, bit in zip(js, values, strict=True):
            if j in self.plan.index:
                self.in_block += 1
                self.positive += self.plan.w[j] * int(bit)
            if j in self.rule.prefix:
                self.required -= 1
                self.fixed_positive += self.plan.w[j] * int(bit)

    def upper(self, seen):
        # Launch and Plan consult this gate only at batch boundaries.
        # Their transcripts then contain exactly the callbacks so far.
        r, p = self.rule, self.plan
        if self.required or r.minimum is None:
            return r.disabled
        h = self.fixed_positive if r.fixed else self.positive
        if h < r.minimum:
            return r.disabled
        if self.in_block == len(p.index) and p.t*r.rest <= p.g*self.positive:
            # Match Launch's veto once deterministic replay is free.
            return r.disabled
        # The true upper bound can only decrease after admission.
        # Even this looser bound leaves the entire premium available.
        return r.cap
