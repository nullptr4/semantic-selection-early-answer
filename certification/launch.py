"""Service-safe fixed and minimum warm-up schedules for the compulsory block."""
from operator import index

from .service import Service
from .credit import volume


class _Certified(Exception):
    """The compulsory prefix has already certified all remaining exclusions."""


class Launch(Service):
    def __init__(self, plan, budget, eighths, fixed=False):
        if isinstance(budget,bool) or isinstance(eighths,bool):
            raise ValueError("invalid budget or schedule")
        super().__init__(plan,budget,True)
        if not 0<=index(eighths)<=8:
            raise ValueError("invalid schedule")
        self.frac = index(eighths)
        self.k = (len(self.priority)*self.frac+7)//8
        self.fixed = fixed
        self.prefix = {j for i in self.priority[:self.k] for j in plan.groups[i]}

    def upper(self, seen):
        # A looser valid upper bound can postpone launch but cannot weaken
        # the coverage proof.
        u = super().upper(seen)
        if not self.prefix.issubset(seen):
            return max(u,self.budget+1)
        p = self.plan
        if self.fixed:
            # If the selected point was infeasible, later evidence cannot
            # turn this fixed schedule into an adaptive one.
            initial = super().upper({j:seen[j] for j in self.prefix})
            if 10*initial+p.first>10*self.budget:
                return max(u,self.budget+1)
        if p.index.keys()<=seen.keys():
            mass = sum(p.w[j] for j in p.index)
            known = sum(p.w[j] for j in p.index if seen[j])
            if p.t*(sum(p.w)-mass)<=p.g*known:
                # Replaying is already free. Decline any statistical answer.
                return max(u,self.budget+1)
        return u

    def execute(self,seed,evaluate):
        # The public policy uses the fixed 10% premium of the transfer study.
        # Stop at a deterministic certificate even inside the first block.
        p = self.plan
        paid = mass = positive = 0
        total = sum(p.w)
        observations = {}
        forced = True
        def observe(js):
            nonlocal paid,mass,positive,forced
            if forced and (len(observations)>=len(p.index) or
                           10*self.upper(observations)+p.first<=10*self.budget):
                forced = False
            labels = tuple(evaluate(js))
            if forced:
                if len(labels)!=len(js) or any(v not in (0,1) for v in labels):
                    raise ValueError("invalid forced batch")
                paid += volume(js,p.lengths)
                for j,v in zip(js,labels):
                    observations[j] = bool(v)
                    mass += p.w[j]
                    positive += p.w[j]*int(v)
                if p.t*(total-mass)<=p.g*positive:
                    raise _Certified
            return labels
        try:
            return super().execute(seed,observe)
        except _Certified:
            return ([observations.get(j,False) for j in range(p.n)],
                    dict(release=False,trial=paid,credit=paid,padded=paid,
                         charged=len(observations),forced_certificate=True))
