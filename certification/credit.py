"""Limit speculation by crediting only work known to be reusable on every completion."""
from fractions import Fraction
from random import Random

from .packing import batches
from .priced import inputs, run
from .repair import Tickets, certifies

TRIALS = ("credit","fixed","unlimited","gate","gated_credit")


def volume(js, lengths):
    return len(js)*max((lengths[j] for j in js),default=0)


class Plan:
    """A label-free plan for one snapshot with atomic, stable per-key labels."""
    def __init__(self, weights, lengths, tau, width=16):
        weights,lengths = tuple(weights),tuple(lengths)
        if any(isinstance(x,bool) for seq in (weights,lengths) for x in seq):
            raise ValueError("boolean cost or fanout")
        self.w,self.lengths,t,g = inputs(weights, lengths, tau)
        if type(width) is not int or width < 1:
            raise ValueError("invalid width")
        self.width,self.tau,self.t,self.g = width,tau,t,g
        self.n = len(self.w)
        order = sorted(range(self.n),key=lambda j:(Fraction(self.lengths[j], self.w[j]),-self.w[j]))
        deficit = t*sum(self.w)
        end = 0
        while deficit > 0:
            deficit -= (t+g)*self.w[order[end]]
            end += 1
        prefix = order[:((end+width-1)//width)*width]
        self.groups = list(batches(prefix,self.lengths,width,True))
        self.index = {j:i for i,js in enumerate(self.groups) for j in js}
        self.prices = [volume(js,self.lengths) for js in self.groups]
        self.first = sum(self.prices)

    def draws(self,seed,forced=()):
        rng = Random(seed)
        tickets = Tickets(self.w)
        for j in forced:
            tickets.remove(j)
        for _ in range((self.n-len(forced))//(2*self.width)):
            group = []
            for _ in range(self.width):
                j = tickets.pick(rng.randrange(tickets.nodes[1]))
                tickets.remove(j)
                group.append(j)
            yield group

    def execute(self, mode, seed, evaluate, premium=Fraction(1,10), *, service=None):
        premium = Fraction(str(premium))
        if mode not in TRIALS or premium<0:
            raise ValueError("invalid trial")
        if service is not None and (mode!="credit" or service.plan is not self):
            raise ValueError("incompatible service contract")
        w,l,t,g = self.w,self.lengths,self.t,self.g
        seen = {}
        paid = credit = 0
        history = []
        residual = reported = sum(w)
        errors = 0
        prices = self.prices.copy()

        def fetch(keys):
            nonlocal paid
            if not keys:
                return
            labels = tuple(evaluate(keys))
            if len(labels)!=len(keys) or any(v not in (0,1) for v in labels):
                raise ValueError("invalid batch response")
            seen.update(zip(keys,labels))
            paid += volume(keys,l)

        launch = True
        if service is not None and service.delayed:
            # These intact first-block batches are fully recoverable on fallback.
            for i in service.priority:
                if service.upper(seen)+premium*self.first<=service.budget:
                    break
                js = self.groups[i]
                fetch(js)
                credit += prices[i]
                prices[i] = 0
                for j in js:
                    residual -= w[j]
                    if not seen[j]:
                        reported -= w[j]
                        errors += (t+g)*w[j]
            launch = service.upper(seen)+premium*self.first<=service.budget
        for js in (self.draws(seed,tuple(seen)) if launch else ()):
            touched = {self.index[j] for j in js if j in self.index}
            new = set(js)
            updates = {i:volume([j for j in self.groups[i] if j not in seen and j not in new],l)
                       for i in touched}
            savings = credit+sum(prices[i]-v for i,v in updates.items())
            if mode in ("credit","fixed","gated_credit"):
                rebate = savings if mode!="fixed" else 0
                if paid+volume(js,l)-rebate>premium*self.first:
                    break
                if service is not None and paid+volume(js,l)-rebate>max(0,service.budget-service.upper(seen)):
                    break
            fetch(js)
            credit = savings
            for i,v in updates.items():
                prices[i] = v
            for j in js:
                bad = not seen[j]
                history.append(((t+g)*residual,errors,bad))
                residual -= w[j]
                if bad:
                    reported -= w[j]
                    errors += (t+g)*w[j]
            if certifies(history,errors+g*reported+1,20):
                if service is not None and service.upper(seen)>service.budget:
                    break
                a = [bool(seen.get(j,1)) for j in range(self.n)]
                return a,dict(release=True,trial=paid,credit=credit,padded=paid,charged=len(seen))
            if mode in ("gate","gated_credit") and errors and len(seen)==self.width:
                break

        trial = paid
        def resume(js):
            fetch([j for j in js if j not in seen])
            return [seen[j] for j in js]
        a,_,_ = run(w,l,self.tau,self.width,"density",resume)
        return a,dict(release=False,trial=trial,credit=credit,padded=paid,charged=len(seen))
