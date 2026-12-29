import unittest
from fractions import Fraction as F
from itertools import product,permutations
from math import ceil

from .repair import Tickets,certifies,execute,BETS


class RepairTest(unittest.TestCase):
    def test_tickets(self):
        tree = Tickets([2,3,1,4,2])
        for j,values in [(2,[0,0,1,1,1,2,3,3,3,3,4,4]),(0,[0,0,1,1,1,3,3,3,3,4,4]),
                         (4,[1,1,1,3,3,3,3,4,4]),(1,[1,1,1,3,3,3,3])]:
            self.assertEqual([tree.pick(u) for u in range(tree.nodes[1])],values)
            tree.remove(j)
        with self.assertRaises(ValueError):
            tree.remove(0)

    def test_mixture_exact(self):
        for bits in product([0,1],repeat=5):
            hist = [(21-2*i,2*sum(bits[:i]),x) for i,x in enumerate(bits)]
            for m in range(2*sum(bits),13):
                ev = [F(1)]*5
                for total,seen,bad in hist:
                    p = F(m-seen,total)
                    for i,f in enumerate(BETS):
                        ev[i] *= F(f,8) if bad else (1-p*f/8)/(1-p)
                self.assertEqual(certifies(hist,m,2),sum(ev)>=10)
        self.assertTrue(certifies([(3,0,False)],3))

    def test_all_looks(self):
        # Enumerate full path probabilities, including a forced second draw.
        costs = [1,2,3,4,5]
        for truth in product([0,1],repeat=5):
            M = sum(a*b for a,b in zip(truth,costs))
            path_mass = risk = F(0)
            for order in permutations(range(5)):
                if order[1]!=int(order[0]==0):
                    continue
                total,seen = sum(costs),0
                history = []
                prob = F(1)
                ever = False
                for i,j in enumerate(order):
                    if i!=1:
                        prob *= F(costs[j],total)
                        history.append((total,seen,truth[j]))
                        ever |= certifies(history,M,4)
                    total -= costs[j]
                    seen += costs[j]*truth[j]
                path_mass += prob
                risk += prob*ever
            self.assertEqual(path_mass,1)
            self.assertLessEqual(risk,F(1,4))

    def test_repair_identity_and_optimal_order(self):
        w = [1,1,2,3,6,13]
        for truth in product([0,1],repeat=len(w)):
            for t,g in [(9,2),(3,2),(19,2)]:
                tau = F(2*t,2*t+g)
                need = t*sum(w)
                for k,v in enumerate(sorted((a*(t+g*b) for a,b in zip(w,truth)),reverse=True),1):
                    need -= v
                    if need<=0:
                        break
                for q in product([0,1],repeat=len(w)):
                    cost = sum(v*(t+g*r)*(r!=x) for v,r,x in zip(w,q,truth))
                    lost = sum(v*(t*(x+r)-(2*t+g)*x*r) for v,r,x in zip(w,q,truth))
                    self.assertEqual(lost,cost-g*sum(v*r for v,r in zip(w,q)))
                    _,c,_,_ = execute(w,q,truth.__getitem__,tau,"ordered",0)
                    self.assertTrue(k<=c<=ceil(F(k*(t+g),t)))

    def test_terminal_dominance(self):
        w = [1+(j%4) for j in range(503)]
        q = [j%4==1 for j in range(len(w))]
        for truth in [q,[False]*503,[True]*503,[j%3==0 for j in range(503)]]:
            for mode in ("audit","mixed","uniform"):
                original,old,_,limit = execute(w,q,truth.__getitem__,"9/10",mode,132)
                a,c,reason,cap = execute(w,q,truth.__getitem__,"9/10",mode+"_stop",132)
                self.assertEqual(cap,limit)
                self.assertTrue(c<=old<=cap<len(w))
                if c==old:
                    self.assertEqual(a,original)
                else:
                    self.assertEqual(reason,"certain")
                    self.assertTrue(all(x<=y for x,y in zip(a,truth)))
                    self.assertLessEqual(sum(v*(9*(x+y)-20*x*y) for v,x,y in zip(w,a,truth)),0)

