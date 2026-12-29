from itertools import product
from unittest import TestCase
from .packing import scan, batches
from .repair import execute


class PackingTest(TestCase):
    def test_all_completions(self):
        for w in ((1,), (5,1,1,3,7), (2,)*7, (45,34,22,13,8,5,3,2,1)):
            lengths = [(j*13+2)%7+1 for j in range(len(w))]
            order = sorted(range(len(w)),key=lambda i:-w[i])
            for bits in product((0,1),repeat=len(w)):
                for tau in ("1/3","3/4","9/10","19/20"):
                    a,n,_,_ = execute(w,[False]*len(w),bits.__getitem__,tau,"ordered",1)
                    for size in (1,2,3,4,16):
                        seen = []
                        def volume(ids):
                            return len(ids)*max(lengths[i] for i in ids)
                        def evaluate(block):
                            groups = list(batches(block,lengths,size,True))
                            self.assertLessEqual(sum(map(volume,groups)),
                                                 sum(map(volume,batches(block,lengths,size,False))))
                            seen.extend(i for group in groups for i in group)
                            return {i:bits[i] for i in block}
                        paid = min(len(w), ((n+size-1)//size)*size)
                        self.assertEqual(scan(w,tau,size,evaluate),(a,n,paid))
                        self.assertCountEqual(seen,order[:paid])

    def test_input(self):
        for w,size in (([],1),([1],0),([2,1],2)):
            with self.assertRaises(ValueError):
                scan(w,"3/4",size,lambda block:{})
