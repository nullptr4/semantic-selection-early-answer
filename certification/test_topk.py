import unittest
from itertools import product
from certification.topk import certified_keys


class TopKTests(unittest.TestCase):
    def test_zero_absence_and_tie(self):
        self.assertIsNone(certified_keys({"a": (0,5), "b": (5,5), "c": (5,5)},1))
        self.assertEqual(certified_keys({"a": (5,5), "b": (0,5)},1),{"a"})
        self.assertEqual(certified_keys({"a": (0,0), "b": (1,4)},5),{"b"})
        self.assertEqual(certified_keys({},3),set())
        with self.assertRaises(ValueError):
            certified_keys({"x":(1,0)},1)

    def test_all_completions(self):
        pairs = [(a,b) for a in range(4) for b in range(a,4)]
        for intervals in product(pairs, repeat=3):
            worlds = list(product(*(range(a,b+1) for a,b in intervals)))
            for k in range(5):
                possible = set()
                for scores in worlds:
                    live = [i for i,s in enumerate(scores) if s>0]
                    top = sorted(live,key=lambda i:(-scores[i],i))[:k]
                    possible.add(frozenset(top))
                expected = next(iter(possible)) if len(possible)==1 else None
                self.assertEqual(certified_keys(dict(enumerate(intervals)), k), expected)

