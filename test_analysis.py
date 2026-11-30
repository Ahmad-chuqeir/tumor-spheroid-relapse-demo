import unittest
import numpy as np
from analysis import detect, generate

class TestAnalysis(unittest.TestCase):
    def test_known_onset(self):
        self.assertEqual(detect(np.arange(7), [10,8,6,9,12,15,18]), 2)
    def test_no_relapse(self):
        self.assertIsNone(detect(np.arange(5), [10,9,8,7,6]))
    def test_seed(self):
        t,a=generate(5); _,b=generate(5)
        self.assertEqual(len(t),31)
        for x,y in zip(a,b):
            self.assertEqual(x[:2],y[:2]); np.testing.assert_array_equal(x[2],y[2])

if __name__=='__main__': unittest.main()
