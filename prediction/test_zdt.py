import unittest

import numpy as np

from zdt import true_front, zdt1, zdt2, zdt3


class ZDTChecks(unittest.TestCase):
    def test_true_front_is_feasible(self):
        x = np.zeros((5, 30))
        x[:, 0] = np.linspace(0.0, 1.0, 5)
        np.testing.assert_allclose(zdt1(x)[:, 1], 1.0 - np.sqrt(x[:, 0]))
        np.testing.assert_allclose(zdt2(x)[:, 1], 1.0 - x[:, 0] ** 2)
        front = true_front("ZDT3", 200)
        self.assertGreater(len(front), 20)
        self.assertLess(len(front), 200)


if __name__ == "__main__":
    unittest.main()
