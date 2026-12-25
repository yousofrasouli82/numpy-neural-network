import unittest

import main as m


class Example(unittest.TestCase):
    def test_contract(self):
        self.assertAlmostEqual(m.sigmoid(0), 0.5)
        self.assertAlmostEqual(m.sigmoid_derivative(0.5), 0.25)
        m.np.random.seed(2)
        x, y = m.generate_data(32)
        self.assertEqual(x.shape, (32, 3))
        self.assertEqual(y.shape, (32, 1))
