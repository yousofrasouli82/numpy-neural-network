import unittest

import numpy as np

from initialization import initial_parameters


class InitializationTests(unittest.TestCase):
    def test_xavier_weights(self):
        parameters = initial_parameters(np.random.RandomState(20))
        reference = np.random.RandomState(20)
        widths = [3, 10, 10, 10, 1]
        for layer in range(4):
            inputs, outputs = widths[layer:layer + 2]
            expected = reference.normal(0, np.sqrt(2 / (inputs + outputs)), (outputs, inputs))
            np.testing.assert_array_equal(parameters[layer], expected)

    def test_zero_biases(self):
        biases = initial_parameters(np.random.RandomState(20))[4:]
        self.assertEqual(len(biases), 4)
        for bias, width in zip(biases, [10, 10, 10, 1]):
            np.testing.assert_array_equal(bias, np.zeros((width, 1)))

    def test_weight_distribution(self):
        rng = np.random.RandomState(20)
        draws = [initial_parameters(rng)[:4] for _ in range(1000)]
        for layer, weights in enumerate(zip(*draws), start=1):
            values = np.stack(weights)
            target_std = np.sqrt(2 / sum(weights[0].shape))
            with self.subTest(layer=layer):
                self.assertAlmostEqual(values.mean(), 0, delta=0.05 * target_std)
                self.assertAlmostEqual(values.std(), target_std, delta=0.05 * target_std)


if __name__ == "__main__":
    unittest.main()
