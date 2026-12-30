import numpy as np


def initial_parameters(rng=np.random):
    # Xavier normal initialization uses the input and output widths of each layer.
    weights_1 = rng.randn(10, 3) * np.sqrt(2 / (3 + 10))
    weights_2 = rng.randn(10, 10) * np.sqrt(2 / (10 + 10))
    weights_3 = rng.randn(10, 10) * np.sqrt(2 / (10 + 10))
    weights_4 = rng.randn(1, 10) * np.sqrt(2 / (10 + 1))

    biases_1 = np.zeros((10, 1))
    biases_2 = np.zeros((10, 1))
    biases_3 = np.zeros((10, 1))
    biases_4 = np.zeros((1, 1))

    return (weights_1, weights_2, weights_3, weights_4,
            biases_1, biases_2, biases_3, biases_4)
