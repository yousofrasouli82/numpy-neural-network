import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


data_folder = Path(__file__).resolve().parent / "data"
with open(data_folder / "train.json", encoding="utf-8") as file:
    train = json.load(file)

# Leave both test sets untouched during the learning-rate sweep.
with open(data_folder / "validation.json", encoding="utf-8") as file:
    validation = json.load(file)

accuracies = []
learning_rates = []


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def training_statistics(train):
    x_train = [point[0] for point, target in train]
    y_train = [point[1] for point, target in train]
    z_train = [point[2] for point, target in train]

    mean_x, std_x = np.mean(x_train), np.std(x_train)
    mean_y, std_y = np.mean(y_train), np.std(y_train)
    mean_z, std_z = np.mean(z_train), np.std(z_train)
    if std_x == 0 or std_y == 0 or std_z == 0:
        raise ValueError("Each training coordinate must have nonzero variance.")
    return mean_x, std_x, mean_y, std_y, mean_z, std_z


def standardize(dataset, statistics):
    mean_x, std_x, mean_y, std_y, mean_z, std_z = statistics
    samples = []
    for point, target in dataset:
        x = (point[0] - mean_x) / std_x
        y = (point[1] - mean_y) / std_y
        z = (point[2] - mean_z) / std_z
        input_layer = np.array([[x], [y], [z]])
        samples.append((input_layer, target))
    return samples


# Keep validation points in the same coordinate system as training points.
statistics = training_statistics(train)
train = standardize(train, statistics)
validation = standardize(validation, statistics)

learning_rate = 0.01

for experiment in range(10):
    mse_history = []

    # Xavier normal initialization uses the input and output widths of each layer.
    weights_1 = np.random.randn(10, 3) * np.sqrt(2 / (3 + 10))
    weights_2 = np.random.randn(10, 10) * np.sqrt(2 / (10 + 10))
    weights_3 = np.random.randn(10, 10) * np.sqrt(2 / (10 + 10))
    weights_4 = np.random.randn(1, 10) * np.sqrt(2 / (10 + 1))

    biases_1 = np.zeros((10, 1))
    biases_2 = np.zeros((10, 1))
    biases_3 = np.zeros((10, 1))
    biases_4 = np.zeros((1, 1))

    for epoch in range(100):
        sum_squared_error = 0

        delta_weights_1 = np.zeros((10, 3))
        delta_weights_2 = np.zeros((10, 10))
        delta_weights_3 = np.zeros((10, 10))
        delta_weights_4 = np.zeros((1, 10))

        delta_biases_1 = np.zeros((10, 1))
        delta_biases_2 = np.zeros((10, 1))
        delta_biases_3 = np.zeros((10, 1))
        delta_biases_4 = np.zeros((1, 1))

        # Keep the weights fixed while accumulating one full epoch of updates.
        for input_layer, label in train:
            target = np.array([[label]])

            # Forward pass
            hidden_layer_1 = sigmoid(weights_1.dot(input_layer) + biases_1)
            hidden_layer_2 = sigmoid(weights_2.dot(hidden_layer_1) + biases_2)
            hidden_layer_3 = sigmoid(weights_3.dot(hidden_layer_2) + biases_3)
            output_layer = sigmoid(weights_4.dot(hidden_layer_3) + biases_4)
            sum_squared_error += (output_layer - target) ** 2

            # Target minus prediction gives the direction to add to the weights.
            delta_output_layer = (target - output_layer) * (output_layer) * (1 - output_layer)
            delta_hidden_layer_3 = (hidden_layer_3) * (1 - hidden_layer_3) * (weights_4.T.dot(delta_output_layer))
            delta_hidden_layer_2 = (hidden_layer_2) * (1 - hidden_layer_2) * (weights_3.T.dot(delta_hidden_layer_3))
            delta_hidden_layer_1 = (hidden_layer_1) * (1 - hidden_layer_1) * (weights_2.T.dot(delta_hidden_layer_2))

            # Pair each destination signal with the source activation.
            delta_weights_4 += learning_rate * delta_output_layer.dot(hidden_layer_3.T)
            delta_weights_3 += learning_rate * delta_hidden_layer_3.dot(hidden_layer_2.T)
            delta_weights_2 += learning_rate * delta_hidden_layer_2.dot(hidden_layer_1.T)
            delta_weights_1 += learning_rate * delta_hidden_layer_1.dot(input_layer.T)

            delta_biases_4 += (learning_rate * delta_output_layer)
            delta_biases_3 += (learning_rate * delta_hidden_layer_3)
            delta_biases_2 += (learning_rate * delta_hidden_layer_2)
            delta_biases_1 += (learning_rate * delta_hidden_layer_1)

        epoch_mse = sum_squared_error / len(train)
        mse_history.append(epoch_mse[0][0])

        # Apply the mean change once per epoch.
        mean_delta_weights_1 = delta_weights_1 / len(train)
        mean_delta_weights_2 = delta_weights_2 / len(train)
        mean_delta_weights_3 = delta_weights_3 / len(train)
        mean_delta_weights_4 = delta_weights_4 / len(train)

        weights_1 += mean_delta_weights_1
        weights_2 += mean_delta_weights_2
        weights_3 += mean_delta_weights_3
        weights_4 += mean_delta_weights_4

        biases_1 += delta_biases_1 / len(train)
        biases_2 += delta_biases_2 / len(train)
        biases_3 += delta_biases_3 / len(train)
        biases_4 += delta_biases_4 / len(train)

    correct_predictions = 0
    incorrect_predictions = 0
    threshold = 0.5

    for input_layer, label in validation:
        target = np.array([[label]])

        hidden_layer_1 = sigmoid(weights_1.dot(input_layer) + biases_1)
        hidden_layer_2 = sigmoid(weights_2.dot(hidden_layer_1) + biases_2)
        hidden_layer_3 = sigmoid(weights_3.dot(hidden_layer_2) + biases_3)
        output_layer = sigmoid(weights_4.dot(hidden_layer_3) + biases_4)

        if output_layer > threshold and target == 1:
            correct_predictions += 1
        elif output_layer < threshold and target == 0:
            correct_predictions += 1

        elif output_layer < threshold and target == 1:
            incorrect_predictions += 1
        elif output_layer > threshold and target == 0:
            incorrect_predictions += 1

    print(f"Correct = {correct_predictions}, incorrect = {incorrect_predictions}")
    accuracy = correct_predictions / len(validation)
    print(f"Validation accuracy = {accuracy}")

    plt.title(f"MSE per epoch, learning rate = {learning_rate}")
    plt.ylabel("MSE")
    plt.xlabel("Epoch")
    plt.plot(mse_history)
    plt.show()
    accuracies.append(accuracy)
    learning_rates.append(learning_rate)
    learning_rate += 0.02

plt.plot(learning_rates, accuracies)
plt.title("Validation accuracy per learning rate")
plt.ylabel("Validation accuracy")
plt.xlabel("Learning rate")
plt.show()
