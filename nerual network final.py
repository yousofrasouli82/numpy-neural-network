import json
import numpy as np
import random
import matplotlib.pyplot as plt
# random.seed(20)
# np.random.seed(20)

# ===========================================
# ===========================================
# ===========================================
file = open(r"D:\Bachelor Projects\05 - شبکه عصبی با NumPy\data\data_for_nerual_network_train2.json", 'r')
train = json.load(file)

file = open(r"D:\Bachelor Projects\05 - شبکه عصبی با NumPy\data\data_for_nerual_network_test2.json", 'r')
test = json.load(file)
# ===========================================
# ===========================================
# ===========================================

y_accuracy = []
x_accuracy = []
# ===========================================
# ===========================================
# ===========================================

def sigmoid(x):
    return 1 / (1 + np.exp(-x))
n = 0.01

for i in range(10):
    mse = []

    node_hidden_layer_1 = np.zeros((10, 1))

    node_hidden_layer_2 = np.zeros((10, 1))

    node_hidden_layer_3 = np.zeros((10, 1))

    node_output_layer = np.array([
        [0.0]
    ])

    layer_weight_1 = np.random.randn(10, 3)
    layer_weight_2 = np.random.randn(10, 10)
    layer_weight_3 = np.random.randn(10, 10)
    layer_weight_4 = np.random.randn(1, 10)

    biases_1 = np.random.randn(10, 1)
    biases_2 = np.random.randn(10, 1)
    biases_3 = np.random.randn(10, 1)
    biases_4 = np.random.randn(1, 1)

    # ===========================================
    # ===========================================
    # ===========================================
    last_error = 0
    for j in range(100):
        error = 0

        delta_layer_weight_1 = np.zeros((10, 3))
        delta_layer_weight_2 = np.zeros((10, 10))
        delta_layer_weight_3 = np.zeros((10, 10))
        delta_layer_weight_4 = np.zeros((1, 10))

        delta_biases_1 = np.zeros((10, 1))
        delta_biases_2 = np.zeros((10, 1))
        delta_biases_3 = np.zeros((10, 1))
        delta_biases_4 = np.zeros((1, 1))

        #  FEED FORWARD

        for i in train:
            x= i[0][0]
            y = i[0][1]
            z = i[0][2]
            t = i[1]

            node_input_layer = np.array([
                [x],
                [y],
                [z]
            ])

            target = np.array([
                [t]
            ])

            node_hidden_layer_1 = sigmoid(layer_weight_1.dot(node_input_layer) + biases_1)

            node_hidden_layer_2 = sigmoid(layer_weight_2.dot(node_hidden_layer_1) + biases_2)

            node_hidden_layer_3 = sigmoid(layer_weight_3.dot(node_hidden_layer_2) + biases_3)

            node_output_layer = sigmoid(layer_weight_4.dot(node_hidden_layer_3) + biases_4)

            error += (node_output_layer - target) ** 2

            delta_node_output_layer = (target - node_output_layer) * (node_output_layer) * (1-node_output_layer)

            delta_node_hidden_layer_3 = (node_hidden_layer_3) * (1-node_hidden_layer_3) * (layer_weight_4.T.dot(delta_node_output_layer))

            delta_node_hidden_layer_2 = (node_hidden_layer_2) * (1-node_hidden_layer_2) * (layer_weight_3.T.dot(delta_node_hidden_layer_3))

            delta_node_hidden_layer_1 = (node_hidden_layer_1) * (1-node_hidden_layer_1) * (layer_weight_2.T.dot(delta_node_hidden_layer_2))

            delta_layer_weight_4 += ( (n) * (delta_node_output_layer.dot(node_hidden_layer_3.T)) )

            delta_layer_weight_3 += ( (n) * delta_node_hidden_layer_3.dot(node_hidden_layer_2.T))

            delta_layer_weight_2 += ( (n) * (delta_node_hidden_layer_2.dot(node_hidden_layer_1.T)) )

            delta_layer_weight_1 += ( (n) * delta_node_hidden_layer_1.dot(node_input_layer.T) )

            delta_biases_4 += (n * delta_node_output_layer)

            delta_biases_3 += (n * delta_node_hidden_layer_3)

            delta_biases_2 += (n * delta_node_hidden_layer_2)

            delta_biases_1 += (n * delta_node_hidden_layer_1)

        mean_error = error / len(train)
        mse.append(mean_error[0][0])
        z = last_error - mean_error
        # print(f"mean error = {mean_error} , iteration = {j} , difference = {z}")
        last_error = mean_error

        # BACK PROPAGATION

        mean_delta_weight_1 = delta_layer_weight_1 / len(train)
        mean_delta_weight_2 = delta_layer_weight_2 / len(train)
        mean_delta_weight_3 = delta_layer_weight_3 / len(train)
        mean_delta_weight_4 = delta_layer_weight_4 / len(train)

        layer_weight_1 += mean_delta_weight_1
        layer_weight_2 += mean_delta_weight_2
        layer_weight_3 += mean_delta_weight_3
        layer_weight_4 += mean_delta_weight_4

        biases_1 += delta_biases_1/len(train)
        biases_2 += delta_biases_2/len(train)
        biases_3 += delta_biases_3/len(train)
        biases_4 += delta_biases_4/len(train)

    # # ===========================================
    # # ===========================================
    # # ===========================================
    # # ===========================================
    # # ===========================================

    # TEST

    true = 0
    false = 0

    for i in test:
        x = i[0][0]
        y = i[0][1]
        z = i[0][2]
        t = i[1]

        node_input_layer = np.array([
            [x],
            [y],
            [z]
        ])

        target = np.array([
            [t]
        ])

        node_hidden_layer_1 = sigmoid(layer_weight_1.dot(node_input_layer) + biases_1)
        node_hidden_layer_2 = sigmoid(layer_weight_2.dot(node_hidden_layer_1) + biases_2)
        node_hidden_layer_3 = sigmoid(layer_weight_3.dot(node_hidden_layer_2) + biases_3)
        node_output_layer = sigmoid(layer_weight_4.dot(node_hidden_layer_3) + biases_4)
        # print(f"target = {target} , output = {node_output_layer}")
        v = 0.5
        if node_output_layer > v and target == 1:
            true += 1
        elif node_output_layer < v and target == 0:
            true += 1

        elif node_output_layer < v and target == 1:
            false += 1
        elif node_output_layer > v and target == 0:
            false += 1

    print(f"true = {true} , false = {false}")
    A = true/len(test)
    print(f"accuracy = {A}")

    plt.title(f"MSE per iteration , learning rate = {n}")
    plt.ylabel("mse")
    plt.xlabel("iteration")
    plt.plot(mse)
    plt.show()
    y_accuracy.append(A)
    x_accuracy.append(n)
    n += 0.02

plt.plot(x_accuracy,y_accuracy)
# print(F"x_accuracy = {x_accuracy}, y_accuracy = {y_accuracy}")
plt.title(f"accuracy per learning rate")
plt.ylabel("accuracy")
plt.xlabel("learning rate")
plt.show()