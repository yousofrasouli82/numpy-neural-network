import numpy as np


def generate_data(n_samples):
    X = np.random.uniform(-10, 20, (n_samples, 3))
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    labels = ((x - 3) ** 2 + (y - 5) ** 2 + z > 8).astype(int)
    return (X, labels.reshape(-1, 1))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
    return a * (1 - a)


def weighted_control(train, labels, test):
    """Additional reference model using domain knowledge of the data generator."""

    def expand(x):
        return np.column_stack((x, (x[:, 0] - 3) ** 2, (x[:, 1] - 5) ** 2))

    x = expand(train)
    center, scale = x.mean(axis=0), x.std(axis=0)

    def encode(x):
        return np.column_stack(((x - center) / scale, np.ones(len(x))))

    x = encode(x)
    weights = np.zeros((x.shape[1], 1))
    ratio = labels.mean()
    factors = np.where(labels == 1, 0.5 / ratio, 0.5 / (1 - ratio))
    for _ in range(1500):
        p = sigmoid(x @ weights)
        weights -= 0.5 * x.T @ (factors * (p - labels)) / len(x)
    return (sigmoid(encode(expand(test)) @ weights) >= 0.5).astype(int)


def main():
    np.random.seed(42)
    X_train, y_train = generate_data(10000)
    X_test, y_test = generate_data(2000)
    np.random.seed(1)
    W1 = np.random.randn(3, 10) * 0.1
    b1 = np.zeros((1, 10))
    W2 = np.random.randn(10, 10) * 0.1
    b2 = np.zeros((1, 10))
    W3 = np.random.randn(10, 10) * 0.1
    b3 = np.zeros((1, 10))
    W4 = np.random.randn(10, 1) * 0.1
    b4 = np.zeros((1, 1))
    learning_rate = 0.3
    epochs = 100
    N = X_train.shape[0]
    for epoch in range(epochs):
        z1 = X_train @ W1 + b1
        a1 = sigmoid(z1)
        z2 = a1 @ W2 + b2
        a2 = sigmoid(z2)
        z3 = a2 @ W3 + b3
        a3 = sigmoid(z3)
        z4 = a3 @ W4 + b4
        y_hat = sigmoid(z4)
        error = y_hat - y_train
        loss = 0.5 * np.mean(error**2)
        delta4 = error * sigmoid_derivative(y_hat)
        delta3 = delta4 @ W4.T * sigmoid_derivative(a3)
        delta2 = delta3 @ W3.T * sigmoid_derivative(a2)
        delta1 = delta2 @ W2.T * sigmoid_derivative(a1)
        dW4 = a3.T @ delta4 / N
        db4 = np.mean(delta4, axis=0, keepdims=True)
        dW3 = a2.T @ delta3 / N
        db3 = np.mean(delta3, axis=0, keepdims=True)
        dW2 = a1.T @ delta2 / N
        db2 = np.mean(delta2, axis=0, keepdims=True)
        dW1 = X_train.T @ delta1 / N
        db1 = np.mean(delta1, axis=0, keepdims=True)
        W4 -= learning_rate * dW4
        b4 -= learning_rate * db4
        W3 -= learning_rate * dW3
        b3 -= learning_rate * db3
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss = {loss:.5f}")

    def predict(X):
        a1 = sigmoid(X @ W1 + b1)
        a2 = sigmoid(a1 @ W2 + b2)
        a3 = sigmoid(a2 @ W3 + b3)
        y_hat = sigmoid(a3 @ W4 + b4)
        return (y_hat >= 0.5).astype(int)

    y_pred = predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    print("Test Accuracy:", accuracy)
    print("Always-positive baseline:", y_test.mean())
    print("Negative recall:", (y_pred[y_test == 0] == 0).mean())

    control = weighted_control(X_train, y_train, X_test)
    print("Weighted polynomial logistic control")
    print("Accuracy:", (control == y_test).mean())
    print("Negative recall:", (control[y_test == 0] == 0).mean())
    print("Positive recall:", (control[y_test == 1] == 1).mean())


if __name__ == "__main__":
    main()
